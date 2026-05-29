import time
import numpy as np
import torch
from runner.base_runner import Runner
from algorithms.sac_algorithms import LTSACPolicy
from llm import LocalLLMController
from envs.UCCF import REWARD_CONFIGS

METRIC_NAMES = [
    "Energy_Efficiency",
    "Energy_Consumption",
    "Delay",
    "Timeout_Penalty",
    "UAV_Battery_Penalty",
    "User_Battery_Penalty",
    "Unassigned_Penalty"
]

class SACRunner(Runner):
    def __init__(self, config):
        super(SACRunner, self).__init__(config)
        self.warmup_steps = getattr(self.all_args, "start_steps")
        self.reward_mode = getattr(self.all_args, "reward_mode")
        self.config_info = REWARD_CONFIGS[self.reward_mode]
        self.active_indices = self.config_info["indices"]
        self.save_interval = getattr(self.all_args, "save_interval")
        self.active_metric_names = [METRIC_NAMES[i] for i in self.active_indices]

        # 动态维度
        self.pref_dim = len(self.active_indices)

        # use_llm 开关
        self.use_llm = getattr(self.all_args, "use_llm", True)
        if self.use_llm:
            self.llm_controller = LocalLLMController(
                api_key=getattr(self.all_args, "api_key"),
                base_url=getattr(self.all_args, "base_url"),
                model=getattr(self.all_args, "llm_model")
            )
            self.llm_update_freq = getattr(self.all_args, "llm_update_freq")
            self.prev_global_reward = -np.inf
            self.prev_weights_list = [1.0 / self.pref_dim] * self.pref_dim
            self.prev_alpha = getattr(self.all_args, "initial_alpha")

        # [L-TSAC] 初始任务与偏好
        self.task_desc = self.config_info.get("desc", "Optimize UAV network performance.")
        initial_w = np.ones(self.pref_dim, dtype=np.float32) / self.pref_dim
        self.current_pref_w = torch.tensor(initial_w, dtype=torch.float32)

        feat_dim = 10
        n_aps = getattr(self.all_args, "n_aps")
        act_dim = 1 + 2 * n_aps

        shared_policy = LTSACPolicy(
            obs_dim=feat_dim,
            act_dim=act_dim,
            pref_dim=self.pref_dim,
            reward_dim=self.pref_dim,
            config=self.all_args
        )
        self.policies = [shared_policy for _ in range(self.num_agents)]

    def run(self):
        obs, _ = self.envs.reset()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        total_num_steps = 0

        # LLM 统计缓存：动态键值
        # 只记录活跃指标的统计数据
        llm_stats_buffer = {name: [] for name in self.active_metric_names}
        # 额外保留一些必须的基础物理量用于 Tensorboard (可选)
        # [修改] 全局统计字典增加新指标
        global_stats = {
            "Raw_Delay": [],
            "Raw_Energy": [],
            "User_Rate": [],
            "Avg_AP_Queue": [],
            "Raw_EE": [],
            "Penalty_Timeout": [],
            "Penalty_UAV_Bat": [],
            "Penalty_User_Bat": [],
            "Penalty_Unassigned": [],
            "Offloading_Ratio": [],
            "Tx_Power": [],
        }

        start = time.time()

        for episode in range(episodes):
            # --- [Outer Loop] LLM Meta-Controller ---
            if self.use_llm and episode > 0 and episode % self.llm_update_freq == 0 and episode<900:
                self._update_preference_with_llm(llm_stats_buffer, total_num_steps)
                # 清空缓存
                llm_stats_buffer = {name: [] for name in self.active_metric_names}
            """
            if episode >350:
                for policy in self.policies:
                    policy.stable()
            """
            ep_scalar_rewards = []
            train_infos = []

            for step in range(self.episode_length):
                # --- 1. Action Generation ---
                actions = []
                pref_np = self.current_pref_w.numpy()  # Shape: (pref_dim,)

                for agent_id in range(self.num_agents):
                    agent_obs = obs[0, agent_id]
                    if total_num_steps < self.warmup_steps:
                        act_dim = self.policies[agent_id].act_dim
                        action = np.random.uniform(0, 1, size=(act_dim,))
                    else:
                        action = self.policies[agent_id].get_action(agent_obs, pref_np)
                    actions.append(action)

                actions_env = np.array(actions)[np.newaxis, :]

                # --- 2. Environment Interaction ---
                next_obs, _, terms, truncs, infos = self.envs.step(actions_env)
                dones = terms | truncs
                total_num_steps += self.n_rollout_threads

                # --- 3. Data Extraction & Mapping ---
                agent_infos = infos[0]

                # 获取 7维 Raw Rewards
                raw_rewards_full = np.array([inf['Raw_Reward'] for inf in agent_infos])  # (N, 7)

                # [关键步骤] 筛选活跃维度的奖励
                # Shape: (N, pref_dim)
                active_rewards = raw_rewards_full[:, self.active_indices]

                # 计算标量奖励: Active_Reward (N, pref_dim) dot Pref (pref_dim,)
                scalar_rewards_agents = np.dot(active_rewards, pref_np)
                ep_scalar_rewards.append(np.mean(scalar_rewards_agents))

                # --- 4. Stats Collection ---
                # 收集用于 LLM 的统计数据
                # 需要将 Raw_Reward 的值反转回物理意义（如果 Reward 是负值的话）或者直接统计 info 里的物理值
                # 这里为了简单，我们利用 info 中的物理值，或者解析 raw reward
                # --- 提取统计数据 ---
                # 1. 基础物理量 (取平均)
                avg_offload = np.mean([inf['Offloading_Ratio'] for inf in agent_infos])
                avg_power = np.mean([inf['Tx_Power'] for inf in agent_infos])
                global_stats["Offloading_Ratio"].append(avg_offload)
                global_stats["Tx_Power"].append(avg_power)
                avg_t = np.mean([inf['T_total'] for inf in agent_infos])
                avg_e = np.mean([inf['E_total'] for inf in agent_infos])
                global_stats["Raw_Delay"].append(avg_t)
                global_stats["Raw_Energy"].append(avg_e)
                avg_rate = np.mean([inf['User_Rate'] for inf in agent_infos])
                avg_ee = np.mean([inf['Raw_EE'] for inf in agent_infos])
                global_stats["User_Rate"].append(avg_rate)
                global_stats["Raw_EE"].append(avg_ee)
                avg_queue = np.mean([inf['Avg_AP_Queue'] for inf in agent_infos])
                global_stats["Avg_AP_Queue"].append(avg_queue)

                # 3. [新增] 惩罚计数 (取总和: 统计整个系统的惩罚次数)
                sum_timeout = np.sum([inf['Penalty_Timeout'] for inf in agent_infos])
                sum_uav_bat = np.sum([inf['Penalty_UAV_Bat'] for inf in agent_infos])
                sum_user_bat = np.sum([inf['Penalty_User_Bat'] for inf in agent_infos])
                sum_unassigned = np.sum([inf['Penalty_Unassigned'] for inf in agent_infos])
                global_stats["Penalty_Timeout"].append(sum_timeout)
                global_stats["Penalty_UAV_Bat"].append(sum_uav_bat)
                global_stats["Penalty_User_Bat"].append(sum_user_bat)
                global_stats["Penalty_Unassigned"].append(sum_unassigned)

                # 提取活跃指标用于 LLM 缓存
                # 这里我们需要把 Reward 值映射回 LLM 能理解的物理/惩罚概念
                # 简单起见，我们直接存 active_rewards 的平均值
                avg_active_rewards = np.mean(active_rewards, axis=0)  # (pref_dim,)

                for idx, name in enumerate(self.active_metric_names):
                    # 注意：这里存的是归一化后的 Reward 值，如果需要物理值需从 info 提取
                    # 假设我们让 LLM 基于 Reward 值（通常是负的 Cost）来优化
                    llm_stats_buffer[name].append(avg_active_rewards[idx])

                # --- 5. Store in Replay Buffer ---
                for agent_id in range(self.num_agents):
                    state_i = obs[0, agent_id]
                    action_i = actions[agent_id]
                    # 只存活跃维度的 Reward Vector
                    reward_vec_i = active_rewards[agent_id]
                    next_state_i = next_obs[0][agent_id]
                    done_i = np.array([dones[0][agent_id]])

                    self.policies[agent_id].replay_buffer.store(
                        state=state_i,
                        action=action_i,
                        preference=pref_np,
                        reward=reward_vec_i,
                        next_state=next_state_i,
                        done=done_i
                    )

                obs = next_obs.copy()
                train_interval = getattr(self.all_args, "train_interval")
                train_iter = getattr(self.all_args, "train_iter")
                # --- 6. Training ---
                if total_num_steps >= self.warmup_steps and total_num_steps % train_interval == 0:
                    for _ in range(train_iter):
                        step_train_infos = self.train()
                        train_infos.extend([step_train_infos])  # 注意 extend 的格式适配

            # --- Log Episode Stats ---
            if episode == 0 or episode == episodes - 1 or (episode + 1) % self.log_interval == 0:
                self._log_episode_stats(
                    episode, total_num_steps, start,
                    ep_scalar_rewards, global_stats, train_infos
                )
            # 清空全局统计
            for k in global_stats.keys():
                global_stats[k] = []
            if episode % self.save_interval == 0 and episode <2000:
                self.save()
        if self.writter is not None:
                self.writter.close()

    def _update_preference_with_llm(self, stats_buffer, total_num_steps):
        """[L-TSAC] LLM 更新 + 数据传递"""

        # 计算统计均值
        env_stats = {}
        current_global_score = 0.0
        log_str = "--- [LLM Input] "

        for name in self.active_metric_names:
            val = np.mean(stats_buffer[name])
            env_stats[name] = val
            current_global_score += val
            log_str += f"{name}:{val:.4f}, "
        print(log_str + " ---")
        feedback_data = None
        # 2. 调用 LLM (注意：LLM Controller 需要能处理动态长度的 dict)
        # 提示词中会自动包含 active_metric_names 让 LLM 知道要生成几个权重
        if self.prev_global_reward > -1e9:
            delta = current_global_score - self.prev_global_reward
            is_improved = delta >= 0

            feedback_data = {
                "last_weights": self.prev_weights_list,  # 告诉 LLM 上次它选了什么
                "last_alpha": self.prev_alpha,
                "score": float(delta),  # 告诉 LLM 结果变化了多少
                "improved": is_improved  # 明确告诉它是变好了还是变坏了
            }
            status_str = "IMPROVED" if is_improved else "DECLINED"
            print(f"--- [LLM Feedback] Delta: {delta:.4f} ({status_str}) ---")
        new_weights, new_alpha = self.llm_controller.get_preference(
            task_desc=self.task_desc,
            env_stats=env_stats,
            metric_names=self.active_metric_names,
            feedback=feedback_data
        )
        # 3. 校验与更新
        new_weights = np.array(new_weights, dtype=np.float32)
        if len(new_weights) != self.pref_dim:
            print(f"[Warning] LLM returned {len(new_weights)} weights, expected {self.pref_dim}. Truncating/Padding.")
            # 简单的容错处理
            if len(new_weights) > self.pref_dim:
                new_weights = new_weights[:self.pref_dim]
            else:
                new_weights = np.pad(new_weights, (0, self.pref_dim - len(new_weights)), 'constant')

        # 归一化（可选，但推荐）
        if np.sum(new_weights) > 1e-6:
            new_weights = new_weights / np.sum(new_weights)

        self.current_pref_w = torch.tensor(new_weights, dtype=torch.float32)
        print(f"--- [LLM Output] New Weights for {self.active_metric_names}: {self.current_pref_w.numpy()} ---\n")

        for policy in self.policies:
            policy.set_manual_alpha(new_alpha)

        self.prev_global_reward = current_global_score
        self.prev_weights_list = new_weights.tolist()
        # [Fix] 更新 prev_alpha 以便下一轮 feedback 使用
        self.prev_alpha = new_alpha

        # Log
        self.log_llm(self.current_pref_w, total_num_steps, self.active_metric_names)


    def _log_episode_stats(self, episode, total_num_steps, start_time,
                           rewards, global_stats, train_infos):

        mean_reward = np.mean(rewards)
        mean_delay = np.mean(global_stats["Raw_Delay"])
        mean_energy = np.mean(global_stats["Raw_Energy"])
        mean_rate = np.mean(global_stats["User_Rate"])
        mean_queue = np.mean(global_stats["Avg_AP_Queue"])
        mean_ee = np.mean(global_stats["Raw_EE"])
        mean_offload_ratio = np.mean(global_stats["Offloading_Ratio"])
        mean_tx_power = np.mean(global_stats["Tx_Power"])

        #计算累积惩罚 (Episode 内所有 Step 的惩罚总和)
        total_timeout = np.sum(global_stats["Penalty_Timeout"])
        total_uav_bat = np.sum(global_stats["Penalty_UAV_Bat"])
        total_user_bat = np.sum(global_stats["Penalty_User_Bat"])
        total_unassigned = np.sum(global_stats["Penalty_Unassigned"])

        fps = int(total_num_steps / (time.time() - start_time))

        # 2. [修改] 控制打印频率：每 10 个 Episode 打印一次
        # (同时也建议打印第 0 个，以便确认开始运行)

        duration = time.time() - start_time
        fps = int(total_num_steps / duration) if duration > 0.001 else 0

        print(f"Ep {episode}: Reward {mean_reward:.3f}, Delay {mean_delay:.2f}, "
                f"Energy {mean_energy:.2f}, Rate {mean_rate:.2f}, "
                f"Offload {mean_offload_ratio:.2f}, FPS {fps}")

        self.writter.add_scalar("Performance/Scalar_Reward", mean_reward, total_num_steps)
        self.writter.add_scalar("Performance/Avg_Delay_s", mean_delay, total_num_steps)
        self.writter.add_scalar("Performance/Avg_Energy_J", mean_energy, total_num_steps)
        self.writter.add_scalar("Performance/Avg_User_Rate_bps", mean_rate, total_num_steps)
        self.writter.add_scalar("Performance/Avg_Energy_Efficiency", mean_ee, total_num_steps)
        self.writter.add_scalar("Performance/Avg_Offloading_Ratio", mean_offload_ratio, total_num_steps)
        self.writter.add_scalar("Performance/Avg_Tx_Power_W", mean_tx_power, total_num_steps)
        self.writter.add_scalar("Physics/Avg_AP_Queue_Cycles", mean_queue, total_num_steps)
        self.writter.add_scalar("Penalties/Count_Timeout", total_timeout, total_num_steps)
        self.writter.add_scalar("Penalties/Count_UAV_LowBat", total_uav_bat, total_num_steps)
        self.writter.add_scalar("Penalties/Count_User_LowBat", total_user_bat, total_num_steps)
        self.writter.add_scalar("Penalties/Count_Unassigned", total_unassigned, total_num_steps)

        if len(train_infos) > 0:
            # 1. 检测嵌套：如果第一个元素是列表，说明是 [[dict], [dict]] 结构
            if isinstance(train_infos[0], list):
                # 将其展平成 [dict, dict, dict, ...]
                train_infos = [item for sublist in train_infos for item in sublist]

            # 2. 现在 train_infos[0] 必然是 dict，可以安全调用 .keys()
            if len(train_infos) > 0 and isinstance(train_infos[0], dict):
                for k in train_infos[0].keys():
                    # 提取所有 update 中的该 key 值，取平均
                    vals = [inf[k] for inf in train_infos if k in inf]
                    if vals:
                        self.writter.add_scalar(f"Loss/{k}", np.mean(vals), total_num_steps)

    def train(self):
        train_infos = []
        for agent_id in range(self.num_agents):
            info = self.policies[agent_id].update()
            train_infos.append(info)
        return train_infos

    def log_llm(self, preference_vector, total_num_steps, names):
        """记录动态维度的权重"""
        if self.writter is not None:
            pref = preference_vector.cpu().numpy()
            for i, name in enumerate(names):
                self.writter.add_scalar(f"LLM_Preference/W_{name}", pref[i], total_num_steps)
