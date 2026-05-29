import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Raw Metrics Order: [0:EE, 1:Energy, 2:Delay, 3:Timeout, 4:UAV_Bat, 5:User_Bat, 6:Unassigned]
REWARD_CONFIGS = {
    "standard": {
        "indices": [2, 1], # [Delay, Energy]
        "desc": "Standard optimization: Delay and Energy."
    },
    "reliable": {
        "indices": [2, 1, 3, 6], # [Delay, Energy, Timeout, Unassigned]
        "desc": "Reliability focused: Delay, Energy, plus penalties for failure."
    },
    "survival": {
        "indices": [1, 4, 5], # [Energy, UAV_Bat, User_Bat]
        "desc": "Survival mode: Focus on Energy and Battery levels."
    },
    "full": {
        "indices": [1, 2, 3, 4, 5, 6], # All
        "desc": "Comprehensive optimization with all metrics."
    }
}

class UAVEnv(gym.Env):
    def __init__(self, args = None,seed: int = 27):
        self.global_seed = seed

        # --- [1] 系统规模参数 ---
        if args is not None:
            self.n_users = args.n_users
            self.n_aps = args.n_aps
            self.mode = args.reward_mode
        self.user_conn_limit = 4
        # --- [2] 物理层参数 ---
        self.map_size = 1500.0
        self.h_uav = 100.0
        self.h_user = 1.5
        self.P_max = 2.0
        self.kappa = 1e-28

        self.active_indices = REWARD_CONFIGS[self.mode]["indices"]
        self.reward_dim = len(self.active_indices)

        self.time_step_duration = 1.0  # 每个 Step 代表 1 秒
        self.v_user_low = 1.0  # 用户最小移动速度 (m/s)
        self.v_user_high = 5.0  # 用户最大移动速度 (m/s)
        self.max_steps = args.episode_length
        # 信道参数
        self.B_D = 1e6
        self.g0 = 1e-4
        self.fc = 2e9
        self.c = 3e8
        self.B_G = 1e6
        self.N0_dBm = -174
        self.N0 = (10 ** ((self.N0_dBm - 30) / 10)) * self.B_G
        self.a = 9.61
        self.b = 0.16
        self.eta_los = 1.0
        self.eta_nlos = 20.0
        # --- 电池参数 ---
        self.initial_uav_energy = 2000.0  # Joules
        self.initial_user_energy = 1000.0  # Joules
        self.battery_low_threshold = 0.1  # 20% 电量警告

        act_dim = 1 + 2 * self.n_aps
        self.action_space = [spaces.Box(low=0.0, high=1.0, shape=(act_dim,), dtype=np.float32)
                             for _ in range(self.n_users)]
        feat_dim = 10
        self.observation_space = [spaces.Box(low=-np.inf, high=np.inf, shape=(self.n_aps, feat_dim), dtype=np.float32)
                                  for _ in range(self.n_users)]
        self.share_observation_space = self.observation_space
        # 初始化环境
        self.reset()

    def reset(self):

        self.step_num = 0

        self.locations_users = np.random.uniform(0, self.map_size, (self.n_users, 2))

        self.locations_aps = np.zeros((self.n_aps, 3))
        self.locations_aps[:, 0:2] = np.random.uniform(0, self.map_size, (self.n_aps, 2))
        self.locations_aps[:, 2] = self.h_uav


        self.R_user_low = 3e9
        self.R_user_high = 5e9

        self.Task_size_low = 1e6
        self.Task_size_high = 3e6

        self.Task_density_low = 500
        self.Task_density_high = 1200

        self.t_max_low = 0.5
        self.t_max_high = 2.0
        min_time, max_time = 0.5, 1.0
        self.R_ap_low = 5e9
        self.R_ap_high = 7e9


        self.R_user = np.random.uniform(self.R_user_low, self.R_user_high, [self.n_users])
        self.Task_size = np.random.uniform(self.Task_size_low, self.Task_size_high, [self.n_users])
        self.Task_density = np.random.uniform(self.Task_density_low, self.Task_density_high, [self.n_users])
        self.t_max = np.random.uniform(self.t_max_low, self.t_max_high, [self.n_users])

        current_cycles = self.Task_size * self.Task_density
        min_cycles = self.Task_size_low * self.Task_density_low
        max_cycles = self.Task_size_high * self.Task_density_high
        cycle_ratio = (current_cycles - min_cycles) / (max_cycles - min_cycles)
        self.t_max = min_time + cycle_ratio * (max_time - min_time)


        self.R_ap = np.random.uniform(self.R_ap_low, self.R_ap_high, [self.n_aps])
        self.ap_queues = np.zeros(self.n_aps)

        self.max_queue_cycles = self.R_ap * 2

        self.uav_energy_rem = np.ones(self.n_aps) * self.initial_uav_energy
        self.user_energy_rem = np.ones(self.n_users) * self.initial_user_energy

        self.norm_factor_delay = self.t_max_high  # e.g., 2.0s

        # 2. Energy Factor (基准: 本地计算最大能耗 vs 传输最大能耗)
        max_task_cycles = self.Task_size_high * self.Task_density_high
        max_e_loc = self.kappa * (self.R_user_high ** 2) * max_task_cycles
        max_e_tx = self.P_max * self.t_max_high
        self.norm_factor_energy = max(max_e_loc, max_e_tx)
        # 3. EE Factor (基准: 本地计算的理论能效)
        avg_f = (self.R_user_low + self.R_user_high) / 2.0
        avg_dens = (self.Task_density_low + self.Task_density_high) / 2.0
        ref_ee_bps_j = 1.0 / (self.kappa * (avg_f ** 2) * avg_dens + 1e-20)
        self.norm_factor_ee = ref_ee_bps_j

        return self._get_obs(), {}

    def step(self, action_dict):
        """
        Output: next_obs, vector_rewards (3D), done, infos
        """
        self.step_num += 1
        split_idx = 1 + self.n_aps
        # 提取 Ratios 和 Powers
        # action shape: (n_users, 1 + 2*n_aps)
        ratio_acts = action_dict[:, :split_idx] # 前 1+N 列
        ratio_acts_norm = (ratio_acts + 1.0) / 2.0
        power_acts = action_dict[:, split_idx:]  # 后 N 列

        # 初始化 3D 奖励向量: [Time, Energy, Penalty]
        rewards = np.zeros((self.n_users, self.reward_dim), dtype=np.float32)
        infos = []
        user_rate_sum = 0.0
        valid_link_count = 0

        all_aps_cap = self.R_ap

        for i in range(self.n_users):
            user_loc = self.locations_users[i]
            user_loc_3d = np.array([user_loc[0], user_loc[1], 0.0])

            # --- 动作解析 ---
            user_ratios_intent = ratio_acts_norm[i]
            sum_intent = np.sum(user_ratios_intent) + 1e-9
            user_ratios_prob = user_ratios_intent / sum_intent

            beta_local_pre = user_ratios_prob[0]
            betas_aps_pre = user_ratios_prob[1:]

            # 保留 Top-K 连接
            top_k_indices = np.argsort(betas_aps_pre)[-self.user_conn_limit:]
            mask = np.zeros_like(betas_aps_pre)
            mask[top_k_indices] = 1.0
            valid_betas_pre = betas_aps_pre * mask

            # 计算“未分配/被丢弃”的任务比例 (用于惩罚)
            active_sum = beta_local_pre + np.sum(valid_betas_pre)
            if active_sum > 1e-6:
                # 计算缩放因子，使得 (Local + Valid_APs) * scale = 1.0
                scale_factor = 1.0 / active_sum

                # 最终实际执行的比例 (和约为 1.0)
                beta_local = beta_local_pre * scale_factor
                valid_betas = valid_betas_pre * scale_factor
            else:
                # 极瑞情况：智能体输出全 0，强制全部本地执行
                beta_local = 1.0
                print("!!!!!!!!!!!!!!!!!!!!!!!智能体输出全 0!!!!!!!!!!!!!!!!!!!!!!!")
                valid_betas = np.zeros_like(valid_betas_pre)

                # 记录最终的卸载比例 (用于 Tensorboard)
            user_offload_ratio = np.sum(valid_betas)

            user_powers = (power_acts[i] + 1.0) / 2.0 * self.P_max
            user_powers = np.clip(user_powers, 0.0, self.P_max)
            avg_tx_power = np.mean(user_powers)

            # --- 物理计算 ---
            delays = []
            energy = 0.0
            total_task_cycles = self.Task_size[i] * self.Task_density[i]

            # 记录是否被服务 (用于 P_starve 计算)
            is_served = False

            # A. 本地计算
            if beta_local > 1e-4:
                t_loc = (beta_local * total_task_cycles) / self.R_user[i]
                e_loc = self.kappa * (self.R_user[i] ** 2) * (beta_local * total_task_cycles)
                delays.append(t_loc)
                energy += e_loc
                is_served = True
                # 更新用户电量
                self.user_energy_rem[i] -= e_loc

                # B. 卸载计算
            for ap_idx in range(self.n_aps):
                beta_k = valid_betas[ap_idx]
                ap_loc = self.locations_aps[ap_idx]

                rate = self.calculate_g2a_rate(user_loc_3d, ap_loc, user_powers[ap_idx])
                f_server = all_aps_cap[ap_idx]

                if beta_k > 1e-4:
                    if rate > 1e-5:
                        # 传输时延
                        t_trans = (beta_k * self.Task_size[i]) / rate
                        # 计算时延
                        cycles_needed = beta_k * total_task_cycles
                        t_proc = cycles_needed / f_server
                        # 排队时延
                        t_wait = self.ap_queues[ap_idx] / f_server

                        total_link_delay = t_trans + t_wait + t_proc
                        delays.append(total_link_delay)
                        energy += self.kappa * (self.R_ap[i] ** 2) * cycles_needed
                        self.uav_energy_rem[ap_idx] -= self.kappa * (self.R_ap[i] ** 2) * cycles_needed
                        self.user_energy_rem[i] -= user_powers[ap_idx] * t_trans

                        self.ap_queues[ap_idx] += cycles_needed
                        user_rate_sum += rate
                        valid_link_count += 1
                        is_served = True
                    else:
                        is_served = False


                        # --- 指标汇总 ---
            T_total = max(delays) if delays else 0.0
            E_total = energy

            # --- [新增] 7维奖励分量计算 ---

            # [0] 能量效率 (Bits/Joule)
            if is_served and E_total > 1e-6:
                val_ee = self.Task_size[i] / (E_total + 1e-8) if is_served and E_total > 1e-6 else 0.0
            else:
                val_ee = 0.0
            norm_ee = val_ee / self.norm_factor_ee

            # [1] 能耗 (Cost)
            val_energy = -1.0 * E_total
            norm_energy = -1.0 * (E_total / self.norm_factor_energy)

            # [2] 时延 (Cost)
            val_delay = -1.0 * T_total
            norm_delay = -1.0 * (T_total / self.norm_factor_delay)

            # [3] 超时惩罚
            is_timeout = (T_total > self.t_max[i]) and is_served
            val_timeout = -1.0 if is_timeout else 0.0

            # [4] UAV 低电量惩罚 (检查该用户连接的 AP 是否有电量过低的)
            # 只要连接了任意低电量 AP，即惩罚
            val_uav_bat = 0.0
            connected_aps = np.where(valid_betas > 1e-4)[0]
            for ap_id in connected_aps:
                if self.uav_energy_rem[ap_id] < self.initial_uav_energy * self.battery_low_threshold:
                    val_uav_bat = -1.0
                    break

            # [5] 用户低电量惩罚
            val_user_bat = -1.0 if self.user_energy_rem[
                                       i] < self.initial_user_energy * self.battery_low_threshold else 0.0

            # [6] 未分配任务惩罚
            val_unassigned = -1.0 if not is_served else 0.0

            raw_metrics = [
                norm_ee, norm_energy, norm_delay, val_timeout,
                val_uav_bat, val_user_bat, val_unassigned
            ]

            if valid_link_count > 0:
                avg_rate_mbps = (user_rate_sum / valid_link_count) / 1e6
            else:
                avg_rate_mbps = 0.0

            ap_queue_delays = self.ap_queues / (self.R_ap + 1e-9)
            avg_queue_delay_s = np.mean(ap_queue_delays)

            selected_rewards = [raw_metrics[idx] for idx in self.active_indices]
            rewards[i] = np.array(selected_rewards, dtype=np.float32)

            infos.append({
                "T_total": T_total,
                "E_total": E_total,
                "uav_energy_avg": np.mean(self.uav_energy_rem),
                "user_energy_avg": np.mean(self.user_energy_rem),
                "Raw_Reward": np.array(raw_metrics, dtype=np.float32),  # [Fix]: Pass FULL 7-dim vector
                "User_Rate": avg_rate_mbps,
                "Avg_AP_Queue": avg_queue_delay_s,
                "Raw_EE": val_ee,
                "Offloading_Ratio": user_offload_ratio,
                "Tx_Power": avg_tx_power,
                "Penalty_Timeout": 1.0 if is_timeout else 0.0,
                "Penalty_UAV_Bat": 1.0 if val_uav_bat < -0.1 else 0.0,
                "Penalty_User_Bat": 1.0 if val_user_bat < -0.1 else 0.0,
                "Penalty_Unassigned": 1.0 if val_unassigned < -0.1 else 0.0
            })

        processed_cycles = all_aps_cap * self.time_step_duration
        self.ap_queues = np.maximum(self.ap_queues - processed_cycles, 0.0)
        self._update_user_locations()

        next_obs = self._get_obs()
        is_done = self.step_num >= self.max_steps
        truncated = np.array([is_done] * self.n_users, dtype=bool)
        terminated = np.array([False] * self.n_users, dtype=bool)

        return next_obs, rewards, terminated, truncated, infos

    def _update_user_locations(self):
        v = np.random.uniform(self.v_user_low, self.v_user_high, self.n_users)
        theta = np.random.uniform(-np.pi/4, np.pi/4, self.n_users)
        dx = v * np.cos(theta) * self.time_step_duration
        dy = v * np.sin(theta) * self.time_step_duration
        self.locations_users[:, 0] = np.clip(self.locations_users[:, 0] + dx, 0, self.map_size)
        self.locations_users[:, 1] = np.clip(self.locations_users[:, 1] + dy, 0, self.map_size)

    def _get_obs(self):
        """
        Transformer 友好型观察空间
        Shape: (N_Users, N_APs, Feature_Dim)
        """
        obs_batch = []
        all_aps_cap = self.R_ap

        for i in range(self.n_users):
            user_loc = self.locations_users[i]
            user_loc_3d = np.array([user_loc[0], user_loc[1], 0.0])

            # User Context
            user_feats = [
                self._norm(self.Task_size[i], self.Task_size_low, self.Task_size_high),
                self._norm(self.Task_density[i], self.Task_density_low, self.Task_density_high),
                self._norm(self.R_user[i], self.R_user_low, self.R_user_high),
                self._norm(self.t_max[i], self.t_max_low, self.t_max_high)
            ]

            seq_feats = []

            for ap_idx in range(self.n_aps):
                ap_loc = self.locations_aps[ap_idx]

                g = self.calculate_g2a_gain(user_loc_3d, ap_loc)


                cap = all_aps_cap[ap_idx]
                max_q = self.max_queue_cycles[ap_idx]

                queue_norm = self.ap_queues[ap_idx] / (max_q + 1e-8)
                queue_norm = np.clip(queue_norm, 0.0, 1.0)

                rel_x = (ap_loc[0] - user_loc[0]) / self.map_size
                rel_y = (ap_loc[1] - user_loc[1]) / self.map_size
                rel_z = (ap_loc[2] - 0.0) / 200.0

                node_feat = user_feats + [
                    rel_x, rel_y, rel_z,
                    self._norm_log(g),
                    self._norm(cap, self.R_ap_low, self.R_ap_high),
                    queue_norm,
                ]
                seq_feats.append(node_feat)

            obs_batch.append(seq_feats)

        return np.array(obs_batch, dtype=np.float32)

    # --- 物理计算辅助函数 ---
    def calculate_g2a_gain(self, user_loc_3d, uav_loc):
        dist = np.linalg.norm(user_loc_3d - uav_loc)
        pl_db = 20 * np.log10(dist + 1.0) + 20 * np.log10(self.fc) - 147.55 + self.eta_los
        return 10 ** (-pl_db / 10.0)

    def calculate_g2a_rate(self, user_loc_3d, uav_loc, p):
        g = self.calculate_g2a_gain(user_loc_3d, uav_loc)
        snr = (p * g) / self.N0
        return self.B_G * np.log2(1 + snr)

    def calculate_d2d_gain(self, user_loc_2d, fog_loc_2d):
        dist = np.linalg.norm(user_loc_2d - fog_loc_2d)
        dist = max(dist, 1.0)
        return self.g0 / (dist ** 2)

    def calculate_d2d_rate(self, user_loc_2d, fog_loc_2d, p):
        g = self.calculate_d2d_gain(user_loc_2d, fog_loc_2d)
        snr = (p * g) / self.N0
        return self.B_D * np.log2(1 + snr)

    def _norm(self, val, min_v, max_v):
        return np.clip((val - min_v) / (max_v - min_v + 1e-8), 0.0, 1.0)

    def _norm_log(self, val):
        if val < 1e-20: return 0.0
        val_db = 10 * np.log10(val)
        return self._norm(val_db, -100, -40)

    def close(self):
        """
        Gymnasium 接口要求：关闭环境，释放资源
        """
        pass

    def render(self, mode="human"):
        """
        Gymnasium 接口要求：渲染环境
        """
        pass