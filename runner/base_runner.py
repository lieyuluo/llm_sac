import time
import os
import numpy as np
import torch
from tensorboardX import SummaryWriter

class Runner:
    def __init__(self, config):
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_envs = config.get("eval_envs", None)
        self.device = config.get("device", torch.device("cpu"))
        self.num_agents = getattr(self.all_args, "n_users")

        # Parameters
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name

        # 这些参数在 L-TSAC 中可能不一定用到，但保留以兼容旧代码
        self.use_obs_instead_of_state = getattr(self.all_args, "use_obs_instead_of_state", False)
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.hidden_size = self.all_args.hidden_size

        # Interval
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.log_interval = self.all_args.log_interval

        # Dir
        self.run_dir = config["run_dir"]
        self.log_dir = str(self.run_dir / 'logs')
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        # [L-TSAC 修改 2] 初始化 Writer (如果是 Wandb，Runner子类通常会覆盖，这里作为 Tensorboard 备份)
        self.writter = SummaryWriter(self.log_dir)
        self.save_dir = str(self.run_dir / 'models')
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        # Policies (由子类初始化)
        self.policies = []

    def run(self):
        """主运行循环，由子类实现"""
        raise NotImplementedError

    def warmup(self):
        """预热/填充Buffer，由子类实现"""
        raise NotImplementedError

    def collect(self, step):
        """采集数据，由子类实现"""
        raise NotImplementedError

    def insert(self, data):
        """插入数据到Buffer，由子类实现"""
        raise NotImplementedError

    def train(self):
        """训练步骤，由子类实现"""
        raise NotImplementedError

    def log_train(self, train_infos, total_num_steps):
        """记录训练过程中的 Loss 等信息"""
        # train_infos 应该是一个列表，每个元素对应一个 agent 的 info dict
        for agent_id in range(self.num_agents):
            # L-TSAC 中通常所有 UAV 共享策略，所以只需记录 agent0
            # 或者我们可以记录所有 agent 的平均值
            info = train_infos[agent_id]

            for k, v in info.items():
                agent_k = "agent%i/%s" % (agent_id, k)
                if self.writter is not None:
                    self.writter.add_scalar(agent_k, v, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        """记录环境统计信息 (Reward, Delay, Energy)"""
        for k, v in env_infos.items():
            if len(v) > 0:
                if self.writter is not None:
                    # 记录平均值
                    self.writter.add_scalar(k, np.mean(v), total_num_steps)

    # --- [L-TSAC 新增] 专门用于记录 LLM 偏好的日志函数 ---
    def log_llm(self, preference_vector, total_num_steps):
        """
        记录 LLM 输出的偏好向量变化
        preference_vector: [w_delay, w_energy]
        """
        if self.writter is not None:
            # 假设维度 0 是 delay, 维度 1 是 energy
            if isinstance(preference_vector, torch.Tensor):
                preference_vector = preference_vector.cpu().numpy()

            self.writter.add_scalar("LLM_Preference/weight_delay", preference_vector[0], total_num_steps)
            self.writter.add_scalar("LLM_Preference/weight_energy", preference_vector[1], total_num_steps)

    def save(self):
        """保存模型"""
        # L-TSAC 中通常是参数共享 (Homogeneous Agents)
        # 如果是共享策略，只需保存 agent0 的模型即可覆盖所有
        # 这里保留循环以防未来扩展异构智能体
        for agent_id in range(self.num_agents):
            # 假设 policies 是一个列表
            if agent_id >= len(self.policies):
                break

            policy = self.policies[agent_id]

            # 如果是共享策略的引用，只需保存一次
            if agent_id > 0 and policy is self.policies[0]:
                continue

            p_save_path = os.path.join(self.save_dir, f"agent{agent_id}_model.pt")
            # 调用 Policy 内部的 save 方法 (在 l_tsac_algorithms.py 中定义)
            policy.save(p_save_path)

    def restore(self):
        """加载模型"""
        for agent_id in range(self.num_agents):
            if agent_id >= len(self.policies):
                break

            policy = self.policies[agent_id]

            # 如果是共享策略的引用，只需加载一次
            if agent_id > 0 and policy is self.policies[0]:
                continue

            p_load_path = os.path.join(self.model_dir, f"agent{agent_id}_model.pt")
            if os.path.exists(p_load_path):
                print(f"Loading model for agent {agent_id} from {p_load_path}")
                policy.load(p_load_path)  # 需要确保 Policy 类有 load 方法
            else:
                print(f"Warning: Model not found at {p_load_path}")