import numpy as np

class DummyVecEnv():
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        env = self.envs[0]
        self.num_envs = len(env_fns)
        self.observation_space = env.observation_space
        self.share_observation_space = env.share_observation_space
        self.action_space = env.action_space
        self.actions = None

    def step(self, actions):
        """同步执行 Step"""
        self.step_async(actions)
        return self.step_wait()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        # [修改] 接收 5 个返回值
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]
        
        # 解包 (obs, rew, term, trunc, info)
        obs, rews, terms, truncs, infos = map(np.array, zip(*results))

        # 自动 Reset 逻辑 (Gymnasium 标准)
        for i in range(self.num_envs):
            term = terms[i]  # Shape: (n_users,)
            trunc = truncs[i]  # Shape: (n_users,)

            # 只要任意一个用户终止或超时，就重置该环境
            if np.any(term) or np.any(trunc):
                new_obs, new_info = self.envs[i].reset()
                obs[i] = new_obs

        self.actions = None
        return obs, rews, terms, truncs, infos

    def reset(self):
        # [修改] 处理 reset 返回值 (obs, info)
        results = [env.reset() for env in self.envs]
        obs, infos = map(np.array, zip(*results))
        # 返回 (Num_Envs, ...) 
        return obs, infos

    def close(self):
        for env in self.envs:
            env.close()