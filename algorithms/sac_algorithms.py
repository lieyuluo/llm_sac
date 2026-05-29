import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
import os
from algorithms.transformer import TransformerEncoder


# --- 1. Vectorized Replay Buffer ---
class LTSACReplayBuffer:
    def __init__(self, obs_shape, act_shape, pref_shape, reward_dim, capacity, device):
        """
        obs_shape: (Seq_Len, Feature_Dim)
        pref_shape: (Pref_Dim,) -> 动态维度
        """
        self.capacity = capacity
        self.device = device

        self.states = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.actions = np.zeros((capacity, *act_shape), dtype=np.float32)
        self.preferences = np.zeros((capacity, *pref_shape), dtype=np.float32)
        self.rewards = np.zeros((capacity, reward_dim), dtype=np.float32)

        self.next_states = np.zeros((capacity, *obs_shape), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.position = 0
        self.size = 0

    def store(self, state, action, preference, reward, next_state, done):
        idx = self.position
        self.states[idx] = state
        self.actions[idx] = action
        self.preferences[idx] = preference
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = done
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.states[idxs], device=self.device).float(),
            torch.as_tensor(self.actions[idxs], device=self.device).float(),
            torch.as_tensor(self.preferences[idxs], device=self.device).float(),
            torch.as_tensor(self.rewards[idxs], device=self.device).float(),
            torch.as_tensor(self.next_states[idxs], device=self.device).float(),
            torch.as_tensor(self.dones[idxs], device=self.device).float()
        )

    def __len__(self):
        return self.size


# --- 2. Networks ---
# 这些网络类已经是通用的 (Generic)，接收 hidden_size, num_actions, num_objectives
# 不需要修改，只需确保调用时传入正确的参数即可。

class VectorizedSoftQNetwork(nn.Module):
    def __init__(self, hidden_size, num_actions, num_objectives):
        super(VectorizedSoftQNetwork, self).__init__()
        # Critic Input: State Embedding + Action
        self.linear1 = nn.Linear(hidden_size + num_actions, 256)
        self.linear2 = nn.Linear(256, 256)
        self.linear3 = nn.Linear(256, 256)
        # Output: Q-values vector for each objective (Dynamic Dim)
        self.linear4 = nn.Linear(256, num_objectives)

    def forward(self, state_feat, action):
        x = torch.cat([state_feat, action], 1)
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = F.relu(self.linear3(x))
        x = self.linear4(x)
        return x


class PreferencePolicyNetwork(nn.Module):
    def __init__(self, hidden_size, num_actions, num_prefs, log_std_min=-20, log_std_max=2):
        super(PreferencePolicyNetwork, self).__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        # Actor Input: State Embedding + Preference Vector
        self.linear1 = nn.Linear(hidden_size + num_prefs, 256)
        self.linear2 = nn.Linear(256, 256)
        self.linear3 = nn.Linear(256, 256)
        self.mean_linear = nn.Linear(256, num_actions)
        self.log_std_linear = nn.Linear(256, num_actions)

    def forward(self, state_feat, preference):
        # preference shape: (Batch, Pref_Dim)
        x = torch.cat([state_feat, preference], dim=1)
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = F.relu(self.linear3(x))
        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def evaluate(self, state_feat, preference):
        mean, log_std = self.forward(state_feat, preference)
        std = log_std.exp()
        normal = Normal(0, 1)
        z = normal.sample(mean.shape).to(state_feat.device)
        action = torch.tanh(mean + std * z)
        log_prob = Normal(mean, std).log_prob(mean + std * z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=1, keepdim=True)
        return action, log_prob

    def get_action(self, state_feat, preference, deterministic=False):
        mean, log_std = self.forward(state_feat, preference)
        if deterministic:
            return torch.tanh(mean)

        std = log_std.exp()
        normal = Normal(0, 1)
        z = normal.sample(mean.shape).to(state_feat.device)
        return torch.tanh(mean + std * z)



# --- 3. LTSACPolicy (Dynamic Config) ---

class LTSACPolicy:
    def __init__(self, obs_dim, act_dim, pref_dim, reward_dim, config):
        """
        obs_dim: 单个 AP 的特征维度 (e.g. 10)
        act_dim: 动作空间维度
        pref_dim: 偏好向量维度 (Dynamic, e.g. 2, 4, 7)
        reward_dim: 奖励向量维度 (通常等于 pref_dim)
        """
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.hidden_size = getattr(config, "hidden_size")
        self.embed_dim = getattr(config, "embed_dim", 128)

        # 记录维度以便后续使用
        self.act_dim = act_dim
        self.pref_dim = pref_dim
        self.reward_dim = reward_dim

        # [Transformer Encoder]
        # input_dim = obs_dim (UCCF中为 feat_dim=10)
        self.encoder = TransformerEncoder(
            input_dim=obs_dim,
            embed_dim=self.embed_dim,
            num_heads=getattr(config, "n_heads", 4),
            num_layers=getattr(config, "n_layers", 2)
        ).to(self.device)

        # [Replay Buffer]
        # 使用配置中的 n_aps 作为序列长度
        seq_len = getattr(config, "n_aps")
        self.replay_buffer = LTSACReplayBuffer(
            obs_shape=(seq_len, obs_dim),
            act_shape=(act_dim,),
            pref_shape=(pref_dim,),  # Dynamic
            reward_dim=reward_dim,  # Dynamic
            capacity=getattr(config, "buffer_size", int(1e6)),
            device=self.device
        )

        # [Networks]
        # 使用动态传入的 pref_dim 和 reward_dim 初始化网络
        self.soft_q_net1 = VectorizedSoftQNetwork(self.embed_dim, act_dim, reward_dim).to(self.device)
        self.soft_q_net2 = VectorizedSoftQNetwork(self.embed_dim, act_dim, reward_dim).to(self.device)
        self.target_soft_q_net1 = VectorizedSoftQNetwork(self.embed_dim, act_dim, reward_dim).to(self.device)
        self.target_soft_q_net2 = VectorizedSoftQNetwork(self.embed_dim, act_dim, reward_dim).to(self.device)

        # Actor 输入包含 preference (dim = pref_dim)
        self.policy_net = PreferencePolicyNetwork(self.embed_dim, act_dim, pref_dim).to(self.device)

        self.target_soft_q_net1.load_state_dict(self.soft_q_net1.state_dict())
        self.target_soft_q_net2.load_state_dict(self.soft_q_net2.state_dict())

        # [Optimizers]
        lr = getattr(config, "lr", 3e-4)
        # Encoder 参数随 Q1 更新
        self.soft_q_optimizer1 = optim.Adam(list(self.soft_q_net1.parameters()) + list(self.encoder.parameters()),
                                            lr=lr)
        self.soft_q_optimizer2 = optim.Adam(self.soft_q_net2.parameters(), lr=lr)
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        # Alpha
        target_alpha = getattr(config, "initial_alpha")
        self.log_alpha = torch.tensor([np.log(target_alpha)], dtype=torch.float32, requires_grad=True,
                                      device=self.device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr)
        self.alpha = target_alpha
        self.target_entropy = -act_dim
        self.gamma = getattr(config, "gamma")
        self.soft_tau = getattr(config, "tau")

    def set_manual_alpha(self, alpha_value):
        """
        手动设置 alpha 值，并将其同步到 log_alpha 以便后续 update 继续自动调整。
        """
        # 将标量转换为 Tensor 并确保在正确的设备上
        new_log_alpha = np.log(alpha_value)

        with torch.no_grad():
            self.log_alpha.fill_(new_log_alpha)

        # 同步更新实例属性 alpha
        self.alpha = alpha_value

    def get_action(self, obs, preference, deterministic=False, bypass_attention=False):
        # obs: (Seq, Feat) -> (1, Seq, Feat)
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        pref_tensor = torch.FloatTensor(preference).unsqueeze(0).to(self.device)

        decentralized = getattr(self.config, "decentralized_execution")
        with torch.no_grad():
            state_feat = self.encoder(
                obs_tensor,
                decentralized=decentralized,
                bypass_attention=bypass_attention,
            )
            action = self.policy_net.get_action(state_feat, pref_tensor, deterministic)

        return action.cpu().numpy()[0]

    def update(self, batch_size=512):
        if len(self.replay_buffer) < batch_size:
            return {}

        state, action, preference, reward, next_state, done = self.replay_buffer.sample(batch_size)
        # preference shape: (Batch, Pref_Dim)
        # reward shape: (Batch, Reward_Dim)

        # 1. Encoder Forward
        state_feat = self.encoder(state, decentralized=False)
        with torch.no_grad():
            next_state_feat = self.encoder(next_state, decentralized=False)

        # 2. Critic Update
        with torch.no_grad():
            new_next_action, next_log_prob = self.policy_net.evaluate(next_state_feat, preference)
            target_q1 = self.target_soft_q_net1(next_state_feat, new_next_action)
            target_q2 = self.target_soft_q_net2(next_state_feat, new_next_action)
            target_q_min = torch.min(target_q1, target_q2)

            # [Vectorized Bellman Update]
            # reward (B, Dim) + gamma * target_q (B, Dim) -> (B, Dim)
            # Alpha entropy term is usually scalar, broadcasted
            target_q_value = reward + (1 - done) * self.gamma * (target_q_min - self.alpha * next_log_prob)

        current_q1 = self.soft_q_net1(state_feat, action)
        current_q2 = self.soft_q_net2(state_feat.detach(), action)

        q1_loss = F.mse_loss(current_q1, target_q_value)
        q2_loss = F.mse_loss(current_q2, target_q_value)

        self.soft_q_optimizer1.zero_grad()
        q1_loss.backward()
        self.soft_q_optimizer1.step()

        self.soft_q_optimizer2.zero_grad()
        q2_loss.backward()
        self.soft_q_optimizer2.step()

        # 3. Actor Update
        state_feat_detached = state_feat.detach()
        new_action, log_prob = self.policy_net.evaluate(state_feat_detached, preference)
        q1_new = self.soft_q_net1(state_feat_detached, new_action)
        q2_new = self.soft_q_net2(state_feat_detached, new_action)
        q_min_new = torch.min(q1_new, q2_new)

        # [Dynamic Scalarization]
        scalar_q = torch.sum(preference * q_min_new, dim=1, keepdim=True)
        policy_loss = (self.alpha * log_prob - scalar_q).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()

        # 4. Alpha Update
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        self.alpha = self.log_alpha.exp()

        # 5. Soft Update
        for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.soft_tau) + param.data * self.soft_tau)
        for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.soft_tau) + param.data * self.soft_tau)

        return {
            "actor_loss": policy_loss.item(),
            "critic_loss": q1_loss.item(),
            "alpha": self.alpha.item() if isinstance(self.alpha, torch.Tensor) else self.alpha
        }

    def save(self, path):
        base_path = os.path.splitext(path)[0]
        torch.save(self.policy_net.state_dict(), base_path + "_actor.pt")
        torch.save(self.soft_q_net1.state_dict(), base_path + "_critic.pt")
        torch.save(self.encoder.state_dict(), base_path + "_encoder.pt")

    def load(self, path):
        base_path = os.path.splitext(path)[0]
        self.policy_net.load_state_dict(torch.load(base_path + "_actor.pt", map_location=self.device))
        self.soft_q_net1.load_state_dict(torch.load(base_path + "_critic.pt", map_location=self.device))
        self.encoder.load_state_dict(torch.load(base_path + "_encoder.pt", map_location=self.device))
