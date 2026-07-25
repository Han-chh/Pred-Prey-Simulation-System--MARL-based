import numpy as np

class ReplayBuffer:
    """MAPPO 经验回放池"""
    def __init__(self, num_agents, obs_dim, state_dim, action_dim, episode_length, num_envs):
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.episode_length = episode_length
        self.num_envs = num_envs
        
        self.reset()

    def reset(self):
        self.obs = np.zeros((self.episode_length, self.num_envs, self.num_agents, self.obs_dim))
        self.share_obs = np.zeros((self.episode_length, self.num_envs, self.num_agents, self.state_dim))
        self.actions = np.zeros((self.episode_length, self.num_envs, self.num_agents, self.action_dim))
        self.log_probs = np.zeros((self.episode_length, self.num_envs, self.num_agents, 1))
        self.rewards = np.zeros((self.episode_length, self.num_envs, self.num_agents, 1))
        self.values = np.zeros((self.episode_length, self.num_envs, self.num_agents, 1))
        self.masks = np.ones((self.episode_length, self.num_envs, self.num_agents, 1))
        
        self.returns = np.zeros_like(self.rewards)
        self.advantages = np.zeros_like(self.rewards)
        self.step = 0

    def insert(self, obs, share_obs, actions, log_probs, rewards, values, masks):
        self.obs[self.step] = obs
        self.share_obs[self.step] = share_obs
        self.actions[self.step] = actions
        self.log_probs[self.step] = log_probs
        self.rewards[self.step] = rewards
        self.values[self.step] = values
        self.masks[self.step] = masks
        self.step = (self.step + 1) % self.episode_length

    def compute_returns(self, next_value, gamma, gae_lambda):
        """使用 GAE 计算优势函数和回报
        // Paper-aligned: 3.4 Advantage Function (Generalized Advantage Estimation)
        """
        gae = 0
        for step in reversed(range(self.episode_length)):
            if step == self.episode_length - 1:
                # // Paper-aligned: delta = r + gamma * V(s_{t+1}) - V(s_t)
                delta = self.rewards[step] + gamma * next_value * self.masks[step] - self.values[step]
            else:
                delta = self.rewards[step] + gamma * self.values[step + 1] * self.masks[step] - self.values[step]
            # // Paper-aligned: A = sum (gamma * lambda)^k * delta
            gae = delta + gamma * gae_lambda * self.masks[step] * gae
            self.advantages[step] = gae
            self.returns[step] = self.advantages[step] + self.values[step]

    def get_data(self):
        # 将数据展平以便训练
        return FlattenedData(
            self.obs.reshape(-1, self.obs_dim),
            self.share_obs.reshape(-1, self.state_dim),
            self.actions.reshape(-1, self.action_dim),
            self.log_probs.reshape(-1, 1),
            self.returns.reshape(-1, 1),
            self.advantages.reshape(-1, 1),
            self.values.reshape(-1, 1)
        )

class FlattenedData:
    def __init__(self, obs, share_obs, actions, log_probs, returns, advantages, values):
        self.obs = obs
        self.share_obs = share_obs
        self.actions = actions
        self.log_probs = log_probs
        self.returns = returns
        self.advantages = advantages
        self.values = values
