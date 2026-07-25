import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
STD_MIN = 1e-4
STD_MAX = 10.0

class PredatorActor(nn.Module):
    """捕食者 Actor：单流策略 (单向追逐)
    // Paper-aligned: 3.2.2 Predator
    """
    def __init__(self, obs_dim, action_dim, hidden_dim=128):
        super(PredatorActor, self).__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # 输出：方向均值(2), 突袭时间均值(1)
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        mu = self.mu_head(x)
        # // Paper-aligned: 3.2.2 (Decoupling direction vector from speed & Softplus for lunge time)
        mu_dir = mu[:, :2]
        mu_dir = mu_dir / (mu_dir.norm(dim=-1, keepdim=True) + 1e-8) # Normalize(d)
        mu_lunge = F.softplus(mu[:, 2:3]) # Non-negative lunge duration
        
        mu = torch.cat([mu_dir, mu_lunge], dim=-1)
        log_std = torch.clamp(self.log_std_head(x), LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std).clamp(min=STD_MIN, max=STD_MAX)
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1.0, neginf=-1.0)
        std = torch.nan_to_num(std, nan=STD_MIN, posinf=STD_MAX, neginf=STD_MIN).clamp(min=STD_MIN, max=STD_MAX)
        return mu, std

    def get_dist(self, obs):
        mu, std = self.forward(obs)
        return Normal(mu, std)

class PreyActor(nn.Module):
    """猎物 Actor：双流策略 (寻食 + 逃逸) 带有门控机制
    // Paper-aligned: 3.2.3 Prey
    """
    def __init__(self, obs_dim, action_dim, hidden_dim=128):
        super(PreyActor, self).__init__()
        # 共享编码器
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 寻食头 (Foraging Head)
        self.foraging_mu = nn.Linear(hidden_dim, action_dim)
        self.foraging_std = nn.Linear(hidden_dim, action_dim)
        
        # 逃逸头 (Escaping Head)
        self.escaping_mu = nn.Linear(hidden_dim, action_dim)
        self.escaping_std = nn.Linear(hidden_dim, action_dim)
        
        # 门控网络 (Gating Network)
        self.gating = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        features = self.encoder(x)
        
        # Foraging stream
        f_mu = self.foraging_mu(features)
        f_mu_dir = f_mu[:, :2]
        f_mu_dir = f_mu_dir / (f_mu_dir.norm(dim=-1, keepdim=True) + 1e-8)
        f_mu_lunge = F.softplus(f_mu[:, 2:3])
        f_mu = torch.cat([f_mu_dir, f_mu_lunge], dim=-1)
        f_log_std = torch.clamp(self.foraging_std(features), LOG_STD_MIN, LOG_STD_MAX)
        f_std = torch.exp(f_log_std).clamp(min=STD_MIN, max=STD_MAX)
        
        # Escaping stream
        e_mu = self.escaping_mu(features)
        e_mu_dir = e_mu[:, :2]
        e_mu_dir = e_mu_dir / (e_mu_dir.norm(dim=-1, keepdim=True) + 1e-8)
        e_mu_lunge = F.softplus(e_mu[:, 2:3])
        e_mu = torch.cat([e_mu_dir, e_mu_lunge], dim=-1)
        e_log_std = torch.clamp(self.escaping_std(features), LOG_STD_MIN, LOG_STD_MAX)
        e_std = torch.exp(e_log_std).clamp(min=STD_MIN, max=STD_MAX)
        
        # Gating alpha
        # // Paper-aligned: 3.2.3 (Context-aware gating network alpha in [0, 1])
        alpha = torch.sigmoid(self.gating(features))
        
        # Fusion
        # // Paper-aligned: 3.2.3 (Vector-space fusion for direction & Time fusion for lunge)
        fused_dir = alpha * f_mu_dir + (1.0 - alpha) * e_mu_dir
        fused_dir = fused_dir / (fused_dir.norm(dim=-1, keepdim=True) + 1e-8)
        fused_lunge = alpha * f_mu_lunge + (1.0 - alpha) * e_mu_lunge
        
        mu = torch.cat([fused_dir, fused_lunge], dim=-1)
        std = alpha * f_std + (1.0 - alpha) * e_std
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1.0, neginf=-1.0)
        std = torch.nan_to_num(std, nan=STD_MIN, posinf=STD_MAX, neginf=STD_MIN).clamp(min=STD_MIN, max=STD_MAX)
        return mu, std

    def get_dist(self, obs):
        mu, std = self.forward(obs)
        return Normal(mu, std)

class Critic(nn.Module):
    """Critic 网络：估计状态价值 (V-value)
    // Paper-aligned: 3.3.2 Policy Optimization (Centralized critic)
    """
    def __init__(self, state_dim, hidden_dim=128):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.v_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.v_head(x)
