import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from py_training.training.models.actor_critic import PredatorActor, PreyActor, Critic

class MAPPO:
    """Multi-Agent Proximal Policy Optimization 核心算法实现
    // Paper-aligned: 3.4 Policy Optimization
    """
    def __init__(self, obs_dim, state_dim, action_dim, config, species='predator'):
        self.config = config
        self.hp = config.hyperparameters
        self.device = torch.device(config.training.device)
        self.species = species
        
        # 根据物种选择 Actor 网络 (Decentralized Execution)
        # // Paper-aligned: 3.1 Algorithm Selection and Justification (CTDE)
        if species == 'predator':
            self.actor = PredatorActor(obs_dim, action_dim, config.model.hidden_dim).to(self.device)
        else:
            self.actor = PreyActor(obs_dim, action_dim, config.model.hidden_dim).to(self.device)
            
        # Centralized Critic (Conditions on Global State s_t)
        # // Paper-aligned: 3.4 Policy Optimization (Centralized critics during training)
        self.critic = Critic(state_dim, config.model.hidden_dim).to(self.device)
        
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.hp.actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.hp.critic_lr)
        
        self.actor_scheduler = None
        self.critic_scheduler = None
        
        self.mse_loss = nn.MSELoss()

    def set_schedulers(self, actor_scheduler, critic_scheduler=None):
        self.actor_scheduler = actor_scheduler
        self.critic_scheduler = critic_scheduler

    def select_action(self, obs, deterministic=False):
        """
        // Paper-aligned: 3.2.3 (Stochastic policies parameterize Gaussian action distributions)
        """
        obs = torch.FloatTensor(obs).to(self.device)
        with torch.no_grad():
            dist = self.actor.get_dist(obs)
            if deterministic:
                action = dist.mean
            else:
                action = dist.sample()
            action_log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        return action.cpu().numpy(), action_log_prob.cpu().numpy()

    def get_value(self, state):
        """
        // Paper-aligned: 3.4 (Centralized critic estimates value functions based on the global state)
        """
        state = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            value = self.critic(state)
        return value.cpu().numpy()

    def update(self, buffer):
        """
        严格遵循论文中的优化流程：
        // Paper-aligned: 3.4 Gradient Descent (Total loss function)
        L_total = L_clip(theta) - c1 * L_VF(phi) + c2 * S[pi](o_t)
        并最小化 -L_total
        """
        # 数据准备
        obs = torch.FloatTensor(buffer.obs).to(self.device)
        actions = torch.FloatTensor(buffer.actions).to(self.device)
        log_probs_old = torch.FloatTensor(buffer.log_probs).to(self.device)
        values_old = torch.FloatTensor(buffer.values).to(self.device)
        returns = torch.FloatTensor(buffer.returns).to(self.device)
        advantages = torch.FloatTensor(buffer.advantages).to(self.device)
        share_obs = torch.FloatTensor(buffer.share_obs).to(self.device)

        self.last_update_skipped = False
        if not (torch.isfinite(obs).all() and torch.isfinite(actions).all() and torch.isfinite(returns).all()
                and torch.isfinite(advantages).all() and torch.isfinite(values_old).all() and torch.isfinite(log_probs_old).all()):
            self.last_update_skipped = True
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        
        # 标准化优势函数 A_t
        adv_std = advantages.std()
        if torch.isfinite(adv_std) and adv_std.item() >= 1e-8:
            advantages = (advantages - advantages.mean()) / (adv_std + 1e-5)
        
        with torch.no_grad():
            var_y = torch.var(returns)
            explained_var = 1.0 - torch.var(returns - values_old) / (var_y + 1e-8)

        grad_norm_actor = 0.0
        grad_norm_critic = 0.0

        for _ in range(self.hp.ppo_epoch):
            # 1. 计算当前策略分布
            dist = self.actor.get_dist(obs)
            log_probs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
            entropy = dist.entropy().mean() # S[pi](o_t)
            if not torch.isfinite(log_probs).all() or not torch.isfinite(entropy).all():
                self.last_update_skipped = True
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            
            # 2. 计算概率比率 r_t(theta)
            # // Paper-aligned: 3.4 PPO Objective Clipped Loss Function (r_t(theta))
            ratio = torch.exp(log_probs - log_probs_old)
            if not torch.isfinite(ratio).all():
                ratio = torch.nan_to_num(ratio, nan=1.0, posinf=1.0, neginf=1.0)
            
            # 3. 计算 PPO Clipped Loss: L_clip
            # // Paper-aligned: 3.4 PPO Objective Clipped Loss Function (L^CLIP)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.hp.clip_param, 1.0 + self.hp.clip_param) * advantages
            l_clip = torch.min(surr1, surr2).mean()
            
            # 4. 计算 Value Function Loss: L_VF (MSE)
            # // Paper-aligned: 3.4 Gradient Descent (L^VF(phi))
            values = self.critic(share_obs)
            # 论文提到最小化 L_VF，通常使用 Clipped Value Loss 以增加稳定性
            value_pred_clipped = values_old + (values - values_old).clamp(-self.hp.clip_param, self.hp.clip_param)
            value_loss_1 = (returns - values).pow(2)
            value_loss_2 = (returns - value_pred_clipped).pow(2)
            l_vf = torch.max(value_loss_1, value_loss_2).mean()
            
            # 5. 构建总目标函数 L_total = L_clip - c1*L_vf + c2*entropy
            # // Paper-aligned: 3.4 Gradient Descent (Total loss function)
            c1 = self.hp.value_loss_coef
            c2 = self.hp.entropy_coef
            
            loss = -l_clip + c1 * l_vf - c2 * entropy
            if not torch.isfinite(loss).all():
                self.last_update_skipped = True
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            
            # 6. 梯度下降更新 θ 和 φ
            # // Paper-aligned: 3.4 Gradient Descent (Gradient update weights)
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            
            loss.backward()
            
            # 梯度裁剪
            grad_norm_actor = nn.utils.clip_grad_norm_(self.actor.parameters(), self.hp.max_grad_norm)
            grad_norm_critic = nn.utils.clip_grad_norm_(self.critic.parameters(), self.hp.max_grad_norm)
            
            if all(torch.isfinite(p.grad).all() for p in self.actor.parameters() if p.grad is not None) and \
               all(torch.isfinite(p.grad).all() for p in self.critic.parameters() if p.grad is not None):
                self.actor_optimizer.step()
                self.critic_optimizer.step()
            else:
                self.last_update_skipped = True
                return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            
            # 记录指标
            with torch.no_grad():
                clip_fraction = (torch.abs(ratio - 1.0) > self.hp.clip_param).float().mean()
                # 计算近似 KL 散度 (k3)
                approx_kl = ((ratio - 1) - torch.log(ratio)).mean()
            
        return (
            l_clip.item(),
            l_vf.item(),
            clip_fraction.item(),
            entropy.item(),
            approx_kl.item(),
            float(grad_norm_actor),
            float(grad_norm_critic),
            float(explained_var.item()),
        )

    def get_save_dict(self):
        state = {
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
        }
        if self.actor_scheduler:
            state['actor_scheduler_state_dict'] = self.actor_scheduler.state_dict()
        if self.critic_scheduler:
            state['critic_scheduler_state_dict'] = self.critic_scheduler.state_dict()
        return state

    def load_from_dict(self, state_dict):
        self.actor.load_state_dict(state_dict['actor_state_dict'])
        self.critic.load_state_dict(state_dict['critic_state_dict'])
        
        if 'actor_optimizer_state_dict' in state_dict:
            self.actor_optimizer.load_state_dict(state_dict['actor_optimizer_state_dict'])
        if 'critic_optimizer_state_dict' in state_dict:
            self.critic_optimizer.load_state_dict(state_dict['critic_optimizer_state_dict'])
        if self.actor_scheduler and 'actor_scheduler_state_dict' in state_dict:
            self.actor_scheduler.load_state_dict(state_dict['actor_scheduler_state_dict'])
        if self.critic_scheduler and 'critic_scheduler_state_dict' in state_dict:
            self.critic_scheduler.load_state_dict(state_dict['critic_scheduler_state_dict'])

    def save_model(self, path):
        torch.save(self.get_save_dict(), path)

    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.load_from_dict(checkpoint)
