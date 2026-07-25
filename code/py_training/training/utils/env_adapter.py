import numpy as np
from py_training.world import World
from py_training.utils import get_shortest_distance_on_torus
from py_training.training.utils.behavior_metrics import BehaviorMetrics

class EcosystemEnv:
    """生态系统环境适配器，实现文档要求的观察预处理和奖励函数"""
    def __init__(self, config):
        self.config = config
        self.world = World()
        self.max_steps = config.env.episode_length
        self.current_step = 0
        self.metrics = BehaviorMetrics(config)
        
        # 记录初始数量，用于固定观察维度 (MAPPO 要求固定 Agent 数量)
        self.num_predators = len(self.world.predators)
        self.num_preys = len(self.world.preys)
        
        # 记录上一帧的距离用于奖励塑形
        self.last_min_dist_to_prey = {} # {predator_id: dist}
        self.last_min_dist_to_food = {} # {prey_id: dist}
        self.last_energy_pred = {} # {predator_id: energy}
        self.last_energy_prey = {} # {prey_id: energy}

    @property
    def obs_dim(self):
        return self.config.env.predator_obs_dim

    @property
    def state_dim(self):
        # 捕食者: 6, 猎物: 6, 食物: 4 (sampling num_k * 5)
        num_food_slots = self.config.env.num_k * 5
        return self.num_predators * 6 + self.num_preys * 6 + num_food_slots * 4

    @property
    def num_agents(self):
        return len(self.world.preys) + len(self.world.predators)

    def reset(self):
        self.world = World()
        self.current_step = 0
        self.last_min_dist_to_prey = {}
        self.last_min_dist_to_food = {}
        self.last_energy_pred = {}
        self.last_energy_prey = {}
        self.metrics.reset()
        return self._get_obs(), self._get_state()

    def step(self, actions_data):
        """执行捕食者和猎物的动作"""
        actions_pred, actions_prey = actions_data
        # actions 形状: [num_predators, 3], [num_preys, 3]
        
        # 1. 应用捕食者动作
        for i, pred in enumerate(self.world.predators):
            if i < len(actions_pred):
                act = actions_pred[i]
                norm = np.linalg.norm(act[:2]) + 1e-8
                ux, uy = act[0]/norm, act[1]/norm
                pred.external_control = True
                pred.control_dir = (ux, uy)
                if act[2] > 0.01:
                    pred.lunge()
                else:
                    pred.stop_lunge()
        
        # 2. 应用猎物动作
        for i, prey in enumerate(self.world.preys):
            if i < len(actions_prey):
                act = actions_prey[i]
                norm = np.linalg.norm(act[:2]) + 1e-8
                ux, uy = act[0]/norm, act[1]/norm
                prey.external_control = True
                prey.control_dir = (ux, uy)
                if act[2] > 0.01:
                    prey.lunge()
                else:
                    prey.stop_lunge()

        # 3. 模拟一步
        dt = 1.0 / 60.0
        events = self.world.step(dt)
        self.current_step += 1
        step_metrics = self.metrics.update(self.world, dt)
        
        # 4. 获取反馈
        obs = self._get_obs()
        state = self._get_state()
        
        # 检查是否满足提前终止条件 (种群数量 <= 1)
        self.early_termination = False
        self.termination_reason = None
        if len(self.world.preys) <= 1:
            self.early_termination = True
            self.termination_reason = "prey_extinction"
        elif len(self.world.predators) <= 1:
            self.early_termination = True
            self.termination_reason = "predator_extinction"

        rewards_pred, rewards_prey = self._get_rewards(events)

        # Final numeric safety (do not crash vec_env)
        obs_pred, obs_prey = obs
        obs_pred = np.nan_to_num(obs_pred, nan=0.0, posinf=0.0, neginf=0.0)
        obs_prey = np.nan_to_num(obs_prey, nan=0.0, posinf=0.0, neginf=0.0)
        obs = (obs_pred, obs_prey)
        state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        rewards_pred = np.nan_to_num(rewards_pred, nan=0.0, posinf=0.0, neginf=0.0)
        rewards_prey = np.nan_to_num(rewards_prey, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 生成掩码 (1 = 存活, 0 = 死亡)
        # 捕食者掩码
        mask_pred = np.zeros((self.num_predators, 1))
        mask_pred[:len(self.world.predators)] = 1.0
        # 猎物掩码
        mask_prey = np.zeros((self.num_preys, 1))
        mask_prey[:len(self.world.preys)] = 1.0
        
        # 检查是否结束
        done = self.current_step >= self.max_steps or self.early_termination
        
        # 将提前终止原因放入 info (通过约定返回或者在 done 为 True 时特殊处理)
        info = {"termination_reason": self.termination_reason} if self.early_termination else {}
        info["metrics"] = step_metrics
        
        return obs, state, (rewards_pred, rewards_prey), done, (mask_pred, mask_prey), info

    def _get_obs(self):
        """生成符合文档要求的观察 (Egocentric, Normalized, Sorted, Masked)
        // Paper-aligned: 3.2.1 Input Preprocessing
        """
        # 返回固定数量的智能体观察，死亡的智能体用 0 填充
        obs_pred = []
        for i in range(self.num_predators):
            if i < len(self.world.predators):
                obs_pred.append(self._get_agent_obs(self.world.predators[i]))
            else:
                obs_pred.append(np.zeros(self.obs_dim))
            
        obs_prey = []
        for i in range(self.num_preys):
            if i < len(self.world.preys):
                obs_prey.append(self._get_agent_obs(self.world.preys[i]))
            else:
                obs_prey.append(np.zeros(self.obs_dim))
            
        return np.array(obs_pred), np.array(obs_prey)

    def _get_agent_obs(self, agent):
        """计算单个智能体的局部观察
        // Paper-aligned: 3.2.1 Input Preprocessing
        """
        R = agent.vision_radius
        max_e = self.world.config['energy']['max_energy']
        
        # 1. 自身能量
        res = [agent.energy / max_e]
        
        # 2. 邻居对象 (捕食者, 猎物, 食物)
        neighbors = {
            'predator': [],
            'prey': [],
            'food': []
        }
        
        # 搜索捕食者
        for other in self.world.predators:
            if other == agent: continue
            dist = get_shortest_distance_on_torus(agent.x, agent.y, other.x, other.y)
            if dist <= R:
                dx, dy = self._get_egocentric_coords(agent, other)
                # Paper-aligned: X = (dx_norm, dy_norm, E_norm)
                denom = max(R, 1e-6)
                neighbors['predator'].append((dist, dx/denom, dy/denom, other.energy/max_e))
                
        # 搜索猎物
        for other in self.world.preys:
            if other == agent: continue
            dist = get_shortest_distance_on_torus(agent.x, agent.y, other.x, other.y)
            if dist <= R:
                dx, dy = self._get_egocentric_coords(agent, other)
                # Paper-aligned: X = (dx_norm, dy_norm, E_norm)
                denom = max(R, 1e-6)
                neighbors['prey'].append((dist, dx/denom, dy/denom, other.energy/max_e))
                
        # 搜索食物
        for other in self.world.foods:
            dist = get_shortest_distance_on_torus(agent.x, agent.y, other.x, other.y)
            if dist <= R:
                dx, dy = self._get_egocentric_coords(agent, other)
                # Paper-aligned: X = (dx_norm, dy_norm, E_norm)
                denom = max(R, 1e-6)
                neighbors['food'].append((dist, dx/denom, dy/denom, other.energy/max_e))

        # 3. 排序并填充 (Masking/Zero-padding)
        # // Paper-aligned: 3.2.1 (Fixed-length, distance-sorted neighbor slots with masking)
        for key, n_list in neighbors.items():
            n_list.sort(key=lambda x: x[0]) # 按距离排序
            
            count = 0
            limit = getattr(self.config.env, f"num_{'p' if key=='predator' else 'q' if key=='prey' else 'k'}")
            
            for i in range(limit):
                if i < len(n_list):
                    res.extend([n_list[i][1], n_list[i][2], n_list[i][3]])
                else:
                    # Zero-padding
                    res.extend([0.0, 0.0, 0.0])
                    
        return np.array(res)

    def _get_egocentric_coords(self, agent, target):
        """获取以 agent 为中心的相对坐标 (考虑环面边界)"""
        dx = target.x - agent.x
        dy = target.y - agent.y
        
        if dx > self.world.width / 2: dx -= self.world.width
        elif dx < -self.world.width / 2: dx += self.world.width
        
        if dy > self.world.height / 2: dy -= self.world.height
        elif dy < -self.world.height / 2: dy += self.world.height
        
        return dx, dy

    def _get_state(self):
        """全局状态 (God-view)
        // Paper-aligned: 3.4 Policy Optimization (global state includes positions, velocities, energy levels, and alive status)
        """
        state = []
        max_e = self.world.config['energy']['max_energy']
        W, H = self.world.width, self.world.height
        
        # 1. 捕食者状态
        for i in range(self.num_predators):
            if i < len(self.world.predators):
                p = self.world.predators[i]
                state.extend([p.x/W, p.y/H, p.vx/10.0, p.vy/10.0, p.energy/max_e, 1.0])
            else:
                state.extend([0.0] * 6)
                
        # 2. 猎物状态
        for i in range(self.num_preys):
            if i < len(self.world.preys):
                q = self.world.preys[i]
                state.extend([q.x/W, q.y/H, q.vx/10.0, q.vy/10.0, q.energy/max_e, 1.0])
            else:
                state.extend([0.0] * 6)
                
        # 3. 食物状态 (采样固定数量)
        num_food_slots = self.config.env.num_k * 5 # 举例：采样更多食物
        for i in range(num_food_slots):
            if i < len(self.world.foods):
                f = self.world.foods[i]
                state.extend([f.x/W, f.y/H, f.energy/1000.0, 1.0])
            else:
                state.extend([0.0] * 4)
                
        return np.array(state)

    def _get_rewards(self, events):
        """实现文档要求的奖励函数
        // Paper-aligned: 3.3.1 Reward Function Design for MAPPO
        """
        # 如果已经触发提前终止，则屏蔽所有奖励，防止极端分布导致的异常值
        if self.early_termination:
            return np.zeros((self.num_predators, 1)), np.zeros((self.num_preys, 1))

        cfg = self.config.rewards
        dt = max(1.0 / 60.0, 1e-6) # 步长
        
        # 1. 捕食者奖励
        rewards_pred = []
        # Paper-aligned: penalty r_death is incurred upon death of any agent of the same species
        predator_death_penalty = cfg.r_death if self.world.deaths_predator > 0 else 0.0
        for i in range(self.num_predators):
            if i < len(self.world.predators):
                pred = self.world.predators[i]
                # Paper-aligned: r = w_survive * r_exist + w_energy * r_gain + w_repro * r_repro + shaping
                r = cfg.w_survive * cfg.r_exist
                r += predator_death_penalty
                
                # 能量变化率奖励 (鼓励保存能量，惩罚无效冲刺)
                if i in self.last_energy_pred:
                    delta_e = (pred.energy - self.last_energy_pred[i]) / dt
                    r += cfg.w_delta_energy * delta_e
                self.last_energy_pred[i] = pred.energy

                if pred.energy_gained > 0:
                    r += cfg.w_energy * pred.energy_gained * 2.0 # 增强捕猎反馈
                if pred.repro_energy_gained > 0:
                    r += cfg.w_repro * pred.repro_energy_gained
                
                # Reward Shaping (Predators only)
                # Paper-aligned: phi = beta * (d_{t-1} - d_t)
                min_dist_prey = 1e9
                if len(self.world.preys) > 0:
                    for prey in self.world.preys:
                        dist = get_shortest_distance_on_torus(pred.x, pred.y, prey.x, prey.y)
                        if dist < min_dist_prey: min_dist_prey = dist
                    
                    if i in self.last_min_dist_to_prey:
                        r += cfg.w_shaping * (self.last_min_dist_to_prey[i] - min_dist_prey)
                    self.last_min_dist_to_prey[i] = min_dist_prey
                else:
                    self.last_min_dist_to_prey.pop(i, None)
                
                rewards_pred.append([r])
            else:
                self.last_energy_pred.pop(i, None)
                rewards_pred.append([0.0])

        # 2. 猎物奖励
        rewards_prey = []
        # Paper-aligned: penalty r_death is incurred upon death of any agent of the same species
        prey_death_penalty = cfg.r_death if self.world.deaths_prey > 0 else 0.0
        for i in range(self.num_preys):
            if i < len(self.world.preys):
                prey = self.world.preys[i]
                # Paper-aligned: r = w_survive * r_exist + w_energy * r_gain + w_repro * r_repro
                r = cfg.w_survive * cfg.r_exist
                r += prey_death_penalty

                # 能量变化率奖励
                if i in self.last_energy_prey:
                    delta_e = (prey.energy - self.last_energy_prey[i]) / dt
                    r += cfg.w_delta_energy * delta_e
                self.last_energy_prey[i] = prey.energy

                if prey.energy_gained > 0:
                    r += cfg.w_energy * prey.energy_gained
                if prey.repro_energy_gained > 0:
                    r += cfg.w_repro * prey.repro_energy_gained
                
                # Reward Shaping (Preys - Dense feedback for foraging)
                # Helps preys learn to find food faster
                min_dist = 1e9
                if len(self.world.foods) > 0:
                    for food in self.world.foods:
                        dist = get_shortest_distance_on_torus(prey.x, prey.y, food.x, food.y)
                        if dist < min_dist: min_dist = dist
                    
                    if i in self.last_min_dist_to_food:
                        r += cfg.w_shaping * (self.last_min_dist_to_food[i] - min_dist)
                    self.last_min_dist_to_food[i] = min_dist
                else:
                    # 如果食物全部耗尽，停止该项奖励塑形
                    self.last_min_dist_to_food.pop(i, None)
                
                rewards_prey.append([r])
            else:
                self.last_energy_prey.pop(i, None)
                rewards_prey.append([0.0])
            
        return np.array(rewards_pred), np.array(rewards_prey)
