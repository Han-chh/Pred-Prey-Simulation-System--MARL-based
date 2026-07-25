import math
import random
import json
import os
import numpy as np
from py_training.world import World
from py_training.config import config

class SimulatedAnnealingTuner:
    """
    模拟退火算法 (Simulated Annealing) 用于优化生态系统参数
    // Paper-aligned: Phase 3 - Hyperparameter & World Parameter Optimization
    """
    def __init__(self, initial_temp=100.0, min_temp=0.1, alpha=0.95, max_iter=50):
        self.temp = initial_temp
        self.min_temp = min_temp
        self.alpha = alpha
        self.max_iter = max_iter
        
        # 待优化的邻域参数及其搜索范围
        self.param_bounds = {
            "speed_f": (0.5, 3.0),
            "prey_max_repro_prob": (0.3, 1.0),
            "predator_max_repro_prob": (0.1, 1.0),
            "energy_decay_I": (0.1, 0.5)
        }
        
        # 当前最优状态
        self.current_state = {
            "speed_f": config['speed']['f'],
            "prey_max_repro_prob": config['reproduction']['prey']['max_reproducing_probability'],
            "predator_max_repro_prob": config['reproduction']['predator']['max_reproducing_probability'],
            "energy_decay_I": config['energy']['decay']['I']
        }
        self.current_fitness = self.evaluate(self.current_state)
        self.best_state = self.current_state.copy()
        self.best_fitness = self.current_fitness

    def evaluate(self, state):
        """
        适应度函数：评估生态系统的稳定性与平衡性
        Fitness = (Avg_Prey_Life * Avg_Predator_Life) / (1 + abs(Ratio - 3.0))
        """
        # 临时更新全局配置
        config['speed']['f'] = state['speed_f']
        config['reproduction']['prey']['max_reproducing_probability'] = state['prey_max_repro_prob']
        config['reproduction']['predator']['max_reproducing_probability'] = state['predator_max_repro_prob']
        config['energy']['decay']['I'] = state['energy_decay_I']
        
        # 运行快速仿真 (例如 1000 步)
        world = World()
        dt = 1.0 / 60.0
        max_steps = 1000
        
        for _ in range(max_steps):
            world.step(dt)
            if len(world.preys) == 0 or len(world.predators) == 0:
                break
        
        # 计算适应度：倾向于维持稳定的捕食/被捕食比例且不灭绝
        prey_count = len(world.preys)
        pred_count = len(world.predators)
        
        if prey_count == 0 or pred_count == 0:
            return 0.0 # 灭绝是最低适应度
            
        ratio = prey_count / (pred_count + 1e-5)
        # 目标是比例接近 3.0 且总数较多
        fitness = (prey_count + pred_count * 3) / (1 + abs(ratio - 3.0))
        return fitness

    def get_neighbor(self, state):
        """
        生成邻域状态 (Neighbor Selection)
        """
        new_state = state.copy()
        param = random.choice(list(self.param_bounds.keys()))
        low, high = self.param_bounds[param]
        
        # 在当前值附近进行高斯扰动
        delta = (high - low) * 0.1 * random.gauss(0, 1)
        new_state[param] = max(low, min(high, new_state[param] + delta))
        return new_state

    def acceptance_probability(self, old_fitness, new_fitness, temp):
        """
        Metropolis 准则：接受概率
        """
        if new_fitness > old_fitness:
            return 1.0
        return math.exp((new_fitness - old_fitness) / temp)

    def tune(self):
        """
        运行模拟退火流程
        """
        print(f"开始模拟退火调优... 初始适应度: {self.current_fitness:.4f}")
        
        iteration = 0
        while self.temp > self.min_temp and iteration < self.max_iter:
            for _ in range(5): # 每个温度下尝试 5 次
                neighbor = self.get_neighbor(self.current_state)
                neighbor_fitness = self.evaluate(neighbor)
                
                # 计算接受概率
                ap = self.acceptance_probability(self.current_fitness, neighbor_fitness, self.temp)
                
                if ap > random.random():
                    self.current_state = neighbor
                    self.current_fitness = neighbor_fitness
                    
                    if self.current_fitness > self.best_fitness:
                        self.best_state = neighbor.copy()
                        self.best_fitness = self.current_fitness
                        print(f"Iter {iteration}: 找到更优状态! Fitness: {self.best_fitness:.4f}")
            
            # 温度衰减 (Cooling Schedule)
            self.temp *= self.alpha
            iteration += 1
            
        print(f"调优完成. 最优适应度: {self.best_fitness:.4f}")
        print(f"最优参数: {json.dumps(self.best_state, indent=2)}")
        return self.best_state

if __name__ == "__main__":
    tuner = SimulatedAnnealingTuner()
    best_params = tuner.tune()
    
    # 保存结果
    with open("config/sa_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
