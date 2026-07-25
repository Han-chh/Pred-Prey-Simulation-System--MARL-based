import unittest
import math
from py_training.utils import wrap_coordinate, get_shortest_distance_on_torus, get_reproduction_probability
from py_training.entities import Prey, Predator, Food
from py_training.world import World
from py_training.config import config

class TestEcosystemMath(unittest.TestCase):
    """验证数学计算的准确性"""
    
    def test_pbc_wrapping(self):
        """测试周期性边界条件 (PBC)"""
        width = 100
        self.assertEqual(wrap_coordinate(105, width), 5)
        self.assertEqual(wrap_coordinate(-5, width), 95)
        self.assertEqual(wrap_coordinate(50, width), 50)

    def test_torus_distance(self):
        """测试环面上的最短距离计算"""
        # 假设世界宽度 8300 (来自 config)
        w = config['world']['width']
        # 跨越边界的距离
        d = get_shortest_distance_on_torus(10, 0, w - 10, 0)
        self.assertAlmostEqual(d, 20.0)

    def test_reproduction_probability(self):
        """测试繁殖概率计算"""
        # 能量足够且距离在最优值时，概率应接近 max_prob
        max_prob = 0.5
        optimal_dist = 170
        acceptable_range = 50
        e = config['reproduction']['E_min'] + 1.0
        prob = get_reproduction_probability(e, e, optimal_dist, max_prob, optimal_dist, acceptable_range)
        self.assertAlmostEqual(prob, max_prob, places=6)

class TestEcosystemLogic(unittest.TestCase):
    """测试生态系统逻辑和边界条件"""

    def test_initial_population_zero(self):
        """边界测试：初始数量为 0"""
        # 这里需要临时修改配置或模拟环境
        world = World()
        world.preys = []
        world.predators = []
        # 运行一步
        events = world.step(1.0/60.0)
        self.assertEqual(len(world.preys), 0)
        self.assertEqual(len(world.predators), 0)

    def test_predation_gains(self):
        """测试捕食获得的能量"""
        pred = Predator(100, 100, 50)
        prey = Prey(100, 100, 60)
        
        world = World()
        world.predators = [pred]
        world.preys = [prey]
        
        # 触发捕食 (在 step 中会调用 handle_single_predator_hunting)
        world.handle_single_predator_hunting(pred, 1.0/60.0)
        
        # 检查捕食者能量增加 (50 + 60 * 0.6 = 86)
        efficiency = config['food']['predator_eat_efficiency']
        expected_energy = 50 + 60 * efficiency
        self.assertAlmostEqual(pred.energy, expected_energy)
        # 检查猎物已死亡
        self.assertFalse(prey.alive)

if __name__ == "__main__":
    unittest.main()
