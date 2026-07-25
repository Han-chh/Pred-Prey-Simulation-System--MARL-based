import math
import ctypes
from py_training.config import config

# 从配置中提取常量
WORLD_WIDTH = config['world']['width']
WORLD_HEIGHT = config['world']['height']
REPRODUCTION_THRESHOLD = config['reproduction']['E_min']
PROBABILITY_ENERGY_FACTOR = config['reproduction']['f_ER']
OPTIMUM_DISTANCE_REPRODUCTION_FACTOR = config['reproduction']['A']

# ===============================
# DETERMINISTIC RNG (Mulberry32)
# ===============================

_seed = 12345

def set_seed(s):
    global _seed
    _seed = s

def random_float():
    global _seed
    # Simple LCG for deterministic behavior across JS/Python
    # In JS: (1664525 * seed + 1013904223) | 0
    # The '| 0' in JS forces a 32-bit signed integer. 
    # Python equivalent using ctypes:
    _seed = ctypes.c_int32(1664525 * _seed + 1013904223).value
    # In JS: (seed >>> 0) / 4294967296
    # The '>>> 0' forces a 32-bit unsigned integer.
    return (_seed & 0xFFFFFFFF) / 4294967296.0

def get_gaussian_random(mean, variance):
    """生成高斯分布随机数 (使用与 JS 相同的算法)"""
    std_dev = math.sqrt(variance)
    u = 0.0
    v = 0.0
    while u == 0: u = random_float()
    while v == 0: v = random_float()
    num = math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)
    return num * std_dev + mean

def wrap_coordinate(value, max_val):
    """周期性边界条件处理 (PBC)"""
    return value % max_val

def get_shortest_distance_on_torus(x1, y1, x2, y2):
    """计算环面上的最短距离"""
    dx = abs(x1 - x2)
    dy = abs(y1 - y2)

    if dx > WORLD_WIDTH / 2:
        dx = WORLD_WIDTH - dx
    if dy > WORLD_HEIGHT / 2:
        dy = WORLD_HEIGHT - dy

    return math.sqrt(dx * dx + dy * dy)

def get_reproduction_probability(energy1, energy2, distance, max_prob, optimal_dist, acceptable_range):
    """计算繁殖概率
    // Paper-aligned: 2.1.2 Rules - Reproducing
    """
    avg_energy = (energy1 + energy2) / 2
    
    # 论文公式: P_R = 0 if avg_energy < E_min
    if avg_energy < REPRODUCTION_THRESHOLD:
        return 0.0

    dist_diff = distance - optimal_dist
    gaussian_factor = math.exp(-(dist_diff * dist_diff) / (2 * acceptable_range * acceptable_range))
    prob = gaussian_factor * max_prob

    # 限制在 0 和 1 之间
    return max(0.0, min(1.0, prob))

class Perlin:
    def __init__(self):
        self.p = [0] * 512
        self.permutation = [
            151,160,137,91,90,15,131,13,201,95,96,53,194,233,7,225,140,36,103,30,69,142,8,99,37,240,21,10,23,
            190,6,148,247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,57,177,33,
            88,237,149,56,87,174,20,125,136,171,168,68,175,74,165,71,134,139,48,27,166,
            77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,55,46,245,40,244,
            102,143,54,65,25,63,161,1,216,80,73,209,76,132,187,208,89,18,169,200,196,
            135,130,116,188,159,86,164,100,109,198,173,186,3,64,52,217,226,250,124,123,
            5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,189,28,42,
            223,183,170,213,119,248,152,2,44,154,163,70,221,153,101,155,167,43,172,9,
            129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,218,246,97,228,
            251,34,242,193,238,210,144,12,191,179,162,241,81,51,145,235,249,14,239,107,
            49,192,214,31,181,199,106,157,184,84,204,176,115,121,50,45,127,4,150,254,
            138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180
        ]
        for i in range(256):
            self.p[256 + i] = self.p[i] = self.permutation[i]

    def fade(self, t):
        return t * t * t * (t * (t * 6 - 15) + 10)

    def lerp(self, t, a, b):
        return a + t * (b - a)

    def grad(self, h, x, y, z):
        h = h & 15
        u = x if h < 8 else y
        v = y if h < 4 else (x if h in (12, 14) else z)
        return ((u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v))

    def noise(self, x):
        x_floor = math.floor(x)
        X = x_floor & 255
        x -= x_floor
        u = self.fade(x)
        A = self.p[X]
        B = self.p[X + 1]
        return self.lerp(u, self.grad(A, x, 0, 0), self.grad(B, x - 1, 0, 0))

perlin = Perlin()
