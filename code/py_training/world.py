import random
from py_training.config import config
from py_training.entities import Prey, Predator, Food
from py_training.utils import get_shortest_distance_on_torus, get_reproduction_probability, get_gaussian_random, random_float, set_seed

# Set fixed seed for deterministic behavior
set_seed(12345)

class World:
    """模拟世界类，管理所有实体和模拟步进"""
    def __init__(self):
        # 初始参数
        self.config = config
        self.width = config['world']['width']
        self.height = config['world']['height']
        
        self.preys = []
        self.predators = []
        self.foods = []
        
        # 计时器
        self.food_spawn_timer = 0
        self.prey_reproduction_timer = 0
        self.predator_reproduction_timer = 0
        
        # 统计数据
        self.events = []
        self.deaths_prey = 0
        self.deaths_predator = 0
        self.step_counters = {
            "kills": 0,
            "prey_births": 0,
            "predator_births": 0,
            "food_eaten": 0,
            "food_energy_consumed": 0.0,
            "food_spawned": 0
        }
        
        self.setup_initial_population()

    def setup_initial_population(self):
        """初始化种群 (1:1 port of JS logic)"""
        # 初始化猎物
        for _ in range(config['population']['initial_prey']):
            x = random_float() * self.width
            y = random_float() * self.height
            p = Prey(x, y, config['energy']['prey']['base_energy']) 
            p.energy = config['energy']['prey']['initial_min'] + random_float() * (
                config['energy']['prey']['initial_max'] - config['energy']['prey']['initial_min']
            )
            p.update_radius()
            p.update_vision()
            self.preys.append(p)
            
        # 初始化捕食者
        for _ in range(config['population']['initial_predators']):
            x = random_float() * self.width
            y = random_float() * self.height
            p = Predator(x, y, config['energy']['predator']['base_energy'])
            p.energy = config['energy']['predator']['initial_min'] + random_float() * (
                config['energy']['predator']['initial_max'] - config['energy']['predator']['initial_min']
            )
            p.update_radius()
            p.update_vision()
            self.predators.append(p)
            
        # 初始化食物
        for _ in range(config['food']['initial_count']):
            self.spawn_food()
        
        # Reset food spawn timer (matches JS resetFoodSpawnTimer)
        self.food_spawn_timer = config['food']['spawn_interval_min'] + random_float() * (
            config['food']['spawn_interval_max'] - config['food']['spawn_interval_min']
        )

    def spawn_food(self):
        """生成食物资源
        // Paper-aligned: 2.2.1 Food source (Gaussian distribution & Overlap check)
        """
        mean = (config['food']['max_energy'] + config['food']['min_energy']) / 2
        variance = config['food']['energy_variance']
        energy = get_gaussian_random(mean, variance)
        energy = max(config['food']['min_energy'], min(config['food']['max_energy'], energy))
        
        # 随机位置，确保在边界内
        radius_min = config['food']['radius_min']
        multiplier = config['food']['radius_energy_multiplier']
        approx_radius = radius_min + energy * multiplier
        
        x = approx_radius + random_float() * (self.width - 2 * approx_radius)
        y = approx_radius + random_float() * (self.height - 2 * approx_radius)
        
        # 检查重叠并替换
        new_food = Food(x, y, energy)
        for i in range(len(self.foods) - 1, -1, -1):
            f = self.foods[i]
            dist = get_shortest_distance_on_torus(x, y, f.x, f.y)
            if dist < (new_food.radius + f.radius):
                self.foods.pop(i)
                
        self.foods.append(new_food)
        if hasattr(self, "step_counters"):
            self.step_counters["food_spawned"] += 1

    def handle_reproduction(self, species_list, species_name, dt):
        """繁殖逻辑
        // Paper-aligned: 2.1.2 Rules - Reproducing
        """
        repro_cfg = config['reproduction']
        spec_cfg = repro_cfg[species_name]
        
        threshold = repro_cfg['E_min']
        cooldown = spec_cfg['cooldown']
        max_prob = spec_cfg['max_reproducing_probability']
        optimal_dist = spec_cfg['mu']
        acceptable_range = spec_cfg['sigma']
        energy_pct = repro_cfg['energy_percentage']
        
        new_borns = []
        for i in range(len(species_list)):
            p1 = species_list[i]
            if p1.energy < threshold or p1.reproduction_cooldown > 0:
                continue
                
            for j in range(i + 1, len(species_list)):
                p2 = species_list[j]
                if p2.energy < threshold or p2.reproduction_cooldown > 0:
                    continue
                    
                dist = get_shortest_distance_on_torus(p1.x, p1.y, p2.x, p2.y)
                if dist < repro_cfg['D_max']:
                    prob = get_reproduction_probability(
                        p1.energy, p2.energy, dist, 
                        max_prob, optimal_dist, acceptable_range
                    )
                    
                    if random_float() < prob:
                        # 成功繁殖
                        p1.reproduction_cooldown = cooldown
                        p2.reproduction_cooldown = cooldown
                        
                        mid_x = (p1.x + p2.x) / 2
                        mid_y = (p1.y + p2.y) / 2
                        child_energy = (p1.energy + p2.energy) * energy_pct
                        
                        if species_name == 'prey':
                            child = Prey(mid_x, mid_y, child_energy)
                        else:
                            child = Predator(mid_x, mid_y, child_energy)
                        p1.repro_energy_gained += child_energy
                        p2.repro_energy_gained += child_energy
                            
                        new_borns.append(child)
                        self.events.append(f"新生事件: {species_name.capitalize()} 出生，能量: {child_energy:.1f}")
                        if species_name == 'prey':
                            self.step_counters["prey_births"] += 1
                        else:
                            self.step_counters["predator_births"] += 1
                        break # 每个个体每帧只繁殖一次
                        
        species_list.extend(new_borns)

    def step(self, dt):
        """模拟一个时间步
        // Paper-aligned: 2.2 World & 2.1 Agents
        """
        self.events = []
        self.deaths_prey = 0
        self.deaths_predator = 0
        self.step_counters = {
            "kills": 0,
            "prey_births": 0,
            "predator_births": 0,
            "food_eaten": 0,
            "food_energy_consumed": 0.0,
            "food_spawned": 0
        }
        for p in self.preys:
            p.energy_gained = 0.0
            p.repro_energy_gained = 0.0
        for p in self.predators:
            p.energy_gained = 0.0
            p.repro_energy_gained = 0.0
        
        # 1. Update food radius and age
        for f in self.foods:
            f.update_radius()

        # 2. Handle food spawning
        self.food_spawn_timer -= dt
        if self.food_spawn_timer <= 0:
            if len(self.foods) < config['food']['max_count']:
                self.spawn_food()
            self.food_spawn_timer = config['food']['spawn_interval_min'] + random_float() * (
                config['food']['spawn_interval_max'] - config['food']['spawn_interval_min']
            )

        # 3. Update Preys
        for p in self.preys:
            p.consume_energy(dt)
            
            if not p.alive:
                self.events.append(f"死亡事件: Prey 死亡 (坐标: {p.x:.1f}, {p.y:.1f})")
                self.deaths_prey += 1
                continue
                
            if p.reproduction_cooldown > 0:
                p.reproduction_cooldown -= dt
                
            p.update_radius()
            p.update_vision()
            p.update_movement(dt)
            
            self.handle_single_prey_foraging(p, dt)

        # 4. Update Predators
        for p in self.predators:
            p.consume_energy(dt)
            
            if not p.alive:
                self.events.append(f"死亡事件: Predator 死亡 (坐标: {p.x:.1f}, {p.y:.1f})")
                self.deaths_predator += 1
                continue
                
            if p.reproduction_cooldown > 0:
                p.reproduction_cooldown -= dt
                
            p.update_radius()
            p.update_vision()
            p.update_movement(dt)
            
            self.handle_single_predator_hunting(p, dt)

        # 5. Filter dead entities
        self.preys = [p for p in self.preys if p.alive]
        self.predators = [p for p in self.predators if p.alive]

        # 6. Filter dead foods
        self.foods = [f for f in self.foods if f.energy >= config['food']['death_threshold']]

        # 7. Handle reproduction
        self.prey_reproduction_timer += dt
        if self.prey_reproduction_timer >= config['reproduction']['prey']['check_interval']:
            self.handle_reproduction(self.preys, 'prey', dt)
            self.prey_reproduction_timer = 0
            
        self.predator_reproduction_timer += dt
        if self.predator_reproduction_timer >= config['reproduction']['predator']['check_interval']:
            self.handle_reproduction(self.predators, 'predator', dt)
            self.predator_reproduction_timer = 0

        return self.events

    def handle_single_prey_foraging(self, prey, dt):
        """单个猎物的进食逻辑
        // Paper-aligned: 2.1.2 Rules - Foraging (Preys gain energy in range of food source)
        """
        rate = config['food']['consumption_rate']
        max_energy = config['energy']['max_energy']
        
        for food in self.foods:
            if food.energy <= 0: continue
            dist = get_shortest_distance_on_torus(prey.x, prey.y, food.x, food.y)
            if dist < food.radius:
                transfer = rate * dt
                if transfer > food.energy: transfer = food.energy
                if prey.energy + transfer > max_energy: transfer = max_energy - prey.energy
                if transfer > 0:
                    prey.energy += transfer
                    food.energy -= transfer
                    prey.energy_gained += transfer
                    self.step_counters["food_eaten"] += 1
                    self.step_counters["food_energy_consumed"] += transfer

    def handle_single_predator_hunting(self, pred, dt):
        """单个捕食者的狩猎逻辑
        // Paper-aligned: 2.1.2 Rules - Foraging (Predators gain energy from prey)
        """
        efficiency = config['food']['predator_eat_efficiency']
        max_energy = config['energy']['max_energy']
        
        for prey in self.preys:
            if not prey.alive: continue
            dist = get_shortest_distance_on_torus(pred.x, pred.y, prey.x, prey.y)
            if dist < (pred.radius + prey.radius):
                # // Paper-aligned: Fixed percentage of energy from prey's energy
                gain = prey.energy * efficiency
                actual_gain = min(gain, max_energy - pred.energy)
                pred.energy = pred.energy + actual_gain
                pred.energy_gained += actual_gain
                prey.alive = False
                self.deaths_prey += 1
                self.events.append(f"捕食事件: Predator 捕食了 Prey")
                self.step_counters["kills"] += 1
                break # 每一帧每个捕食者只捕食一个
