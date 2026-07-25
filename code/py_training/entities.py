import math
import random
from py_training.config import config
from py_training.utils import wrap_coordinate, get_shortest_distance_on_torus, random_float, perlin

# 常量提取
WORLD_WIDTH = config['world']['width']
WORLD_HEIGHT = config['world']['height']
IDLE_DECAY = config['energy']['decay']['I']
BASE_METABOLISM = config['energy']['decay']['base_metabolism']
SPEED_MULTIPLIER = config['speed']['multiplier']
PREY_MIN_SPEED = config['speed']['v_min_prey']
PREDATOR_MIN_SPEED = config['speed']['v_min_predator']
SPEED_ENERGY_FACTOR = config['speed']['f']
VISION_ENERGY_FACTOR = config['vision']['f']
RADIUS_FACTOR = config['entity']['radius_factor']
MINIMUM_RADIUS = config['entity']['minimum_radius']

WANDER_NOISE_SCALE = config['wandering']['SCALE']
WANDER_ANGLE_CHANGE = config['wandering']['MAX_ANGLE_CHANGE']
WANDER_SPEED_VARIANCE = config['wandering']['VARIANCE']
INERTIA_FACTOR = config['wandering']['I']


PREY_COLOR = "#00f0ff"
PREDATOR_COLOR = "#ff0000"

class Agent:
    """捕食者和猎物的基类
    // Paper-aligned: 2.1 Agents
    """
    _NEXT_ID = 1
    def __init__(self, x, y, energy, species):
        self.id = Agent._NEXT_ID
        Agent._NEXT_ID += 1
        self.x = x
        self.y = y
        self.vx = 0
        self.vy = 0
        self.energy = energy # // Paper-aligned: 2.1.1 Attributes - Energy
        self.species = species # 'prey' 或 'predator'
        self.color = PREY_COLOR if species == 'prey' else PREDATOR_COLOR
        self.alive = True
        self.reproduction_cooldown = 0
        self.wander_time = 0
        self.turn_cfg = config['turning'][species]
        self.lunge_cfg = config['lunge'][species]
        
        # 运动相关的内部状态
        angle = random_float() * math.pi * 2
        # Initialize velocity with base speed
        base_speed = self.get_base_speed()
        self.vx = math.cos(angle) * base_speed * SPEED_MULTIPLIER
        self.vy = math.sin(angle) * base_speed * SPEED_MULTIPLIER
        self.heading = _wrap_angle(math.atan2(self.vy, self.vx))
        self.omega = 0.0
        
        self.noise_offset = random_float() * 1000
        
        # 突袭状态
        self.is_lunging = False
        self.lunge_timer = 0
        self.lunge_started = False
        self.external_control = False
        self.control_dir = (0.0, 0.0)
        self.energy_gained = 0.0
        self.repro_energy_gained = 0.0
        
        self.update_radius()
        self.update_vision()

    def update_radius(self):
        """根据能量更新半径
        // Paper-aligned: 2.1.1 Attributes - Energy (Visual size mapped from energy)
        """
        self.radius = MINIMUM_RADIUS + math.sqrt(max(0.0, self.energy)) * RADIUS_FACTOR

    def update_vision(self):
        """根据能量更新视野范围
        // Paper-aligned: 2.1.2 Rules - Visual Range (VR(E) = a + E*f)
        """
        base_vision = config['vision'][f'a_{self.species}']
        self.vision_radius = base_vision + self.energy * VISION_ENERGY_FACTOR

    def get_base_speed(self):
        """根据能量计算基础速度
        // Paper-aligned: 2.1.1 Attributes - Speed (v(E) = v_min + E*f)
        """
        base_speed = config['speed'][f'base_{self.species}']
        return base_speed + max(0, self.energy) * SPEED_ENERGY_FACTOR

    def update_movement(self, dt):
        """更新位置和速度
        // Paper-aligned: 2.1.2 Rules - Moving & Lunging
        """
        if not self.alive: return

        # 1. 基础速度计算
        base_target_speed = self.get_base_speed()
        target_speed = base_target_speed
        
        if self.is_lunging:
            # // Paper-aligned: 2.1.2 Rules - Lunging (v_target = v_base * (1 + (f_base-1) * exp(-k*t)))
            self.lunge_timer += dt
            
            # 检查最大时间限制
            # maximum_time = base_time + (lunge_time_energy_coefficient * total_energy)
            t_max = self.lunge_cfg['t_max_base'] + self.lunge_cfg['t_max_energy_coeff'] * max(0.0, self.energy)
            if self.lunge_timer >= t_max:
                self.is_lunging = False
                self.lunge_timer = 0
                target_speed = base_target_speed
            else:
                speed_mult = 1 + (self.lunge_cfg['f_base'] - 1) * math.exp(-self.lunge_cfg['k'] * self.lunge_timer)
                target_speed *= speed_mult
                
                # // Paper-aligned: 2.1.2 Rules - Lunging (E_cost = C_base + t_lunge * E_decay * v_target)
                energy_cost = self.lunge_cfg['C_base'] + self.lunge_timer * self.lunge_cfg['E_decay'] * target_speed
                self.energy -= energy_cost * dt
        else:
            self.lunge_timer = 0
            if not self.external_control:
                # Perlin Noise wandering (brain-off)
                # // Paper-aligned: 2.1.2 Rules - Moving (Perlin noise-induced natural fluctuations)
                self.wander_time += dt
                noise_val = perlin.noise(self.noise_offset + self.wander_time * WANDER_NOISE_SCALE)
                angle_change = noise_val * WANDER_ANGLE_CHANGE * dt
                
                current_pixel_speed = math.sqrt(self.vx * self.vx + self.vy * self.vy)
                current_angle = math.atan2(self.vy, self.vx)
                new_angle = current_angle + angle_change
                
                speed_noise = perlin.noise(self.noise_offset + 500 + self.wander_time * WANDER_NOISE_SCALE * 2)
                speed_factor = 1 + speed_noise * WANDER_SPEED_VARIANCE
                target_speed = base_target_speed * speed_factor
                
                self.vx = math.cos(new_angle) * current_pixel_speed
                self.vy = math.sin(new_angle) * current_pixel_speed

        final_target_pixel_speed = target_speed * SPEED_MULTIPLIER
        if self.external_control:
            # // Paper-aligned: 3.2.2/3.2.3 (Decoupled direction vector from speed)
            ux, uy = self.control_dir
            if (ux * ux + uy * uy) > self.turn_cfg['eps']:
                target_heading = math.atan2(uy, ux)
            else:
                target_heading = self.heading
            dt_safe = max(dt, self.turn_cfg['eps'])
            e = _wrap_angle(target_heading - self.heading)
            omega_target = _clamp(e / dt_safe, -self.turn_cfg['omega_max'], self.turn_cfg['omega_max'])
            alpha = 1 - math.exp(-dt / self.turn_cfg['tau_turn'])
            self.omega = (1 - alpha) * self.omega + alpha * omega_target
            if not math.isfinite(self.omega):
                self.omega = 0.0
            self.heading = _wrap_angle(self.heading + self.omega * dt)
            self.vx = math.cos(self.heading) * final_target_pixel_speed
            self.vy = math.sin(self.heading) * final_target_pixel_speed
        else:
            # Apply Inertia to Speed Magnitude
            # // Paper-aligned: 2.1.2 Rules - Moving (Inertia-based smoothing)
            # NOTE: Inertia is bypassed for external control per user request for now
            current_pixel_speed = math.sqrt(self.vx * self.vx + self.vy * self.vy)
            inertia = 0 if self.is_lunging else INERTIA_FACTOR
            lerp_factor = 1 - math.pow(inertia, dt * 60)
            
            if current_pixel_speed > 0:
                new_pixel_speed = current_pixel_speed + (final_target_pixel_speed - current_pixel_speed) * lerp_factor
                
                # Enforce MIN_SPEED
                min_speed = PREY_MIN_SPEED if self.species == 'prey' else PREDATOR_MIN_SPEED
                min_pixel_speed = min_speed * SPEED_MULTIPLIER
                new_pixel_speed = max(new_pixel_speed, min_pixel_speed)
                
                # Update velocity vector with new speed
                ratio = new_pixel_speed / current_pixel_speed
                self.vx *= ratio
                self.vy *= ratio
            else:
                # 如果停止，赋予一个随机初始方向
                angle = random_float() * math.pi * 2
                new_pixel_speed = final_target_pixel_speed * lerp_factor
                self.vx = math.cos(angle) * new_pixel_speed
                self.vy = math.sin(angle) * new_pixel_speed

        # Update position (PBC)
        # // Paper-aligned: 2.1.2 Rules - Moving (Periodic Boundary Conditions)
        self.x = wrap_coordinate(self.x + self.vx * dt, WORLD_WIDTH)
        self.y = wrap_coordinate(self.y + self.vy * dt, WORLD_HEIGHT)
        was_external = self.external_control
        self.external_control = False
        if not was_external:
            self.heading = _wrap_angle(math.atan2(self.vy, self.vx))
            self.omega = 0.0

    def consume_energy(self, dt):
        """消耗能量
        // Paper-aligned: 2.1.2 Rules - Moving (E_cost = (I + M * currentSpeed) * dt)
        """
        if not self.alive: return

        current_speed = math.sqrt(self.vx * self.vx + self.vy * self.vy) / SPEED_MULTIPLIER
        move_decay_factor = config['energy']['decay'][f'M_{self.species}']
        
        # JS Entity.update does NOT use BASE_METABOLISM currently
        total_decay = IDLE_DECAY + (move_decay_factor * current_speed)
        self.energy -= total_decay * dt
        
        if self.energy <= config['death']['threshold']:
            self.alive = False
            self.energy = 0

    def lunge(self):
        """激活突袭"""
        if not self.is_lunging:
            self.is_lunging = True
            self.lunge_timer = 0
            self.lunge_started = True

    def stop_lunge(self):
        """停止突袭"""
        self.is_lunging = False
        self.lunge_timer = 0
        self.lunge_started = False

class Prey(Agent):
    def __init__(self, x, y, energy):
        super().__init__(x, y, energy, 'prey')

class Predator(Agent):
    def __init__(self, x, y, energy):
        super().__init__(x, y, energy, 'predator')

class Food:
    """食物资源类"""
    def __init__(self, x, y, energy):
        self.x = x
        self.y = y
        self.energy = energy
        self.max_energy = energy
        self.radius = self.update_radius()
        self.should_remove = False

    def update_radius(self):
        """根据剩余能量更新食物半径"""
        radius_min = config['food']['radius_min']
        multiplier = config['food']['radius_energy_multiplier']
        self.radius = radius_min + self.energy * multiplier
        return self.radius

    def consume(self, amount):
        """被猎物食用"""
        consumed = min(self.energy, amount)
        self.energy -= consumed
        if self.energy < config['food']['death_threshold']:
            self.should_remove = True
        self.update_radius()
        return consumed
def _clamp(value, min_val, max_val):
    return max(min_val, min(max_val, value))


def _wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi
