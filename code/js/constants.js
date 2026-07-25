/* ===============================
   GLOBAL BALANCING CONSTANTS
   =============================== */

import config from '../config/worldConfig.json' with { type: 'json' };

// World
export const WORLD_WIDTH = config.world.width;
export const WORLD_HEIGHT = config.world.height;
export const FPS = config.world.fps;
export const GRID_SIZE = config.world.grid_size;
export const WORLD_BORDER_COLOR = "#444";
export const WORLD_GRID_COLOR = "rgba(0, 255, 255, 0.05)";

// Removed difficulty selection configuration

// Population
export const INITIAL_PREY = config.population.initial_prey;
export const INITIAL_PREDATORS = config.population.initial_predators;

// Time Scaling
export const TIME_SCALING = 1; // 1.0 = normal, 2.0 = 2x speed, 0.5 = 0.5x speed

// Validation: ensure TIME_SCALING is within reasonable bounds (0.01 to 100)
export const VALID_TIME_SCALING = Math.max(0.01, Math.min(100, TIME_SCALING));

/**
 * Scales a duration for timers (setTimeout/setInterval).
 * @param {number} ms Duration in milliseconds
 * @returns {number} Scaled duration in milliseconds
 */
export function scaleDuration(ms) {
    return ms / VALID_TIME_SCALING;
}

// Energy
export const MAX_ENERGY = config.energy.max_energy;
export const STARVATION_THRESHOLD = config.energy.starvation_threshold;
export const PREY_BASE_ENERGY = config.energy.prey.base_energy;
export const PREY_INITIAL_ENERGY_MIN = config.energy.prey.initial_min;
export const PREY_INITIAL_ENERGY_MAX = config.energy.prey.initial_max;
export const PREDATOR_BASE_ENERGY = config.energy.predator.base_energy;
export const PREDATOR_INITIAL_ENERGY_MIN = config.energy.predator.initial_min;
export const PREDATOR_INITIAL_ENERGY_MAX = config.energy.predator.initial_max;


// Energy decay (per second)
export const IDLE_DECAY = config.energy.decay.I;
export const PREY_MOVE_DECAY = config.energy.decay.M_prey;
export const PREDATOR_MOVE_DECAY = config.energy.decay.M_predator;
export const BASE_METABOLISM = config.energy.decay.base_metabolism;

// Lunge (per species)
export const PREY_LUNGE_CONFIG = config.lunge.prey;
export const PREDATOR_LUNGE_CONFIG = config.lunge.predator;
export const LUNGE_PARTICLE_COUNT = 2;
export const LUNGE_PARTICLE_SPEED_MIN = 50;
export const LUNGE_PARTICLE_SPEED_MAX = 200; // 50 + 150
export const LUNGE_PARTICLE_RADIUS_MIN = 2;
export const LUNGE_PARTICLE_RADIUS_MAX = 7; // 2 + 5
export const LUNGE_PARTICLE_LIFE = 0.4;
export const LUNGE_PARTICLE_COLOR = "#ffffff";

// Speed scaling
export const PREY_MIN_SPEED = config.speed.v_min_prey;
export const PREDATOR_MIN_SPEED = config.speed.v_min_predator;
export const SPEED_MULTIPLIER = config.speed.multiplier;
export const MIN_SPEED_THRESHOLD = config.speed.min_threshold;
export const BASE_PREY_SPEED = config.speed.base_prey;
export const BASE_PREDATOR_SPEED = config.speed.base_predator;
export const SPEED_ENERGY_FACTOR = config.speed.f;

// Turning inertia (per species)
export const PREY_TURNING_CONFIG = config.turning.prey;
export const PREDATOR_TURNING_CONFIG = config.turning.predator;

// Death
export const DEATH_THRESHOLD = config.death.threshold;
export const DEATH_PARTICLE_COLOR = "#ff0000";
export const DEATH_PARTICLE_COUNT = 6;
export const DEATH_PARTICLE_LIFETIME = 0.8;
export const DEATH_PARTICLE_SPEED_MIN = 50;
export const DEATH_PARTICLE_SPEED_MAX = 150; // 50 + 100
export const DEATH_PARTICLE_RADIUS_MIN = 2;
export const DEATH_PARTICLE_RADIUS_MAX = 7; // 2 + 5

// Vision
export const PREY_BASE_VISION = config.vision.a_prey;
export const PREDATOR_BASE_VISION = config.vision.a_predator;
export const VISION_ENERGY_FACTOR = config.vision.f;
export const VISION_BORDER_WIDTH = 10;
export const PREY_VISION_COLOR = "rgba(0, 0, 255, 0.6)";
export const PREDATOR_VISION_COLOR = "rgba(255, 0, 0, 0.6)";

// Reproduction
export const REPRODUCTION_DISTANCE = config.reproduction.D_max;
export const REPRODUCTION_THRESHOLD = config.reproduction.E_min;
export const BIRTH_PARTICLE_COLOR = "#eadb16ff";
export const BIRTH_PARTICLE_COUNT = 8;
export const BIRTH_PARTICLE_LIFETIME = 1.0;
export const BIRTH_PARTICLE_SPEED_MIN = 50;
export const BIRTH_PARTICLE_SPEED_MAX = 200; // 50 + 150
export const BIRTH_PARTICLE_RADIUS_MIN = 3;
export const BIRTH_PARTICLE_RADIUS_MAX = 9; // 3 + 6
export const BIRTH_SHOCKWAVE_RADIUS_START = 10;
export const BIRTH_SHOCKWAVE_SPEED = 100;
export const BIRTH_SHOCKWAVE_DECAY = 2;

// Reproduction Probability Factors
export const PREY_REPRODUCTION_PROBABILITY = config.reproduction.prey.P_base;
export const PREY_MAX_REPRODUCING_PROBABILITY = config.reproduction.prey.max_reproducing_probability;
export const PREY_REPRODUCTION_CHECK_INTERVAL = config.reproduction.prey.check_interval;
export const PREY_REPRODUCTION_COOLDOWN = config.reproduction.prey.cooldown;
export const PREDATOR_REPRODUCTION_CHECK_INTERVAL = config.reproduction.predator.check_interval;
export const PREDATOR_REPRODUCTION_COOLDOWN = config.reproduction.predator.cooldown;

// Prey Reproduction
export const PREY_REPRODUCTION_OPTIMAL_DISTANCE = config.reproduction.prey.mu;
export const PREY_REPRODUCTION_ACCEPTABLE_RANGE = config.reproduction.prey.sigma;

export const REPRODUCTION_ENERGY_PERCENTAGE = config.reproduction.energy_percentage;
export const PROBABILITY_ENERGY_FACTOR = config.reproduction.f_ER;
export const OPTIMUM_DISTANCE_REPRODUCTION_FACTOR = config.reproduction.A;
// Predator Reproduction
export const PREDATOR_REPRODUCTION_PROBABILITY = config.reproduction.predator.P_base;
export const PREDATOR_MAX_REPRODUCING_PROBABILITY = config.reproduction.predator.max_reproducing_probability;
export const PREDATOR_REPRODUCTION_OPTIMAL_DISTANCE = config.reproduction.predator.mu;
export const PREDATOR_REPRODUCTION_ACCEPTABLE_RANGE = config.reproduction.predator.sigma;

// Food
export const INITIAL_FOOD_COUNT = config.food.initial_count;
export const FOOD_RADIUS_MIN = config.food.radius_min;
export const FOOD_RADIUS_ENERGY_MULTIPLIER = config.food.radius_energy_multiplier;
export const FOOD_MAX_ENERGY = config.food.max_energy;
export const FOOD_MIN_ENERGY = config.food.min_energy;
export const FOOD_DEATH_THRESHOLD = config.food.death_threshold;
export const FOOD_LIFETIME = config.food.lifetime;
export const FOOD_COLOR = "#00ff00"; // Green color for food
export const FOOD_SPAWN_INTERVAL_MIN = config.food.spawn_interval_min;
export const FOOD_SPAWN_INTERVAL_MAX = config.food.spawn_interval_max;
export const FOOD_MAX_COUNT = config.food.max_count;
export const FOOD_CONSUMPTION_RATE = config.food.consumption_rate;
export const PREDATOR_EAT_EFFICIENCY = config.food.predator_eat_efficiency;
export const FOOD_ENERGY_VARIANCE = config.food.energy_variance;

// Entity sizes
export const MINIMUM_RADIUS = config.entity.minimum_radius;
export const RADIUS_FACTOR = config.entity.radius_factor;

// Colors
export const PREY_COLOR = "#00f0ff";
export const PREDATOR_COLOR = "#ff0000";

// Wandering Behavior
export const WANDER_NOISE_SCALE = config.wandering.SCALE;
export const WANDER_ANGLE_CHANGE = config.wandering.MAX_ANGLE_CHANGE;
export const WANDER_SPEED_VARIANCE = config.wandering.VARIANCE;
export const INERTIA_FACTOR = config.wandering.I;

/* ===============================
   DETERMINISTIC RNG (Mulberry32)
   =============================== */

let seed = 12345;
export function setSeed(s) {
    seed = s;
}

export function random() {
    // Simple LCG for deterministic behavior across JS/Python
    seed = (1664525 * seed + 1013904223) | 0;
    return (seed >>> 0) / 4294967296;
}

/* ===============================
   ENERGY MAPPING FUNCTIONS
   =============================== */

/**
 * Calculates lunge energy cost based on lunge duration and target speed.
 * Revised formula to prevent numerical explosion:
 * E_cost = C_base + t_lunge * E_decay * v_target
 * (Changed v_target^2 to v_target)
 * @param {number} lungeTimer Duration the lunge has been active
 * @param {number} targetSpeed The target speed (logical units) during lunge
 * @returns {number} Energy cost per second
 */
export function LUNGE_ENERGY_COST_FORMULA(lungeTimer, targetSpeed, lungeCfg) {
    return lungeCfg.C_base + lungeTimer * lungeCfg.E_decay * targetSpeed;
}

/**
 * Calculates lunge speed multiplier based on lunge duration.
 * Formula: Multiplier = 1 + (f_base - 1) * e^(-k * t_lunge)
 * @param {number} lungeTimer Duration the lunge has been active
 * @returns {number} Speed multiplier factor
 */
export function LUNGE_SPEED_INCREASE_FORMULA(lungeTimer, lungeCfg) {
    // f_base = lungeCfg.f_base
    // k = lungeCfg.k
    return 1 + (lungeCfg.f_base - 1) * Math.exp(-lungeCfg.k * lungeTimer);
}

export function clamp(value, minVal, maxVal) {
    return Math.min(maxVal, Math.max(minVal, value));
}

export function wrapAngle(angle) {
    let a = (angle + Math.PI) % (2 * Math.PI);
    if (a < 0) a += 2 * Math.PI;
    return a - Math.PI;
}

/**
 * Calculates entity radius based on energy.
 * @param {number} energy 
 * @returns {number} Radius
 */
export function getEnergyToRadius(energy) {
    return MINIMUM_RADIUS + Math.sqrt(Math.max(0, energy)) * RADIUS_FACTOR;
}

/**
 * Calculates entity vision radius based on energy.
 * @param {number} energy 
 * @param {number} baseVision 
 * @returns {number} Vision Radius
 */
export function getEnergyToVision(energy, baseVision) {
    return baseVision + energy * VISION_ENERGY_FACTOR;
}

/**
 * Calculates entity base speed based on energy.
 * @param {number} energy 
 * @param {number} minSpeed
 * @returns {number} Speed
 */
export function getEnergyToSpeed(energy, baseSpeed) {
    return baseSpeed + Math.max(0, energy) * SPEED_ENERGY_FACTOR;
}

/**
 * Calculates food radius based on its energy content.
 * @param {number} energy 
 * @returns {number} Radius
 */
export function getFoodEnergyToRadius(energy) {
    return FOOD_RADIUS_MIN + energy * FOOD_RADIUS_ENERGY_MULTIPLIER;
}

/**
 * Wraps a coordinate within the world bounds (Periodic Boundary Conditions).
 * @param {number} value Coordinate value
 * @param {number} max Maximum bound (width or height)
 * @returns {number} Wrapped coordinate
 */
export function wrapCoordinate(value, max) {
    if (value < 0) {
        return value + max;
    }
    if (value >= max) {
        return value - max;
    }
    return value;
}

/**
 * Generates a random number following a Gaussian (Normal) distribution.
 * Uses the Box-Muller transform.
 * @param {number} mean The mean (center) of the distribution
 * @param {number} variance The variance of the distribution (stdDev^2)
 * @returns {number} A random number
 */
export function getGaussianRandom(mean, variance) {
    const stdDev = Math.sqrt(variance);
    let u = 0, v = 0;
    while(u === 0) u = random(); // Converting [0,1) to (0,1)
    while(v === 0) v = random();
    const num = Math.sqrt( -2.0 * Math.log( u ) ) * Math.cos( 2.0 * Math.PI * v );
    return num * stdDev + mean;
}

/**
 * Calculates the shortest distance between two points on a torus (PBC).
 * @param {number} x1 
 * @param {number} y1 
 * @param {number} x2 
 * @param {number} y2 
 * @returns {number} Shortest distance
 */
export function getShortestDistanceOnTorus(x1, y1, x2, y2) {
    let dx = Math.abs(x1 - x2);
    let dy = Math.abs(y1 - y2);

    if (dx > WORLD_WIDTH / 2) dx = WORLD_WIDTH - dx;
    if (dy > WORLD_HEIGHT / 2) dy = WORLD_HEIGHT - dy;

    return Math.sqrt(dx * dx + dy * dy);
}

/**
 * Calculates reproduction probability based on energy and distance.
 * @param {number} energy1 Parent 1 energy
 * @param {number} energy2 Parent 2 energy
 * @param {number} distance Distance between parents
 * @param {number} maxProbability Max reproduction probability for the species
 * @param {number} optimalDist Optimal reproduction distance for the species
 * @param {number} acceptableRange Acceptable range (SD) for distance
 * @returns {number} Probability (0.0 to 1.0)
 */
export function getReproductionProbability(energy1, energy2, distance, maxProbability, optimalDist, acceptableRange) {
    const avgEnergy = (energy1 + energy2) / 2;
    if (avgEnergy < REPRODUCTION_THRESHOLD) {
        return 0.0;
    }

    // Distance Factor (Gaussian Distribution)
    // Logic: Smooth bell curve peaking at optimalDist
    // Formula: Factor * exp(-((d - mu)^2) / (2 * sigma^2))
    
    const distDiff = distance - optimalDist;
    const gaussianFactor = Math.exp(-(distDiff * distDiff) / (2 * acceptableRange * acceptableRange));
    
    const prob = gaussianFactor * maxProbability;

    // Clamp between 0 and 1
    return Math.max(0.0, Math.min(1.0, prob));
}
