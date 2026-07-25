/* ===============================
   BASE ENTITY CLASS
   =============================== */

import { 
    WORLD_WIDTH, WORLD_HEIGHT, DEATH_THRESHOLD, IDLE_DECAY,
    LUNGE_ENERGY_COST_FORMULA, LUNGE_SPEED_INCREASE_FORMULA,
    getEnergyToRadius, getEnergyToVision, getEnergyToSpeed,
    VISION_BORDER_WIDTH, PREY_VISION_COLOR, PREDATOR_VISION_COLOR, PREY_COLOR,
    MIN_SPEED_THRESHOLD, WANDER_NOISE_SCALE, WANDER_ANGLE_CHANGE, WANDER_SPEED_VARIANCE, INERTIA_FACTOR,
    PREY_MIN_SPEED, PREDATOR_MIN_SPEED,
    wrapCoordinate, getShortestDistanceOnTorus,
    SPEED_MULTIPLIER, random, clamp, wrapAngle
} from './constants.js';
import { perlin } from './perlin.js';

export class Entity {
    static nextId = 0;

    constructor(x, y, color, energy, speed = 100, baseVision = 100, moveDecay = 0.01, lungeCfg = null, turnCfg = null) {
        this.id = Entity.nextId++;
        this.x = x;
        this.y = y;
        this.color = color;
        this.energy = energy;
        this.baseSpeed = speed;
        this.baseVision = baseVision;
        this.moveDecay = moveDecay;
        this.alive = true;
        this.survivalTime = 0; // For fitness calculation
        this.reproductionCooldown = 0; // Cooldown timer
        
        // Lunge state
        this.isLunging = false;
        this.lungeTimer = 0;
        this.lungeRequested = false;
        this.lungeCfg = lungeCfg;

        // Turning inertia
        this.turnCfg = turnCfg || { tau_turn: 0.35, omega_max: 6.0, eps: 1e-6 };
        this.heading = 0;
        this.omega = 0;
        
        this.updateRadius();
        this.updateVision();

        // Initialize random direction
        const angle = random() * Math.PI * 2;
        this.vx = Math.cos(angle) * this.baseSpeed * SPEED_MULTIPLIER;
        this.vy = Math.sin(angle) * this.baseSpeed * SPEED_MULTIPLIER;
        this.heading = wrapAngle(Math.atan2(this.vy, this.vx));

        // Wandering state
        this.noiseOffset = random() * 1000; // Random offset for Perlin noise
        this.wanderTime = 0;
    }

    updateRadius() {
        // Radius is determined by energy: r = k * sqrt(E)
        // This ensures size grows slower as energy increases
        this.radius = getEnergyToRadius(this.energy);
    }

    updateVision() {
        // Vision range increases linearly with energy
        this.visionRadius = getEnergyToVision(this.energy, this.baseVision);
    }

    lunge(world = null) {
        this.lungeRequested = true;
        if (world && typeof world.spawnLungeParticles === 'function') {
            world.spawnLungeParticles(this);
        }
    }

    applyLunge(deltaTime, baseTargetSpeed, shouldLunge) {
        let targetSpeed = baseTargetSpeed;
        if (shouldLunge) {
            this.isLunging = true;
            this.lungeTimer += deltaTime;

            const tMax = this.lungeCfg.t_max_base + this.lungeCfg.t_max_energy_coeff * Math.max(0, this.energy);
            if (this.lungeTimer >= tMax) {
                this.isLunging = false;
                this.lungeTimer = 0;
                targetSpeed = baseTargetSpeed;
            } else {
                const speedMult = LUNGE_SPEED_INCREASE_FORMULA(this.lungeTimer, this.lungeCfg);
                targetSpeed *= speedMult;
                const energyCost = LUNGE_ENERGY_COST_FORMULA(this.lungeTimer, targetSpeed, this.lungeCfg);
                this.energy -= energyCost * deltaTime;
            }
        } else {
            this.isLunging = false;
            this.lungeTimer = 0;
        }
        return targetSpeed;
    }

    move(deltaTime, decision = null, world = null) {
        // Update speed based on energy
        let baseTargetSpeed = getEnergyToSpeed(this.energy, this.baseSpeed);
        let targetSpeed = baseTargetSpeed;
        let shouldLunge = false;
        
        if (decision) {
            // Apply decision from MAPPO model
            // decision: { direction: [ux, uy], lungeTime: float }
            shouldLunge = decision.lungeTime > 0.01;
            if (shouldLunge) {
                this.lunge(world);
            }
            targetSpeed = this.applyLunge(deltaTime, baseTargetSpeed, shouldLunge);
            this.lungeRequested = false;

            const finalTargetPixelSpeed = targetSpeed * SPEED_MULTIPLIER;

            // Turning inertia for brain-on heading
            const dirX = decision.direction[0];
            const dirY = decision.direction[1];
            const targetHeading = Number.isFinite(dirX) && Number.isFinite(dirY) && (dirX * dirX + dirY * dirY) > this.turnCfg.eps
                ? Math.atan2(dirY, dirX)
                : this.heading;
            const dtSafe = Math.max(deltaTime, this.turnCfg.eps);
            const e = wrapAngle(targetHeading - this.heading);
            let omegaTarget = clamp(e / dtSafe, -this.turnCfg.omega_max, this.turnCfg.omega_max);
            const alpha = 1 - Math.exp(-deltaTime / this.turnCfg.tau_turn);
            const alphaSafe = Number.isFinite(alpha) ? alpha : 1.0;
            this.omega = (1 - alphaSafe) * this.omega + alphaSafe * omegaTarget;
            if (!Number.isFinite(this.omega)) this.omega = 0;
            this.heading = wrapAngle(this.heading + this.omega * deltaTime);

            this.vx = Math.cos(this.heading) * finalTargetPixelSpeed;
            this.vy = Math.sin(this.heading) * finalTargetPixelSpeed;
        } else {
            shouldLunge = this.lungeRequested;
            targetSpeed = this.applyLunge(deltaTime, baseTargetSpeed, shouldLunge);
            this.lungeRequested = false;

            if (!shouldLunge) {
                // Wandering Logic (Perlin Noise & Inertia)
                this.wanderTime += deltaTime;
                const noiseVal = perlin.noise(this.noiseOffset + this.wanderTime * WANDER_NOISE_SCALE);
                const angleChange = noiseVal * WANDER_ANGLE_CHANGE * deltaTime;
                
                const currentPixelSpeed = Math.sqrt(this.vx * this.vx + this.vy * this.vy);
                const currentAngle = Math.atan2(this.vy, this.vx);
                const newAngle = currentAngle + angleChange;
                
                const speedNoise = perlin.noise(this.noiseOffset + 500 + this.wanderTime * WANDER_NOISE_SCALE * 2); 
                const speedFactor = 1 + speedNoise * WANDER_SPEED_VARIANCE;
                targetSpeed = baseTargetSpeed * speedFactor;
                
                this.vx = Math.cos(newAngle) * currentPixelSpeed;
                this.vy = Math.sin(newAngle) * currentPixelSpeed;
            }
        }

        // Apply Inertia to Speed Magnitude (Only if NOT using brain decision, 
        // as brain decision is assumed to be the final target velocity)
        if (!decision) {
            let currentPixelSpeed = Math.sqrt(this.vx * this.vx + this.vy * this.vy);
            const inertia = this.isLunging ? 0 : INERTIA_FACTOR;
            const lerpFactor = 1 - Math.pow(inertia, deltaTime * 60); 
            const finalTargetPixelSpeed = targetSpeed * SPEED_MULTIPLIER;
            let newPixelSpeed = currentPixelSpeed + (finalTargetPixelSpeed - currentPixelSpeed) * lerpFactor;
            
            let minSpeed = PREY_MIN_SPEED;
            if (this.color !== PREY_COLOR) {
                minSpeed = PREDATOR_MIN_SPEED;
            }
            const minPixelSpeed = minSpeed * SPEED_MULTIPLIER;
            newPixelSpeed = Math.max(newPixelSpeed, minPixelSpeed);
            
            if (currentPixelSpeed > MIN_SPEED_THRESHOLD) {
                this.vx = (this.vx / currentPixelSpeed) * newPixelSpeed;
                this.vy = (this.vy / currentPixelSpeed) * newPixelSpeed;
            } else {
                const angle = random() * Math.PI * 2;
                this.vx = Math.cos(angle) * newPixelSpeed;
                this.vy = Math.sin(angle) * newPixelSpeed;
            }
        }

        // Move
        this.x += this.vx * deltaTime;
        this.y += this.vy * deltaTime;

        // Apply Periodic Boundary Conditions (PBC)
        this.x = wrapCoordinate(this.x, WORLD_WIDTH);
        this.y = wrapCoordinate(this.y, WORLD_HEIGHT);

        if (!decision) {
            this.heading = wrapAngle(Math.atan2(this.vy, this.vx));
            this.omega = 0;
        }
    }

    update(world, deltaTime, decision = null) {
        // Apply energy decay
        // 1. Idle decay (constant)
        this.energy -= IDLE_DECAY * deltaTime;
        
        // 2. Movement decay (linear with speed/distance)
        const currentPixelSpeed = Math.sqrt(this.vx * this.vx + this.vy * this.vy);
        const currentSpeed = currentPixelSpeed / SPEED_MULTIPLIER;
        this.energy -= this.moveDecay * currentSpeed * deltaTime;

        // Check death threshold
        if (this.energy <= DEATH_THRESHOLD) {
            this.alive = false;
            return;
        }

        // Base update logic
        this.survivalTime += deltaTime;
        if (this.reproductionCooldown > 0) {
            this.reproductionCooldown -= deltaTime;
        }
        
        this.updateRadius();
        this.updateVision();
        
        this.move(deltaTime, decision, world);
    }

    draw(ctx, options = {}) {
        const showVision = options.showVision === true;
        const highlight = options.highlight === true;
        ctx.save();
        ctx.translate(this.x, this.y);
        
        // Draw visual range
        if (showVision) {
            ctx.beginPath();
            ctx.arc(0, 0, this.visionRadius, 0, Math.PI * 2);
            
            // Determine border color based on entity type (inferred from color)
            // Prey is cyan (#00f0ff), Predator is red (#ff0000)
            // We use explicit colors for the border as requested
            if (this.color === PREY_COLOR) {
                ctx.strokeStyle = PREY_VISION_COLOR; // Blue for Prey
            } else {
                ctx.strokeStyle = PREDATOR_VISION_COLOR; // Red for Predator
            }

            ctx.lineWidth = VISION_BORDER_WIDTH; // Thicker line
            ctx.stroke();
        }

        ctx.fillStyle = this.color;
        ctx.beginPath();
        ctx.arc(0, 0, this.radius, 0, Math.PI * 2);
        ctx.fill();

        if (highlight) {
            ctx.save();
            ctx.strokeStyle = "#ffd34d";
            ctx.lineWidth = 2.5;
            ctx.setLineDash([8, 6]);
            ctx.shadowColor = "rgba(255, 211, 77, 0.7)";
            ctx.shadowBlur = 10;
            ctx.beginPath();
            ctx.arc(0, 0, this.radius + 12, 0, Math.PI * 2);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.shadowBlur = 0;
            ctx.restore();
        }
        
        ctx.restore();
    }

    distanceTo(other) {
        return getShortestDistanceOnTorus(this.x, this.y, other.x, other.y);
    }
}
