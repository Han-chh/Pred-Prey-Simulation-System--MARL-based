import { Prey } from './prey.js';
import { Predator } from './predator.js';
import { 
    WORLD_WIDTH, WORLD_HEIGHT, 
    INITIAL_PREY, INITIAL_PREDATORS,
    INITIAL_FOOD_COUNT,
    FOOD_MAX_ENERGY, FOOD_MIN_ENERGY, FOOD_DEATH_THRESHOLD, FOOD_COLOR,
    FOOD_SPAWN_INTERVAL_MIN, FOOD_SPAWN_INTERVAL_MAX, FOOD_MAX_COUNT,
    FOOD_ENERGY_VARIANCE,
    PREY_INITIAL_ENERGY_MIN, PREY_INITIAL_ENERGY_MAX,
    PREDATOR_INITIAL_ENERGY_MIN, PREDATOR_INITIAL_ENERGY_MAX,
    REPRODUCTION_DISTANCE, REPRODUCTION_THRESHOLD, REPRODUCTION_ENERGY_PERCENTAGE,
    PREY_REPRODUCTION_COOLDOWN, PREDATOR_REPRODUCTION_COOLDOWN,
    PREY_REPRODUCTION_CHECK_INTERVAL, PREDATOR_REPRODUCTION_CHECK_INTERVAL,
    PREY_MAX_REPRODUCING_PROBABILITY,
    PREY_REPRODUCTION_OPTIMAL_DISTANCE, PREY_REPRODUCTION_ACCEPTABLE_RANGE,
    PREDATOR_MAX_REPRODUCING_PROBABILITY, PREDATOR_REPRODUCTION_OPTIMAL_DISTANCE, PREDATOR_REPRODUCTION_ACCEPTABLE_RANGE,
    BIRTH_PARTICLE_COLOR, BIRTH_PARTICLE_COUNT, BIRTH_PARTICLE_LIFETIME,
    BIRTH_PARTICLE_SPEED_MIN, BIRTH_PARTICLE_SPEED_MAX, BIRTH_PARTICLE_RADIUS_MIN, BIRTH_PARTICLE_RADIUS_MAX,
    BIRTH_SHOCKWAVE_RADIUS_START, BIRTH_SHOCKWAVE_SPEED, BIRTH_SHOCKWAVE_DECAY,
    DEATH_PARTICLE_COLOR, DEATH_PARTICLE_COUNT, DEATH_PARTICLE_LIFETIME,
    DEATH_PARTICLE_SPEED_MIN, DEATH_PARTICLE_SPEED_MAX, DEATH_PARTICLE_RADIUS_MIN, DEATH_PARTICLE_RADIUS_MAX,
    LUNGE_PARTICLE_COUNT, LUNGE_PARTICLE_SPEED_MIN, LUNGE_PARTICLE_SPEED_MAX,
    LUNGE_PARTICLE_RADIUS_MIN, LUNGE_PARTICLE_RADIUS_MAX, LUNGE_PARTICLE_LIFE, LUNGE_PARTICLE_COLOR,
    GRID_SIZE, WORLD_BORDER_COLOR, WORLD_GRID_COLOR,
    getFoodEnergyToRadius, getReproductionProbability, getShortestDistanceOnTorus, getGaussianRandom, random,
    MAX_ENERGY
} from './constants.js';
import { ModelInference } from './inference.js';

export class World {
    constructor(preyModel = null, predatorModel = null) {
        this.preys = [];
        this.predators = [];
        this.foods = [];
        this.effects = []; // Visual effects
        this.foodSpawnTimer = 0; // Timer for spawning food
        this.preyReproductionTimer = 0; // Timer for checking prey reproduction
        this.predatorReproductionTimer = 0; // Timer for checking predator reproduction
        this.gameTime = 0; // Scaled game time in seconds

        // Per-step counters for experiment metrics
        this.stepCounters = {
            preyFoodEnergyGain: 0,
            predatorKillEvents: 0,
        };

        // Brain/MAPPO Logic
        this.preyBrainOn = false;
        this.predatorBrainOn = false;
        this.preyModel = preyModel || new ModelInference();
        this.predatorModel = predatorModel || new ModelInference();

        // Statistics for optimization
        this.stats = {
            totalEncounters: 0,
            encounterCount: [],
            birthCount: [],
            preyCount: [],
            predatorCount: [],
            totalEnergy: [],
            timestamps: []
        };
        this.collectStats = false;
        this.statsHistoryLimit = 0; // 0 means unlimited
        this.activeEncounters = new Set(); // Tracks current predator-prey pairs in vision
        this.frameBirths = 0;
        this.gameTime = 0; // Scaled game time in seconds

        // Lunge Monitoring System
        this.lungeMonitor = {
            predator: { triggers: 0, durations: [], activeLunges: new Map(), visualSuccess: 0, totalFrames: 0 },
            prey: { triggers: 0, durations: [], activeLunges: new Map(), visualSuccess: 0, totalFrames: 0 },
            lastReportTime: 0
        };

        for (let i = 0; i < INITIAL_PREY; i++) {
            const p = Prey.new_born(random() * WORLD_WIDTH, random() * WORLD_HEIGHT);
            // Random initial energy
            p.energy = PREY_INITIAL_ENERGY_MIN + random() * (PREY_INITIAL_ENERGY_MAX - PREY_INITIAL_ENERGY_MIN);
            p.updateRadius();
            p.updateVision();
            this.preys.push(p);
        }

        for (let i = 0; i < INITIAL_PREDATORS; i++) {
            const p = Predator.new_born(random() * WORLD_WIDTH, random() * WORLD_HEIGHT);
            // Random initial energy
            p.energy = PREDATOR_INITIAL_ENERGY_MIN + random() * (PREDATOR_INITIAL_ENERGY_MAX - PREDATOR_INITIAL_ENERGY_MIN);
            p.updateRadius();
            p.updateVision();
            this.predators.push(p);
        }

        // Generate initial food
        this.generateInitialFood();
        
        // Initialize spawn timer
        this.resetFoodSpawnTimer();
    }

    resetFoodSpawnTimer() {
        this.foodSpawnTimer = FOOD_SPAWN_INTERVAL_MIN + random() * (FOOD_SPAWN_INTERVAL_MAX - FOOD_SPAWN_INTERVAL_MIN);
    }

    spawnFood() {
        // Use Gaussian distribution for food energy
        // Mean is the midpoint of the range
        const mean = (FOOD_MAX_ENERGY + FOOD_MIN_ENERGY) / 2;
        let energy = getGaussianRandom(mean, FOOD_ENERGY_VARIANCE);
        
        // Clamp energy to valid range to avoid issues
        energy = Math.max(FOOD_MIN_ENERGY, Math.min(FOOD_MAX_ENERGY, energy));

        const radius = getFoodEnergyToRadius(energy);
        
        // Random position
        const x = radius + random() * (WORLD_WIDTH - 2 * radius);
        const y = radius + random() * (WORLD_HEIGHT - 2 * radius);

        // Check for overlaps with existing foods and remove them
        for (let i = this.foods.length - 1; i >= 0; i--) {
            const food = this.foods[i];
            const dist = getShortestDistanceOnTorus(x, y, food.x, food.y);
            const combinedRadius = radius + food.radius;

            if (dist < combinedRadius) {
                // Overlap detected: Remove the old food
                this.foods.splice(i, 1);
            }
        }
        
        this.foods.push({
            x: x,
            y: y,
            energy: energy,
            maxEnergy: energy,
            radius: radius, // Store radius for optimization
            age: 0
        });
    }

    generateInitialFood() {
        for (let i = 0; i < INITIAL_FOOD_COUNT; i++) {
            this.spawnFood();
        }
    }



    // generateFood() removed as it was redundant


    clampPosition(entity) {
        if (entity.x < 0) entity.x = 0;
        if (entity.x > WORLD_WIDTH) entity.x = WORLD_WIDTH;
        if (entity.y < 0) entity.y = 0;
        if (entity.y > WORLD_HEIGHT) entity.y = WORLD_HEIGHT;
    }

    handleReproduction(population, EntityClass, maxProbability, optimalDist, acceptableRange, cooldown) {
        for (let i = 0; i < population.length; i++) {
            const p1 = population[i];
            
            // Check if parent 1 is ready
            if (p1.energy < REPRODUCTION_THRESHOLD || p1.reproductionCooldown > 0) continue;

            for (let j = i + 1; j < population.length; j++) {
                const p2 = population[j];
                
                // Check if parent 2 is ready
                if (p2.energy < REPRODUCTION_THRESHOLD || p2.reproductionCooldown > 0) continue;

                // Check distance
                const dist = getShortestDistanceOnTorus(p1.x, p1.y, p2.x, p2.y);
                const distSq = dist * dist;

                if (distSq < REPRODUCTION_DISTANCE * REPRODUCTION_DISTANCE) {
                    const probability = getReproductionProbability(p1.energy, p2.energy, dist, maxProbability, optimalDist, acceptableRange);

                    // Random check against probability
                    if (random() < probability) {
                        // Reproduction happens!
                        p1.reproductionCooldown = cooldown;
                        p2.reproductionCooldown = cooldown;

                        // Calculate midpoint
                        const midX = (p1.x + p2.x) / 2;
                        const midY = (p1.y + p2.y) / 2;

                        // Create offspring
                        const child = EntityClass.new_born(midX, midY);
                        
                        // Set child energy as percentage of parents' energy
                        child.energy = (p1.energy + p2.energy) * REPRODUCTION_ENERGY_PERCENTAGE;
                        
                        child.updateRadius(); // Ensure size matches new energy
                        child.updateVision(); // Ensure vision matches new energy
                        
                        population.push(child);
                        
                        // Visual effects
                        this.spawnBirthParticles(midX, midY);

                        if (this.collectStats) {
                            this.frameBirths++;
                        }

                        // Only one reproduction per entity per frame to keep it simple
                        break; 
                    }
                }
            }
        }
    }

    spawnBirthParticles(x, y) {
        for (let i = 0; i < BIRTH_PARTICLE_COUNT; i++) {
            const angle = random() * Math.PI * 2;
            const speed = BIRTH_PARTICLE_SPEED_MIN + random() * (BIRTH_PARTICLE_SPEED_MAX - BIRTH_PARTICLE_SPEED_MIN); 
            this.effects.push({
                x: x,
                y: y,
                vx: Math.cos(angle) * speed,
                vy: Math.sin(angle) * speed,
                radius: BIRTH_PARTICLE_RADIUS_MIN + random() * (BIRTH_PARTICLE_RADIUS_MAX - BIRTH_PARTICLE_RADIUS_MIN),
                color: BIRTH_PARTICLE_COLOR,
                alpha: 1.0,
                life: BIRTH_PARTICLE_LIFETIME,
                isParticle: true // Distinguish from shockwaves if needed
            });
        }
        
        // Add a shockwave too
        this.effects.push({
            x: x,
            y: y,
            radius: BIRTH_SHOCKWAVE_RADIUS_START, 
            color: BIRTH_PARTICLE_COLOR,
            alpha: 1.0,
            isShockwave: true
        });
    }

    spawnDeathParticles(x, y) {
        for (let i = 0; i < DEATH_PARTICLE_COUNT; i++) {
            const angle = random() * Math.PI * 2;
            const speed = DEATH_PARTICLE_SPEED_MIN + random() * (DEATH_PARTICLE_SPEED_MAX - DEATH_PARTICLE_SPEED_MIN);
            this.effects.push({
                x: x,
                y: y,
                vx: Math.cos(angle) * speed,
                vy: Math.sin(angle) * speed,
                radius: DEATH_PARTICLE_RADIUS_MIN + random() * (DEATH_PARTICLE_RADIUS_MAX - DEATH_PARTICLE_RADIUS_MIN),
                color: DEATH_PARTICLE_COLOR,
                alpha: 1.0,
                life: DEATH_PARTICLE_LIFETIME,
                isParticle: true
            });
        }
    }

    spawnLungeParticles(entity) {
        // Directional trail: opposite to movement
        // If entity is not moving much, default to random
        let baseAngle = 0;
        const speedSq = entity.vx * entity.vx + entity.vy * entity.vy;
        
        if (speedSq > 1) {
            baseAngle = Math.atan2(-entity.vy, -entity.vx);
        } else {
            baseAngle = random() * Math.PI * 2;
        }

        // Create a cone of particles behind the entity
        for (let i = 0; i < LUNGE_PARTICLE_COUNT; i++) {
            // Spread angle by +/- 0.5 radians (~30 degrees)
            const angle = baseAngle + (random() - 0.5) * 1.0; 
            const speed = LUNGE_PARTICLE_SPEED_MIN + random() * (LUNGE_PARTICLE_SPEED_MAX - LUNGE_PARTICLE_SPEED_MIN);
            
            this.effects.push({
                x: entity.x,
                y: entity.y,
                vx: Math.cos(angle) * speed,
                vy: Math.sin(angle) * speed,
                radius: LUNGE_PARTICLE_RADIUS_MIN + random() * (LUNGE_PARTICLE_RADIUS_MAX - LUNGE_PARTICLE_RADIUS_MIN),
                color: LUNGE_PARTICLE_COLOR,
                alpha: 0.9,
                life: LUNGE_PARTICLE_LIFE, // Short life
                isParticle: true
            });
        }
    }

    update(deltaTime) {
        // Reset per-step counters at the start of each update
        this.stepCounters.preyFoodEnergyGain = 0;
        this.stepCounters.predatorKillEvents = 0;

        this.gameTime += deltaTime;
        // Calculate radius for all foods based on energy
        // Mapping: 0 energy -> FOOD_RADIUS_MIN, FOOD_MAX_ENERGY -> FOOD_RADIUS_MAX
        this.foods.forEach(f => {
            f.age += deltaTime;
            f.radius = getFoodEnergyToRadius(f.energy);
            // let with_food_lifetime_condition = f.energy < FOOD_DEATH_THRESHOLD || f.age > FOOD_LIFETIME;
            let without_food_energy_condition = f.energy < FOOD_DEATH_THRESHOLD;
            if (without_food_energy_condition) {
                f.shouldRemove = true;
            }
        });
        
        // Remove empty foods
        this.foods = this.foods.filter(f => !f.shouldRemove);

        // Handle dynamic food spawning
        this.foodSpawnTimer -= deltaTime;
        if (this.foodSpawnTimer <= 0) {
            if (this.foods.length < FOOD_MAX_COUNT) {
                this.spawnFood();
            }
            this.resetFoodSpawnTimer();
        }

        // Pre-calculate decisions if brains are on
        this.preys.forEach(p => {
            let decision = null;
            if (this.preyBrainOn && this.preyModel.weights) {
                const obs = this.getAgentObservation(p);
                decision = this.preyModel.predictPrey(obs);
            }
            p.update(this, deltaTime, decision);
            
            // Track after update to ensure isLunging is set
            if (this.preyBrainOn) {
                this.trackLunge('prey', p, decision, deltaTime);
            } else {
                this.trackLunge('prey', p, null, deltaTime);
            }

            if (!p.alive) {
                this.spawnDeathParticles(p.x, p.y);
            }
        });

        this.predators.forEach(p => {
            let decision = null;
            if (this.predatorBrainOn && this.predatorModel.weights) {
                const obs = this.getAgentObservation(p);
                decision = this.predatorModel.predictPredator(obs);
            }
            p.update(this, deltaTime, decision);

            // Track after update
            if (this.predatorBrainOn) {
                this.trackLunge('predator', p, decision, deltaTime);
            } else {
                this.trackLunge('predator', p, null, deltaTime);
            }

            if (!p.alive) {
                this.spawnDeathParticles(p.x, p.y);
            }
        });

        this.preys = this.preys.filter(p => p.alive);
        this.predators = this.predators.filter(p => p.alive);

        // Report Lunge Stats every 10 seconds
        if (this.gameTime - this.lungeMonitor.lastReportTime > 10) {
            this.printLungeReport();
            this.lungeMonitor.lastReportTime = this.gameTime;
        }

        // Check reproduction at intervals
        this.preyReproductionTimer += deltaTime;
        if (this.preyReproductionTimer >= PREY_REPRODUCTION_CHECK_INTERVAL) {
            this.handleReproduction(this.preys, Prey, PREY_MAX_REPRODUCING_PROBABILITY, PREY_REPRODUCTION_OPTIMAL_DISTANCE, PREY_REPRODUCTION_ACCEPTABLE_RANGE, PREY_REPRODUCTION_COOLDOWN);
            this.preyReproductionTimer = 0;
        }

        this.predatorReproductionTimer += deltaTime;
        if (this.predatorReproductionTimer >= PREDATOR_REPRODUCTION_CHECK_INTERVAL) {
            this.handleReproduction(this.predators, Predator, PREDATOR_MAX_REPRODUCING_PROBABILITY, PREDATOR_REPRODUCTION_OPTIMAL_DISTANCE, PREDATOR_REPRODUCTION_ACCEPTABLE_RANGE, PREDATOR_REPRODUCTION_COOLDOWN);
            this.predatorReproductionTimer = 0;
        }

        // Update effects
        for (let i = this.effects.length - 1; i >= 0; i--) {
            const effect = this.effects[i];
            let isAlive = true;

            if (effect.isParticle) {
                effect.x += effect.vx * deltaTime;
                effect.y += effect.vy * deltaTime;
                effect.life -= deltaTime;
                if (effect.life <= 0) isAlive = false;
            } else if (effect.isShockwave) {
                effect.radius += BIRTH_SHOCKWAVE_SPEED * deltaTime;
                effect.alpha -= BIRTH_SHOCKWAVE_DECAY * deltaTime;
                if (effect.alpha <= 0) isAlive = false;
            }

            if (!isAlive) {
                this.effects[i] = this.effects[this.effects.length - 1];
                this.effects.pop();
            }
        }

        // Collect Statistics if enabled
        if (this.collectStats) {
            this.updateStats(deltaTime);
        }
    }

    updateStats() {
        // Record populations
        this.stats.preyCount.push(this.preys.length);
        this.stats.predatorCount.push(this.predators.length);
        this.stats.timestamps.push(this.gameTime * 1000); // Use scaled game time (ms)

        // Record Total Energy
        let totalEnergy = 0;
        for (const p of this.preys) totalEnergy += p.energy;
        for (const p of this.predators) totalEnergy += p.energy;
        this.stats.totalEnergy.push(totalEnergy);

        // Count Encounters (Vision-based)
        // We track *new* encounters (entering vision)
        const currentEncounters = new Set();
        let newEncounters = 0;
        
        for (const pred of this.predators) {
            for (const prey of this.preys) {
                const dist = pred.distanceTo(prey);
                if (dist <= pred.visionRadius) {
                    const key = `${pred.id}-${prey.id}`;
                    currentEncounters.add(key);
                    
                    if (!this.activeEncounters.has(key)) {
                        newEncounters++;
                        this.stats.totalEncounters++;
                    }
                }
            }
        }
        
        this.stats.encounterCount.push(newEncounters);
        this.activeEncounters = currentEncounters;

        // Record Births
        this.stats.birthCount.push(this.frameBirths);
        this.frameBirths = 0;
        
        // Enforce history limit if set
        if (this.statsHistoryLimit > 0 && this.stats.preyCount.length > this.statsHistoryLimit) {
            this.stats.preyCount.shift();
            this.stats.predatorCount.shift();
            this.stats.totalEnergy.shift();
            this.stats.timestamps.shift();
            this.stats.encounterCount.shift();
            this.stats.birthCount.shift();
        }
    }

    getAgentObservation(agent) {
        const R = agent.visionRadius;
        const maxE = MAX_ENERGY;
        
        // 1. self energy
        let res = [agent.energy / maxE];
        
        // 2. neighbors
        const neighbors = { predator: [], prey: [], food: [] };
        
        for (const other of this.predators) {
            if (other === agent) continue;
            const dist = agent.distanceTo(other);
            if (dist <= R) {
                const [dx, dy] = this.getEgocentricCoords(agent, other);
                neighbors.predator.push([dist, dx / R, dy / R, other.energy / maxE]);
            }
        }
        for (const other of this.preys) {
            if (other === agent) continue;
            const dist = agent.distanceTo(other);
            if (dist <= R) {
                const [dx, dy] = this.getEgocentricCoords(agent, other);
                neighbors.prey.push([dist, dx / R, dy / R, other.energy / maxE]);
            }
        }
        for (const other of this.foods) {
            const dist = agent.distanceTo(other);
            if (dist <= R) {
                const [dx, dy] = this.getEgocentricCoords(agent, other);
                neighbors.food.push([dist, dx / R, dy / R, other.energy / maxE]);
            }
        }

        // 3. Sort and pad
        const limits = { predator: 5, prey: 5, food: 3 };
        for (const key of ['predator', 'prey', 'food']) {
            neighbors[key].sort((a, b) => a[0] - b[0]);
            for (let i = 0; i < limits[key]; i++) {
                if (i < neighbors[key].length) {
                    // Paper-aligned: 3.2.1 (X = dx_norm, dy_norm, E_norm)
                    res.push(neighbors[key][i][1], neighbors[key][i][2], neighbors[key][i][3]);
                } else {
                    // Zero-padding
                    res.push(0, 0, 0);
                }
            }
        }
        return new Float32Array(res);
    }

    getEgocentricCoords(agent, target) {
        let dx = target.x - agent.x;
        let dy = target.y - agent.y;
        if (dx > WORLD_WIDTH / 2) dx -= WORLD_WIDTH;
        else if (dx < -WORLD_WIDTH / 2) dx += WORLD_WIDTH;
        if (dy > WORLD_HEIGHT / 2) dy -= WORLD_HEIGHT;
        else if (dy < -WORLD_HEIGHT / 2) dy += WORLD_HEIGHT;
        return [dx, dy];
    }

    /**
     * Track Lunge statistics for monitoring
     */
    trackLunge(type, agent, decision, deltaTime) {
        const monitor = this.lungeMonitor[type];
        // If decision is provided (brain on), check decision.lungeTime.
        // If decision is null (brain off), check agent.isLunging.
        const isTriggering = decision 
            ? (decision.lungeTime > 0.01) 
            : agent.isLunging;
        
        if (isTriggering) {
            // If not already lunging, it's a new trigger
            if (!monitor.activeLunges.has(agent.id)) {
                monitor.triggers++;
                monitor.activeLunges.set(agent.id, 0);
            }
            
            // Increment duration for this agent
            const currentDuration = monitor.activeLunges.get(agent.id) + deltaTime;
            monitor.activeLunges.set(agent.id, currentDuration);
            
            // Track visual success (if isLunging is set correctly in entity)
            if (agent.isLunging) {
                monitor.visualSuccess++;
            }
            monitor.totalFrames++;
        } else {
            // Lunge ended, record duration
            if (monitor.activeLunges.has(agent.id)) {
                monitor.durations.push(monitor.activeLunges.get(agent.id));
                monitor.activeLunges.delete(agent.id);
            }
        }
    }

    /**
     * Print a detailed analysis report to console
     */
    printLungeReport() {
        console.log(`%c --- LUNGE ANALYSIS REPORT (Time: ${this.gameTime.toFixed(1)}s) --- `, 'background: #222; color: #00ff00; font-weight: bold;');
        
        ['predator', 'prey'].forEach(type => {
            const m = this.lungeMonitor[type];
            const avgDuration = m.durations.length > 0 
                ? (m.durations.reduce((a, b) => a + b, 0) / m.durations.length).toFixed(3) 
                : "0.000";
            const maxDuration = m.durations.length > 0 
                ? Math.max(...m.durations).toFixed(3) 
                : "0.000";
            const visualRate = m.totalFrames > 0 
                ? (m.visualSuccess / m.totalFrames * 100).toFixed(1) 
                : "0.0";
            
            console.log(`%c[${type.toUpperCase()}]`, 'color: #ffaa00; font-weight: bold;');
            console.log(` - Triggers: ${m.triggers}`);
            console.log(` - Avg Duration: ${avgDuration}s (Max: ${maxDuration}s)`);
            console.log(` - Visual/Effect Sync Rate: ${visualRate}%`);
            console.log(` - Active Lunges: ${m.activeLunges.size}`);
        });
        console.log(' -------------------------------------------------- ');
    }

    draw(ctx, selectedIds = null) {
        // Draw boundary with neon glow
        ctx.strokeStyle = WORLD_BORDER_COLOR; 
        ctx.lineWidth = 5; 
        ctx.strokeRect(0, 0, WORLD_WIDTH, WORLD_HEIGHT);
        
        // Grid lines for "digital" feel
        ctx.strokeStyle = WORLD_GRID_COLOR;
        ctx.lineWidth = 1;
        const gridSize = GRID_SIZE;
        
        // Optimization: Only draw grid if visible? 
        // For now simple grid
        for(let x=0; x<=WORLD_WIDTH; x+=gridSize) {
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, WORLD_HEIGHT);
            ctx.stroke();
        }
        for(let y=0; y<=WORLD_HEIGHT; y+=gridSize) {
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(WORLD_WIDTH, y);
            ctx.stroke();
        }

        // Draw foods (Thick Border & Light Fill)
        this.foods.forEach(f => {
            ctx.save();
            ctx.translate(f.x, f.y);

            // 1. Light Fill
            ctx.beginPath();
            ctx.arc(0, 0, f.radius, 0, Math.PI * 2);
            ctx.fillStyle = FOOD_COLOR;
            ctx.globalAlpha = 0.2; // Light semi-transparent fill
            ctx.fill();

            // 2. Thick Border
            ctx.globalAlpha = 1.0;
            ctx.strokeStyle = FOOD_COLOR;
            ctx.lineWidth = 4; // Thicker border
            ctx.stroke();

            ctx.restore();
        });
        
        ctx.shadowBlur = 0; // Reset

        this.preys.forEach(p => {
            const isSelected = selectedIds && selectedIds.has(p.id);
            p.draw(ctx, { showVision: isSelected, highlight: isSelected });
        });
        this.predators.forEach(p => {
            const isSelected = selectedIds && selectedIds.has(p.id);
            p.draw(ctx, { showVision: isSelected, highlight: isSelected });
        });

        // Draw effects
        this.effects.forEach(effect => {
            ctx.save();
            ctx.globalAlpha = effect.alpha;
            ctx.fillStyle = effect.color;
            ctx.beginPath();
            ctx.arc(effect.x, effect.y, effect.radius, 0, Math.PI * 2);
            ctx.fill();
            
            // Shockwave ring (simplified)
            if (effect.isShockwave) {
                ctx.strokeStyle = "#fff";
                ctx.lineWidth = 2; 
                ctx.beginPath();
                ctx.arc(effect.x, effect.y, effect.radius * 0.9, 0, Math.PI * 2);
                ctx.stroke();
            }
            ctx.restore();
        });
    }

    // Remove consumeFood as it is handled in Prey class now (time-based)
    // consumeFood(food) { ... }
}
