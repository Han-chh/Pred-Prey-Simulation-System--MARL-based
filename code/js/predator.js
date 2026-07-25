import { Entity } from './entity.js';
import { PREDATOR_COLOR, PREDATOR_BASE_ENERGY, BASE_PREDATOR_SPEED, PREDATOR_BASE_VISION, PREDATOR_EAT_EFFICIENCY, MAX_ENERGY, PREDATOR_MOVE_DECAY, PREDATOR_LUNGE_CONFIG, PREDATOR_TURNING_CONFIG } from './constants.js';

export class Predator extends Entity {
    constructor(x, y) {
        super(x, y, PREDATOR_COLOR, PREDATOR_BASE_ENERGY, BASE_PREDATOR_SPEED, PREDATOR_BASE_VISION, PREDATOR_MOVE_DECAY, PREDATOR_LUNGE_CONFIG, PREDATOR_TURNING_CONFIG);
    }

    static new_born(x, y) {
        return new Predator(x, y);
    }

    update(world, deltaTime, decision = null) {
        // Base update (movement, decay, death check)
        super.update(world, deltaTime, decision);
        
        // If dead, do nothing else
        if (!this.alive) return;

        // Hunting logic
        // Check collision with any prey
        for (let i = 0; i < world.preys.length; i++) {
            const prey = world.preys[i];
            
            // Skip dead prey
            if (!prey.alive) continue;

            // Simple collision check based on radii
            const dist = this.distanceTo(prey);
            const collisionDist = this.radius + prey.radius;

            if (dist < collisionDist) {
                // Eat the prey
                const gainedEnergy = prey.energy * PREDATOR_EAT_EFFICIENCY;
                this.energy = Math.min(MAX_ENERGY, this.energy + gainedEnergy);
                
                // Kill the prey
                prey.alive = false;
                if (world && world.stepCounters) {
                    world.stepCounters.predatorKillEvents += 1;
                }
                
                // Spawn blood particles for visual feedback
                world.spawnDeathParticles(prey.x, prey.y);
                
                // Only eat one prey per frame to avoid massive spikes/glitches
                break;
            }
        }
    }
}
