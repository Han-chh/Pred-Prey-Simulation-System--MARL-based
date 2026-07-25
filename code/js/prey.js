import { Entity } from './entity.js';
import { PREY_COLOR, PREY_BASE_ENERGY, BASE_PREY_SPEED, PREY_BASE_VISION, FOOD_CONSUMPTION_RATE, MAX_ENERGY, PREY_MOVE_DECAY, PREY_LUNGE_CONFIG, PREY_TURNING_CONFIG } from './constants.js';

export class Prey extends Entity {
    constructor(x, y) {
        super(x, y, PREY_COLOR, PREY_BASE_ENERGY, BASE_PREY_SPEED, PREY_BASE_VISION, PREY_MOVE_DECAY, PREY_LUNGE_CONFIG, PREY_TURNING_CONFIG);
    }
    
    static new_born(x, y) {
        return new Prey(x, y);
    }

    update(world, deltaTime, decision = null) {
        // Base update (movement, decay, death check)
        super.update(world, deltaTime, decision);
        
        // If dead, do nothing else
        if (!this.alive) return;

        // Feeding logic
        world.foods.forEach(food => {
            // Skip if food is effectively empty
            if (food.energy <= 0) return;

            const dist = this.distanceTo(food);

            // Check if within food radius
            if (dist < food.radius) {
                // Calculate max possible transfer based on rate
                let transfer = FOOD_CONSUMPTION_RATE * deltaTime;

                // 1. Limit by available food energy
                if (transfer > food.energy) {
                    transfer = food.energy;
                }

                // 2. Limit by prey capacity (MAX_ENERGY)
                if (this.energy + transfer > MAX_ENERGY) {
                    transfer = MAX_ENERGY - this.energy;
                }

                // Execute transfer if valid
                if (transfer > 0) {
                    this.energy += transfer;
                    food.energy -= transfer;
                    if (world && world.stepCounters) {
                        world.stepCounters.preyFoodEnergyGain += transfer;
                    }
                }
            }
        });
    }
}
