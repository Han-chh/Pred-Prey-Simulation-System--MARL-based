import fs from 'fs';
import path from 'path';
import { ModelInference } from '../../inference.js';

export function createPolicyBridge() {
  const preyModel = new ModelInference();
  const predatorModel = new ModelInference();

  async function loadWeights(model, weightsPath) {
    const data = JSON.parse(fs.readFileSync(weightsPath, 'utf-8'));
    // Use internal initializer to avoid fetch/File APIs
    model._initializeEngine(data);
  }

  async function loadBoth({ weightsPredPath, weightsPreyPath }) {
    if (weightsPredPath) await loadWeights(predatorModel, weightsPredPath);
    if (weightsPreyPath) await loadWeights(preyModel, weightsPreyPath);
  }

  function inferActions(world) {
    const predatorActions = [];
    const preyActions = [];
    for (const p of world.predators) {
      const obs = world.getAgentObservation(p);
      const action = predatorModel.predictPredator(obs);
      predatorActions.push(action);
    }
    for (const p of world.preys) {
      const obs = world.getAgentObservation(p);
      const action = preyModel.predictPrey(obs);
      preyActions.push(action);
    }
    return { predatorActions, preyActions };
  }

  return { preyModel, predatorModel, loadBoth, inferActions };
}
