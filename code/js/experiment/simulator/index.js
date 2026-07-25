import path from 'path';
import { fileURLToPath, pathToFileURL } from 'url';
import { loadConfig } from './config_loader.js';
import { setSeed, nextSeed } from './rng.js';
import { createPolicyBridge } from './policy_bridge.js';
import { stepWorld } from './world_step.js';
import { snapshotWorld } from './world_state.js';
import { computeMetrics, createMetricTracker, initPrevIds, updatePrevIds } from './metrics.js';
import { checkTermination, createProsperityTracker } from './termination.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export async function createSimulator({
  configPath,
  constantsPath,
  weightsPredPath,
  weightsPreyPath,
  seed,
  mode = 'deterministic',
}) {
  const { trainConfig, constants } = await loadConfig({ configPath, constantsPath });
  const { World } = await import(pathToFileURL(path.resolve(__dirname, '../../world.js')).href);

  const policy = createPolicyBridge();
  await policy.loadBoth({ weightsPredPath, weightsPreyPath });

  function buildWorld(currentSeed) {
    if (typeof currentSeed === 'number') setSeed(currentSeed, constants);
    const world = new World(policy.preyModel, policy.predatorModel);
    if (typeof mode === 'object' && mode !== null) {
      const preyMode = mode.prey ?? 'deterministic';
      const predMode = mode.predator ?? 'deterministic';
      world.preyBrainOn = preyMode !== 'perlin';
      world.predatorBrainOn = predMode !== 'perlin';
    } else if (mode === 'perlin') {
      world.preyBrainOn = false;
      world.predatorBrainOn = false;
    } else {
      world.preyBrainOn = true;
      world.predatorBrainOn = true;
    }
    return world;
  }

  let world = buildWorld(seed ?? trainConfig.seed ?? 0);
  let stepIndex = 0;
  const tracker = createMetricTracker();
  initPrevIds(world, tracker);
  let prosperityTracker = createProsperityTracker();

  function reset(newSeed) {
    const s = typeof newSeed === 'number' ? newSeed : (seed ?? trainConfig.seed ?? 0);
    world = buildWorld(s);
    stepIndex = 0;
    initPrevIds(world, tracker);
    prosperityTracker = createProsperityTracker();
    return snapshotWorld(world);
  }

  function step(maxSteps) {
    stepWorld(world, constants);
    stepIndex += 1;
    const metrics = computeMetrics(world, tracker, stepIndex, 1 / (constants.FPS || 60));
    updatePrevIds(world, tracker);

    const term = checkTermination({
      stepIndex,
      maxSteps,
      world,
      prosperityTracker,
      config: trainConfig,
    });

    return { state: snapshotWorld(world), metrics, done: term.done, doneReason: term.reason };
  }

  function runEpisode({ maxSteps }) {
    const timeSeries = [];
    let done = false;
    let doneReason = null;
    while (!done) {
      const out = step(maxSteps);
      timeSeries.push(out.metrics);
      done = out.done;
      doneReason = out.doneReason;
      if (maxSteps && stepIndex >= maxSteps) break;
    }
    const episodeSummary = summarizeEpisode(timeSeries, doneReason, tracker);
    return { episodeSummary, timeSeries, doneReason };
  }

  function runMany({ episodes, maxSteps, seeds }) {
    const summaries = [];
    const outputs = [];
    for (let i = 0; i < episodes; i++) {
      const s = seeds?.[i] ?? nextSeed(seed ?? trainConfig.seed ?? 0, i);
      reset(s);
      const out = runEpisode({ maxSteps });
      summaries.push(out.episodeSummary);
      outputs.push(out);
    }
    return { summaries, outputs };
  }

  function summarizeEpisode(timeSeries, doneReason, trackerRef) {
    const last = timeSeries[timeSeries.length - 1] || {};
    const avg = (key) => timeSeries.length ? timeSeries.reduce((a, b) => a + (b[key] ?? 0), 0) / timeSeries.length : 0;
    const steps = timeSeries.length;
    const kSteps = steps / 1000.0;
    const lungeRatePred = kSteps > 0 ? (trackerRef.lungeCountPred / kSteps) : 0;
    const lungeRatePrey = kSteps > 0 ? (trackerRef.lungeCountPrey / kSteps) : 0;
    const lungeAvgTimePred = trackerRef.lungeCountPred > 0 ? (trackerRef.lungeTimePred / trackerRef.lungeCountPred) : 0;
    const lungeAvgTimePrey = trackerRef.lungeCountPrey > 0 ? (trackerRef.lungeTimePrey / trackerRef.lungeCountPrey) : 0;
    return {
      doneReason,
      steps,
      finalPrey: last.preyCount ?? 0,
      finalPred: last.predCount ?? 0,
      meanPreyEnergy: avg('meanEnergyPrey'),
      meanPredEnergy: avg('meanEnergyPred'),
      totalPreyBirths: timeSeries.reduce((a, b) => a + (b.birthsPrey ?? 0), 0),
      totalPredBirths: timeSeries.reduce((a, b) => a + (b.birthsPred ?? 0), 0),
      totalPreyDeaths: timeSeries.reduce((a, b) => a + (b.deathsPrey ?? 0), 0),
      totalPredDeaths: timeSeries.reduce((a, b) => a + (b.deathsPred ?? 0), 0),
      lungeRatePredPerK: lungeRatePred,
      lungeRatePreyPerK: lungeRatePrey,
      lungeAvgTimePred: lungeAvgTimePred,
      lungeAvgTimePrey: lungeAvgTimePrey,
    };
  }

  return { reset, step, runEpisode, runMany, trainConfig, constants };
}
