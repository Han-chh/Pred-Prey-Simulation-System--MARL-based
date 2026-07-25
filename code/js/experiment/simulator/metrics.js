function mean(arr, key) {
  if (!arr.length) return 0;
  let s = 0;
  for (const a of arr) s += a[key];
  return s / arr.length;
}

function toIdSet(arr) {
  const s = new Set();
  for (const a of arr) s.add(a.id);
  return s;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export function createMetricTracker() {
  return {
    prevIds: { prey: new Set(), predator: new Set() },
    lastDhatPred: new Map(),
    lastDhatPreyThreat: new Map(),
    lastDhatPreyFood: new Map(),
    lungeActive: new Map(),
    lungeCountPred: 0,
    lungeCountPrey: 0,
    lungeTimePred: 0,
    lungeTimePrey: 0,
  };
}

export function initPrevIds(world, tracker) {
  tracker.prevIds.prey = new Set(world.preys.map(p => p.id));
  tracker.prevIds.predator = new Set(world.predators.map(p => p.id));
}

export function updatePrevIds(world, tracker) {
  initPrevIds(world, tracker);
}

function nearestDistance(a, list) {
  let best = Infinity;
  for (const b of list) {
    const d = a.distanceTo(b);
    if (d < best) best = d;
  }
  return best;
}

function avgNND(agents) {
  if (agents.length < 2) return 0;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < agents.length; i++) {
    const a = agents[i];
    const vr = Number.isFinite(a.visionRadius) ? a.visionRadius : Infinity;
    let best = Infinity;
    for (let j = 0; j < agents.length; j++) {
      if (i === j) continue;
      const d = a.distanceTo(agents[j]);
      if (d <= vr && d < best) best = d;
    }
    if (Number.isFinite(best)) {
      sum += best;
      count += 1;
    }
  }
  return count ? sum / count : 0;
}

export function computeMetrics(world, tracker, stepIndex, dt) {
  const preyIds = toIdSet(world.preys);
  const predIds = toIdSet(world.predators);

  const birthsPrey = [...preyIds].filter(id => !tracker.prevIds.prey.has(id)).length;
  const birthsPred = [...predIds].filter(id => !tracker.prevIds.predator.has(id)).length;
  const deathsPrey = [...tracker.prevIds.prey].filter(id => !preyIds.has(id)).length;
  const deathsPred = [...tracker.prevIds.predator].filter(id => !predIds.has(id)).length;

  let chaseProgress = [];
  let evasionProgress = [];
  let forageProgress = [];

  for (const pred of world.predators) {
    const minDist = nearestDistance(pred, world.preys);
    if (Number.isFinite(minDist) && pred.visionRadius > 0) {
      const dhat = clamp(minDist / pred.visionRadius, 0, 1);
      const last = tracker.lastDhatPred.get(pred.id);
      if (last !== undefined) chaseProgress.push(last - dhat);
      tracker.lastDhatPred.set(pred.id, dhat);
    } else {
      tracker.lastDhatPred.delete(pred.id);
    }
  }

  for (const prey of world.preys) {
    const minPred = nearestDistance(prey, world.predators);
    if (Number.isFinite(minPred) && prey.visionRadius > 0) {
      const dhat = clamp(minPred / prey.visionRadius, 0, 1);
      const last = tracker.lastDhatPreyThreat.get(prey.id);
      if (last !== undefined) evasionProgress.push(dhat - last);
      tracker.lastDhatPreyThreat.set(prey.id, dhat);
    } else {
      tracker.lastDhatPreyThreat.delete(prey.id);
    }

    const minFood = nearestDistance(prey, world.foods);
    if (Number.isFinite(minFood) && prey.visionRadius > 0) {
      const dhat = clamp(minFood / prey.visionRadius, 0, 1);
      const last = tracker.lastDhatPreyFood.get(prey.id);
      if (last !== undefined) forageProgress.push(last - dhat);
      tracker.lastDhatPreyFood.set(prey.id, dhat);
    } else {
      tracker.lastDhatPreyFood.delete(prey.id);
    }
  }

  const avgNNDPrey = avgNND(world.preys);
  const avgNNDPred = avgNND(world.predators);
  const preyFoodEnergyGainStep = world.stepCounters ? world.stepCounters.preyFoodEnergyGain : 0;
  const predatorKillEventsStep = world.stepCounters ? world.stepCounters.predatorKillEvents : 0;

  let lungeStartPred = 0;
  let lungeStartPrey = 0;
  for (const pred of world.predators) {
    const isL = pred.isLunging || pred.is_lunging;
    const key = `pred-${pred.id}`;
    const was = tracker.lungeActive.get(key) || false;
    if (isL && !was) {
      tracker.lungeCountPred += 1;
      lungeStartPred += 1;
    }
    if (!isL && was) {
      const duration = pred.lungeTimer || pred.lunge_timer || 0;
      tracker.lungeTimePred += duration;
    }
    tracker.lungeActive.set(key, isL);
  }

  for (const prey of world.preys) {
    const isL = prey.isLunging || prey.is_lunging;
    const key = `prey-${prey.id}`;
    const was = tracker.lungeActive.get(key) || false;
    if (isL && !was) {
      tracker.lungeCountPrey += 1;
      lungeStartPrey += 1;
    }
    if (!isL && was) {
      const duration = prey.lungeTimer || prey.lunge_timer || 0;
      tracker.lungeTimePrey += duration;
    }
    tracker.lungeActive.set(key, isL);
  }

  return {
    step: stepIndex,
    preyCount: world.preys.length,
    predCount: world.predators.length,
    meanEnergyPrey: mean(world.preys, 'energy'),
    meanEnergyPred: mean(world.predators, 'energy'),
    birthsPrey,
    birthsPred,
    deathsPrey,
    deathsPred,
    captureCount: deathsPrey,
    lungeRatePreyStep: lungeStartPrey,
    lungeRatePredStep: lungeStartPred,
    avgNNDPrey,
    avgNNDPred,
    preyFoodEnergyGainStep,
    predatorKillEventsStep,
    chaseProgressMean: chaseProgress.length ? chaseProgress.reduce((a, b) => a + b, 0) / chaseProgress.length : 0,
    evasionProgressMean: evasionProgress.length ? evasionProgress.reduce((a, b) => a + b, 0) / evasionProgress.length : 0,
    forageProgressMean: forageProgress.length ? forageProgress.reduce((a, b) => a + b, 0) / forageProgress.length : 0,
  };
}
