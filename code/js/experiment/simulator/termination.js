export function checkTermination({ stepIndex, maxSteps, world, prosperityTracker, config }) {
  if (world.preys.length === 0 || world.predators.length === 0) {
    return { done: true, reason: 'extinction' };
  }
  if (maxSteps && stepIndex >= maxSteps) {
    return { done: true, reason: 'time_limit' };
  }

  const preyTarget = config?.prosperity?.preyTarget ?? Infinity;
  const predTarget = config?.prosperity?.predTarget ?? Infinity;
  const window = config?.prosperity?.window ?? 0;

  if (window > 0 && world.preys.length >= preyTarget && world.predators.length >= predTarget) {
    prosperityTracker.count += 1;
  } else {
    prosperityTracker.count = 0;
  }

  if (window > 0 && prosperityTracker.count >= window) {
    return { done: true, reason: 'prosperity' };
  }

  return { done: false, reason: null };
}

export function createProsperityTracker() {
  return { count: 0 };
}
