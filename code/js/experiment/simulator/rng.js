export function setSeed(seed, constants) {
  if (constants && typeof constants.setSeed === 'function') {
    constants.setSeed(seed);
  }
}

export function nextSeed(base, episodeIndex) {
  return base + episodeIndex * 10007;
}
