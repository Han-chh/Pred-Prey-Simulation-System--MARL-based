export function stepWorld(world, constants) {
  const dt = 1 / (constants.FPS || 60);
  world.update(dt);
  return world;
}
