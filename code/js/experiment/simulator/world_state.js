export function snapshotWorld(world) {
  const snapAgent = (a) => ({
    id: a.id,
    x: a.x,
    y: a.y,
    vx: a.vx,
    vy: a.vy,
    energy: a.energy,
    alive: a.alive,
    reproductionCooldown: a.reproductionCooldown ?? a.reproduction_cooldown ?? 0,
    isLunging: a.isLunging ?? a.is_lunging ?? false,
    lungeTimer: a.lungeTimer ?? a.lunge_timer ?? 0,
  });

  return {
    gameTime: world.gameTime,
    preys: world.preys.map(snapAgent),
    predators: world.predators.map(snapAgent),
    foods: world.foods.map(f => ({
      x: f.x,
      y: f.y,
      energy: f.energy,
      radius: f.radius,
      age: f.age,
    })),
  };
}
