import assert from 'assert';
import path from 'path';
import { pathToFileURL } from 'url';
import { stepWorld } from '../simulator/world_step.js';

const constants = await import(pathToFileURL(path.resolve('/Users/hankchen/Desktop/code/js/constants.js')).href);
const { World } = await import(pathToFileURL(path.resolve('/Users/hankchen/Desktop/code/js/world.js')).href);

function setSeed(seed) {
  if (typeof constants.setSeed === 'function') constants.setSeed(seed);
}

function snapshot(world) {
  const pack = (a) => ({ id: a.id, x: a.x, y: a.y, vx: a.vx, vy: a.vy, energy: a.energy, alive: a.alive });
  return {
    preys: world.preys.map(pack),
    predators: world.predators.map(pack),
    foods: world.foods.map(f => ({ x: f.x, y: f.y, energy: f.energy, radius: f.radius })),
  };
}

function close(a, b, tol = 1e-6) {
  return Math.abs(a - b) <= tol;
}

function compareSnapshots(a, b) {
  assert.equal(a.preys.length, b.preys.length, 'prey count mismatch');
  assert.equal(a.predators.length, b.predators.length, 'predator count mismatch');
  assert.equal(a.foods.length, b.foods.length, 'food count mismatch');

  for (let i = 0; i < a.preys.length; i++) {
    assert.ok(close(a.preys[i].x, b.preys[i].x), 'prey x mismatch');
    assert.ok(close(a.preys[i].y, b.preys[i].y), 'prey y mismatch');
    assert.ok(close(a.preys[i].energy, b.preys[i].energy), 'prey energy mismatch');
  }
  for (let i = 0; i < a.predators.length; i++) {
    assert.ok(close(a.predators[i].x, b.predators[i].x), 'pred x mismatch');
    assert.ok(close(a.predators[i].y, b.predators[i].y), 'pred y mismatch');
    assert.ok(close(a.predators[i].energy, b.predators[i].energy), 'pred energy mismatch');
  }
  for (let i = 0; i < a.foods.length; i++) {
    assert.ok(close(a.foods[i].x, b.foods[i].x), 'food x mismatch');
    assert.ok(close(a.foods[i].y, b.foods[i].y), 'food y mismatch');
    assert.ok(close(a.foods[i].energy, b.foods[i].energy), 'food energy mismatch');
  }
}

const seed = 12345;
setSeed(seed);
const worldA = new World();
setSeed(seed);
const worldB = new World();

worldA.preyBrainOn = false;
worldA.predatorBrainOn = false;
worldB.preyBrainOn = false;
worldB.predatorBrainOn = false;

stepWorld(worldA, constants);
worldB.update(1 / (constants.FPS || 60));

compareSnapshots(snapshot(worldA), snapshot(worldB));
console.log('[TEST] consistency.test.js passed');
