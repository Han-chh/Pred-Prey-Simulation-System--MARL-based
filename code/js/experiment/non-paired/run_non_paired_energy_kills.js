import fs from 'fs';
import path from 'path';
import { createSimulator } from '../simulator/index.js';

function writeJSON(p, obj) {
  fs.mkdirSync(path.dirname(p), { recursive: true });
  fs.writeFileSync(p, JSON.stringify(obj, null, 2));
}

function writeCSV(p, rows) {
  fs.mkdirSync(path.dirname(p), { recursive: true });
  if (!rows.length) {
    fs.writeFileSync(p, '');
    return;
  }
  const headers = Object.keys(rows[0]);
  const lines = [headers.join(',')];
  for (const r of rows) lines.push(headers.map(h => r[h]).join(','));
  fs.writeFileSync(p, lines.join('\n'));
}

function binByStep(metrics, binSize, valueFn) {
  const bins = [];
  let acc = 0;
  let count = 0;
  let startStep = 1;
  for (let i = 0; i < metrics.length; i++) {
    acc += valueFn(metrics[i]);
    count += 1;
    if (count === binSize) {
      bins.push({ step: startStep + binSize - 1, value: acc });
      acc = 0;
      count = 0;
      startStep = i + 2;
    }
  }
  if (count > 0) {
    bins.push({ step: startStep + count - 1, value: acc });
  }
  return bins;
}

async function runCase({ label, preyWeights, predWeights, mode, outDir, maxSteps, seed, episodes }) {
  const sim = await createSimulator({
    configPath: '/Users/hankchen/Desktop/code/config/trainConfig.json',
    constantsPath: '/Users/hankchen/Desktop/code/js/constants.js',
    weightsPredPath: predWeights,
    weightsPreyPath: preyWeights,
    seed,
    mode,
  });

  const caseDir = path.join(outDir, label);
  const preyEnergyAll = [];
  const predKillsAll = [];
  const allSummaries = [];
  const start = Date.now();

  for (let i = 0; i < episodes; i++) {
    const runSeed = seed + i * 1009;
    sim.reset(runSeed);
    const out = sim.runEpisode({ maxSteps });
    const runDir = path.join(caseDir, `run_${i}`);

    const preyEnergyBins = binByStep(out.timeSeries, 100, r => r.preyFoodEnergyGainStep);
    const predKillBins = binByStep(out.timeSeries, 100, r => r.predatorKillEventsStep);

    writeCSV(path.join(runDir, 'prey_energy_intake.csv'), preyEnergyBins.map(r => ({ step: r.step, energy_intake: r.value })));
    writeCSV(path.join(runDir, 'predator_kill_events.csv'), predKillBins.map(r => ({ step: r.step, kill_events: r.value })));
    writeJSON(path.join(runDir, 'episode_summary.json'), out.episodeSummary);

    for (const row of preyEnergyBins) preyEnergyAll.push({ run: i, step: row.step, energy_intake: row.value });
    for (const row of predKillBins) predKillsAll.push({ run: i, step: row.step, kill_events: row.value });

    allSummaries.push({ run: i, ...out.episodeSummary });
    const elapsed = ((Date.now() - start) / 1000).toFixed(1);
    const extinctStep = out.doneReason === 'extinction' ? out.episodeSummary.steps : null;
    const reason = out.doneReason === 'extinction' ? `extinct@${extinctStep}` : 'time_limit';
    console.log(`[NON-PAIRED] ${elapsed}s ${label} run=${i + 1}/${episodes} done=${reason}`);
  }

  writeCSV(path.join(caseDir, 'prey_energy_intake_all.csv'), preyEnergyAll);
  writeCSV(path.join(caseDir, 'predator_kill_events_all.csv'), predKillsAll);
  writeCSV(path.join(caseDir, 'episode_summaries.csv'), allSummaries);
}

async function main() {
  const outRoot = '/Users/hankchen/Desktop/code/js/experiment/non-paired';
  const weightsDir = '/Users/hankchen/Desktop/code/js/weights/all weights';
  const maxSteps = 20000;
  const seed = 42;
  const episodes = 10;

  await runCase({
    label: 'prey0M-pred24M',
    preyWeights: null,
    predWeights: path.join(weightsDir, 'predator_24M.json'),
    mode: { prey: 'perlin', predator: 'deterministic' },
    outDir: outRoot,
    maxSteps,
    seed,
    episodes,
  });

  await runCase({
    label: 'prey24M-pred0M',
    preyWeights: path.join(weightsDir, 'prey_24M.json'),
    predWeights: null,
    mode: { prey: 'deterministic', predator: 'perlin' },
    outDir: outRoot,
    maxSteps,
    seed,
    episodes,
  });
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
