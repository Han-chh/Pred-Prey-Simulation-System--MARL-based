import fs from 'fs';
import path from 'path';
import { createSimulator } from '../simulator/index.js';

function writeCSV(p, rows) {
  fs.mkdirSync(path.dirname(p), { recursive: true });
  if (!rows.length) {
    fs.writeFileSync(p, '');
    return;
  }
  const headers = Object.keys(rows[0]);
  const lines = [headers.join(',')];
  for (const r of rows) {
    lines.push(headers.map(h => r[h]).join(','));
  }
  fs.writeFileSync(p, lines.join('\n'));
}

function writeJSON(p, obj) {
  fs.mkdirSync(path.dirname(p), { recursive: true });
  fs.writeFileSync(p, JSON.stringify(obj, null, 2));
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
  const allRuns = [];

  for (let i = 0; i < episodes; i++) {
    const runSeed = seed + i * 1009;
    sim.reset(runSeed);
    const out = sim.runEpisode({ maxSteps });
    const runDir = path.join(caseDir, `run_${i}`);
    writeCSV(path.join(runDir, 'progress.csv'), out.timeSeries.map(r => ({
      step: r.step,
      chase_progress_mean: r.chaseProgressMean,
      evasion_progress_mean: r.evasionProgressMean,
      avg_nnd_prey: r.avgNNDPrey,
      avg_nnd_pred: r.avgNNDPred,
    })));
    writeJSON(path.join(runDir, 'episode_summary.json'), out.episodeSummary);
    allRuns.push({ run: i, summary: out.episodeSummary });
    console.log(`[NON-PAIRED] ${label} run=${i + 1}/${episodes} doneReason=${out.doneReason} steps=${out.episodeSummary.steps}`);
  }

  writeJSON(path.join(caseDir, 'all_runs_summary.json'), allRuns);
}

async function main() {
  const outRoot = '/Users/hankchen/Desktop/code/js/experiment/non-paired';
  const weightsDir = '/Users/hankchen/Desktop/code/js/weights/all weights';
  const maxSteps = 20000;
  const seed = 42;
  const episodes = 10;

  await runCase({
    label: 'prey0M-pred0M',
    preyWeights: null,
    predWeights: null,
    mode: { prey: 'perlin', predator: 'perlin' },
    outDir: outRoot,
    maxSteps,
    seed,
    episodes,
  });

  await runCase({
    label: 'prey24M-pred24M',
    preyWeights: path.join(weightsDir, 'prey_24M.json'),
    predWeights: path.join(weightsDir, 'predator_24M.json'),
    mode: { prey: 'deterministic', predator: 'deterministic' },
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
