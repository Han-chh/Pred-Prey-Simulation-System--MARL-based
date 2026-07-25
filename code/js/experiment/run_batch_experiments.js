import fs from 'fs';
import path from 'path';
import { createSimulator } from './simulator/index.js';

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    const key = argv[i];
    if (!key.startsWith('--')) continue;
    const k = key.slice(2);
    const v = argv[i + 1];
    if (v && !v.startsWith('--')) {
      args[k] = v;
      i++;
    } else {
      args[k] = true;
    }
  }
  return args;
}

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
  for (const r of rows) {
    lines.push(headers.map(h => r[h]).join(','));
  }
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

function binAvg(metrics, binSize, valueFn) {
  const bins = [];
  let acc = 0;
  let count = 0;
  let startStep = 1;
  for (let i = 0; i < metrics.length; i++) {
    acc += valueFn(metrics[i]);
    count += 1;
    if (count === binSize) {
      bins.push({ step: startStep + binSize - 1, value: acc / count });
      acc = 0;
      count = 0;
      startStep = i + 2;
    }
  }
  if (count > 0) {
    bins.push({ step: startStep + count - 1, value: acc / count });
  }
  return bins;
}

async function main() {
  const args = parseArgs(process.argv);
  const configPath = args.config || '/Users/hankchen/Desktop/code/config/trainConfig.json';
  const constantsPath = args.constants || '/Users/hankchen/Desktop/code/js/constants.js';
  const weightsDir = args.weightsDir || '/Users/hankchen/Desktop/code/js/weights/all weights';
  const outDir = args.out || '/Users/hankchen/Desktop/code/js/experiment/output';
  const episodes = parseInt(args.episodes || '10', 10);
  const maxSteps = parseInt(args.maxSteps || '20000', 10);
  const seed = args.seed ? parseInt(args.seed, 10) : 42;

  const modelSteps = [0, 4, 8, 12, 16, 20, 24];

  console.log('[INFO] MacBook Air M4: parallel runs are possible but JS is single-threaded; default is sequential for determinism.');

  for (const m of modelSteps) {
    const tag = `${m}M`;
    const modelDir = path.join(outDir, tag);
    const weightsPredPath = m === 0 ? null : path.join(weightsDir, `predator_${tag}.json`);
    const weightsPreyPath = m === 0 ? null : path.join(weightsDir, `prey_${tag}.json`);
    const mode = m === 0 ? 'perlin' : 'deterministic';

    const sim = await createSimulator({
      configPath,
      constantsPath,
      weightsPredPath,
      weightsPreyPath,
      seed,
      mode,
    });

    const allSummaries = [];
    const naturalGrowthPreyAll = [];
    const naturalGrowthPredAll = [];
    const nndAll = [];

    const start = Date.now();

    for (let ep = 0; ep < episodes; ep++) {
      sim.reset(seed + ep * 1009 + m * 17);
      const out = sim.runEpisode({ maxSteps });

      const elapsed = ((Date.now() - start) / 1000).toFixed(1);
      const extinctStep = out.doneReason === 'extinction' ? out.episodeSummary.steps : null;
      const reason = out.doneReason === 'extinction' ? `extinct@${extinctStep}` : 'time_limit';
      console.log(`[PROGRESS] ${elapsed}s model=${tag} run=${ep + 1}/${episodes} done=${reason}`);

      const runDir = path.join(modelDir, 'runs', `run_${ep}`);
      writeJSON(path.join(runDir, 'episode_summary.json'), out.episodeSummary);
      writeCSV(path.join(runDir, 'metrics.csv'), out.timeSeries);

      const naturalPrey = binByStep(out.timeSeries, 100, r => (r.birthsPrey - r.deathsPrey));
      const naturalPred = binByStep(out.timeSeries, 100, r => (r.birthsPred - r.deathsPred));
      writeCSV(path.join(runDir, 'natural_growth_prey.csv'), naturalPrey.map(r => ({ step: r.step, net_growth: r.value })));
      writeCSV(path.join(runDir, 'natural_growth_pred.csv'), naturalPred.map(r => ({ step: r.step, net_growth: r.value })));

      for (const row of naturalPrey) naturalGrowthPreyAll.push({ run: ep, step: row.step, net_growth: row.value });
      for (const row of naturalPred) naturalGrowthPredAll.push({ run: ep, step: row.step, net_growth: row.value });

      const nndPreyBins = binAvg(out.timeSeries, 100, r => r.avgNNDPrey);
      const nndPredBins = binAvg(out.timeSeries, 100, r => r.avgNNDPred);
      writeCSV(path.join(runDir, 'avg_nnd_prey.csv'), nndPreyBins.map(r => ({ step: r.step, avg_nnd: r.value })));
      writeCSV(path.join(runDir, 'avg_nnd_pred.csv'), nndPredBins.map(r => ({ step: r.step, avg_nnd: r.value })));
      for (const row of nndPreyBins) nndAll.push({ run: ep, species: 'prey', step: row.step, avg_nnd: row.value });
      for (const row of nndPredBins) nndAll.push({ run: ep, species: 'predator', step: row.step, avg_nnd: row.value });

      writeCSV(
        path.join(runDir, 'progress.csv'),
        out.timeSeries.map(r => ({ step: r.step, chase_progress_mean: r.chaseProgressMean, evasion_progress_mean: r.evasionProgressMean, forage_progress_mean: r.forageProgressMean }))
      );

      allSummaries.push({ run: ep, ...out.episodeSummary });
    }

    const extinctRuns = allSummaries.filter(s => s.doneReason === 'extinction');
    const extinctionRate = extinctRuns.length / episodes;
    const avgExtinctStep = extinctRuns.length ? extinctRuns.reduce((a, b) => a + b.steps, 0) / extinctRuns.length : null;

    const avgLungeRatePred = allSummaries.reduce((a, b) => a + (b.lungeRatePredPerK || 0), 0) / episodes;
    const avgLungeRatePrey = allSummaries.reduce((a, b) => a + (b.lungeRatePreyPerK || 0), 0) / episodes;
    const avgLungeTimePred = allSummaries.reduce((a, b) => a + (b.lungeAvgTimePred || 0), 0) / episodes;
    const avgLungeTimePrey = allSummaries.reduce((a, b) => a + (b.lungeAvgTimePrey || 0), 0) / episodes;

    const aggregate = {
      model: tag,
      episodes,
      extinctionRate,
      avgExtinctionStep: avgExtinctStep,
      avgLungeRatePredPerK: avgLungeRatePred,
      avgLungeRatePreyPerK: avgLungeRatePrey,
      avgLungeTimePred: avgLungeTimePred,
      avgLungeTimePrey: avgLungeTimePrey,
    };

    writeJSON(path.join(modelDir, 'aggregate_summary.json'), aggregate);
    writeCSV(path.join(modelDir, 'natural_growth_prey_all.csv'), naturalGrowthPreyAll);
    writeCSV(path.join(modelDir, 'natural_growth_pred_all.csv'), naturalGrowthPredAll);
    writeCSV(path.join(modelDir, 'avg_nnd_all.csv'), nndAll);
    writeCSV(path.join(modelDir, 'episode_summaries.csv'), allSummaries);
  }
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
