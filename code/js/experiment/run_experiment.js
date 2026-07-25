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

async function main() {
  const args = parseArgs(process.argv);
  const configPath = args.config || '/Users/hankchen/Desktop/code/config/trainConfig.json';
  const constantsPath = args.constants || '/Users/hankchen/Desktop/code/js/constants.js';
  const weightsPredPath = args.weightsPred;
  const weightsPreyPath = args.weightsPrey;
  const episodes = parseInt(args.episodes || '1', 10);
  const maxSteps = parseInt(args.maxSteps || '1000', 10);
  const seed = args.seed ? parseInt(args.seed, 10) : undefined;
  const outDir = args.out || '/Users/hankchen/Desktop/code/js/experiment/output';

  const sim = await createSimulator({ configPath, constantsPath, weightsPredPath, weightsPreyPath, seed });

  const { summaries, outputs } = sim.runMany({ episodes, maxSteps, seeds: null });

  for (let i = 0; i < outputs.length; i++) {
    const epDir = path.join(outDir, `episode_${i}`);
    writeJSON(path.join(epDir, 'summary.json'), outputs[i].episodeSummary);
    writeJSON(path.join(epDir, 'timeseries.json'), outputs[i].timeSeries);
    writeCSV(path.join(epDir, 'timeseries.csv'), outputs[i].timeSeries);
  }

  writeJSON(path.join(outDir, 'aggregated_summary.json'), summaries);
  console.log(`[RUN] episodes=${episodes} out=${outDir}`);
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
