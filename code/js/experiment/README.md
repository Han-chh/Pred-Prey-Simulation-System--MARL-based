# Headless MARL Simulator (Node.js)

## Overview
Headless simulator that reuses the existing JS demo world dynamics (no DOM/canvas). It loads Torch-exported JSON weights via the existing inference engine and runs deterministic episodes for experiments.

## Run
```bash
node /Users/hankchen/Desktop/code/js/experiment/run_experiment.js \
  --config /Users/hankchen/Desktop/code/config/trainConfig.json \
  --constants /Users/hankchen/Desktop/code/js/constants.js \
  --weightsPred /Users/hankchen/Desktop/code/js/weights/all\ weights/predator_4M.json \
  --weightsPrey /Users/hankchen/Desktop/code/js/weights/all\ weights/prey_4M.json \
  --episodes 1 \
  --maxSteps 1000 \
  --seed 42 \
  --out /Users/hankchen/Desktop/code/js/experiment/output
```

Outputs:
- `episode_<i>/timeseries.json`
- `episode_<i>/timeseries.csv`
- `episode_<i>/summary.json`
- `aggregated_summary.json`

## Consistency Test
```bash
node /Users/hankchen/Desktop/code/js/experiment/tests/consistency.test.js
```

This test runs one update step on two worlds initialized with the same seed and asserts state equality within tolerance.
