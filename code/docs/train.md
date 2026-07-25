# MAPPO Training System User Guide

This script supports parallel training of multi-agent PPO (MAPPO), integrating checkpoint resume, automatic state recovery, real-time duration statistics, and TensorBoard monitoring.

---

## 1. Environment Setup

Make sure you have activated the Conda environment with PyTorch, TensorBoard, Matplotlib, and required dependencies:

```bash
conda activate ML
````

---

## 2. Running Instructions

### A. Start a New Training Run

To start a completely new training task from random initialization:

```bash
export PYTHONPATH=$PYTHONPATH:.
python py_training/training/train.py
```

### B. Automatic Checkpoint Resume (Recommended)

If training was interrupted (power outage, manual stop, or crash), you can automatically resume from the latest checkpoint:

```bash
export PYTHONPATH=$PYTHONPATH:.
python py_training/training/train.py --auto_resume
```

### C. Resume from a Specific Checkpoint

To resume from a specific historical checkpoint (e.g., step 14,400,000):

```bash
export PYTHONPATH=$PYTHONPATH:.
python py_training/training/train.py \
--resume py_training/training/checkpoints/checkpoint_step_14400000.pt
```

---

## 3. Core Features

* **Parameter Control:** All hyperparameters (e.g., `total_steps`, `num_envs`, `batch_size`) are configured in `trainConfig.json`.
* **State Recovery Includes:**

  * Neural network weights (Actor & Critic)
  * Adam optimizer state (momentum)
  * Cosine annealing learning rate progress (LR Scheduler)
  * Random seeds (PyTorch, NumPy, Python) to ensure reproducibility
* **Real-Time Monitoring:**

  * The console outputs every 10 cycles: `Steps`, `Time` (elapsed), `Avg Reward`
  * Use TensorBoard for detailed visualization:

```bash
tensorboard --logdir="py_training/training/logs"
```

---

## 4. Output Files

During training, generated files are stored in the following directories:

1. **Checkpoints:** `py_training/training/checkpoints/`

   * Filename format: `checkpoint_step_XXXX.pt`
   * The system automatically keeps the 10 most recent versions and generates `.bak` backups.

2. **Visualization Logs:** `py_training/training/logs/`

   * Can be directly opened with TensorBoard.

3. **Statistics Reports:** `py_training/training/statistics/`

   * `train_stats_*.jsonl`: Contains detailed raw data for each step
   * `summary_*.md`: Auto-generated summary after training, including total duration, throughput (steps/s), and mean values of key metrics
