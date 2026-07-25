import os
import json
import torch

CHECKPOINT_DIR = "/Users/hankchen/Desktop/code/final evaluation/data/checkpoints"
OUT_DIR = "/Users/hankchen/Desktop/code/js/weights/all weights"

STEPS = [4_000_000, 8_000_000, 12_000_000, 16_000_000, 20_000_000, 24_000_000]


def export_checkpoint(step):
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"checkpoint_step_{step}.pt")
    if not os.path.exists(ckpt_path):
        print(f"[SKIP] missing: {ckpt_path}")
        return

    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if 'models_state' not in checkpoint:
        print(f"[SKIP] unsupported checkpoint format: {ckpt_path}")
        return

    for species in ('predator', 'prey'):
        state = checkpoint['models_state'].get(species)
        if not state or 'actor_state_dict' not in state:
            print(f"[SKIP] missing actor_state_dict for {species} in {ckpt_path}")
            continue
        weights = {}
        for key, value in state['actor_state_dict'].items():
            weights[key] = value.float().numpy().tolist()

        metadata = {
            "version": "1.1",
            "actor_type": species,
            "source": os.path.basename(ckpt_path),
            "timestamp": os.path.getmtime(ckpt_path),
            "layers": list(weights.keys())
        }

        final_data = {
            "metadata": metadata,
            "weights": weights
        }

        os.makedirs(OUT_DIR, exist_ok=True)
        tag = f"{step // 1_000_000}M"
        out_path = os.path.join(OUT_DIR, f"{species}_{tag}.json")
        with open(out_path, 'w') as f:
            json.dump(final_data, f)
        print(f"[OK] {species} {tag} -> {out_path}")


def main():
    for step in STEPS:
        export_checkpoint(step)


if __name__ == "__main__":
    main()
