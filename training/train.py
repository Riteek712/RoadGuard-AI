"""Explicit local LoRA fine-tuning runner for Qwen2.5-3B-Instruct using Apple MLX-LM.

Run manually:
    python training/train.py --config training/config.yaml
Never auto-launched from app.py.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local MLX-LM LoRA fine-tuning for RoadGuard AI.")
    parser.add_argument("--config", type=Path, default=ROOT / "training" / "config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Print the mlx_lm command without executing.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = ROOT / cfg["data_dir"]
    adapter_path = ROOT / cfg["adapter_path"]
    adapter_path.mkdir(parents=True, exist_ok=True)

    for split in ("train.jsonl", "valid.jsonl"):
        if not (data_dir / split).exists():
            raise FileNotFoundError(
                f"Missing {data_dir / split}. Run `python training/build_dataset.py` first."
            )

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--model",
        str(cfg["model"]),
        "--train",
        "--data",
        str(data_dir),
        "--adapter-path",
        str(adapter_path),
        "--batch-size",
        str(cfg["batch_size"]),
        "--max-seq-length",
        str(cfg["max_seq_length"]),
        "--num-layers",
        str(cfg["num_layers"]),
        "--iters",
        str(cfg["iters"]),
        "--learning-rate",
        str(cfg["learning_rate"]),
        "--steps-per-report",
        str(cfg.get("steps_per_report", 5)),
        "--steps-per-eval",
        str(cfg.get("steps_per_eval", 10)),
        "--save-every",
        str(cfg.get("save_every", 10)),
        "--seed",
        str(cfg.get("seed", 42)),
    ]

    meta_out = adapter_path / "run_config.json"
    meta_out.write_text(json.dumps({"config": cfg, "command": cmd}, indent=2), encoding="utf-8")

    print("MLX-LM LoRA command:")
    print(" ".join(cmd))
    if args.dry_run:
        return

    subprocess.run(cmd, check=True)
    print(f"Saved LoRA adapter weights to {adapter_path}")


if __name__ == "__main__":
    main()
