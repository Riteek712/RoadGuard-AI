"""Evaluate base Qwen2.5-3B-Instruct vs LoRA-adapted model on held-out synthetic test.jsonl.

Reports JSON validity rate, required-field completeness, severity agreement,
and human-review compliance. Clearly labeled as synthetic evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm import extract_json_object  # noqa: E402


def load_jsonl(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_model(model_id: str, test_rows: List[Dict], adapter_path: Path | None = None, max_samples: int = 10) -> Dict:
    from mlx_lm import generate, load

    if adapter_path and (adapter_path / "adapters.safetensors").exists():
        model, tokenizer = load(model_id, adapter_path=str(adapter_path))
        label = f"{model_id} + adapter ({adapter_path.name})"
    else:
        model, tokenizer = load(model_id)
        label = f"{model_id} (base)"

    subset = test_rows[:max_samples]
    valid_json = 0
    schema_ok = 0
    severity_match = 0
    review_true = 0
    required_keys = {"incident_type", "severity", "incident_summary", "evidence", "recommended_action", "requires_human_review"}

    for row in subset:
        msgs = row["messages"]
        expected = json.loads(msgs[2]["content"])
        prompt = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
        out = generate(model, tokenizer, prompt=prompt, max_tokens=280, verbose=False)
        parsed = extract_json_object(out)
        if parsed is not None:
            valid_json += 1
            if required_keys.issubset(parsed.keys()):
                schema_ok += 1
            if str(parsed.get("severity", "")).upper() == str(expected.get("severity", "")).upper():
                severity_match += 1
            if parsed.get("requires_human_review") is True:
                review_true += 1

    n = max(1, len(subset))
    return {
        "model": label,
        "samples": len(subset),
        "synthetic_dataset": True,
        "json_validity_rate": round(valid_json / n, 3),
        "schema_completeness_rate": round(schema_ok / n, 3),
        "severity_agreement_rate": round(severity_match / n, 3),
        "human_review_compliance_rate": round(review_true / n, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs LoRA-adapted MLX SLM on data/test.jsonl.")
    parser.add_argument("--model", default="mlx-community/Qwen2.5-3B-Instruct-4bit")
    parser.add_argument("--adapter-path", type=Path, default=ROOT / "adapters" / "qwen25-3b-roadguard-lora")
    parser.add_argument("--test-file", type=Path, default=ROOT / "data" / "test.jsonl")
    parser.add_argument("--max-samples", type=int, default=10)
    args = parser.parse_args()

    test_rows = load_jsonl(args.test_file)
    results = {
        "note": "SYNTHETIC test split evaluation — validates structured output compliance, not real-world road accuracy.",
        "base": evaluate_model(args.model, test_rows, adapter_path=None, max_samples=args.max_samples),
    }
    if (args.adapter_path / "adapters.safetensors").exists():
        results["adapted"] = evaluate_model(args.model, test_rows, adapter_path=args.adapter_path, max_samples=args.max_samples)

    out_path = ROOT / "outputs" / "slm_eval_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
