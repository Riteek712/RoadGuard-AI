"""Generate and validate synthetic chat-format JSONL datasets for RoadGuard AI SLM LoRA training.

IMPORTANT: All generated examples are SYNTHETIC and labeled as such.
They validate the fine-tuning pipeline and JSON formatting behavior — they do NOT
demonstrate real-world traffic safety performance.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slm import SYSTEM_PROMPT  # noqa: E402

DATA_DIR = ROOT / "data"


def _make_example(
    event_type: str,
    vehicle_type: str,
    vehicle_id: int,
    duration: float,
    confidence: float,
    severity: str,
    summary: str,
    evidence: List[str],
    action: str,
    camera_id: str = "CAM-01",
    synthetic_tag: bool = True,
) -> Dict:
    event_payload = {
        "event_id": f"SYN-{vehicle_id:04d}",
        "camera_id": camera_id,
        "event_type": event_type,
        "vehicle_id": vehicle_id,
        "vehicle_type": vehicle_type,
        "timestamp": round(random.uniform(1.0, 120.0), 2),
        "duration": duration,
        "confidence": confidence,
        "evidence": evidence,
        "frame_refs": [12, 36, 60],
        "source_video": "synthetic_benchmark.mp4",
        "severity_candidate": severity,
        "uncertain": True,
        "synthetic_data": synthetic_tag,
    }
    assistant_payload = {
        "incident_type": event_type,
        "severity": severity,
        "incident_summary": summary,
        "evidence": evidence,
        "recommended_action": action,
        "requires_human_review": True,
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Analyze the following structured traffic safety event from an uncalibrated CCTV camera "
                    "and return only the JSON incident report:\n"
                    f"{json.dumps(event_payload, indent=2)}"
                ),
            },
            {"role": "assistant", "content": json.dumps(assistant_payload)},
        ],
        "meta": {"synthetic": True, "event_type": event_type, "severity": severity},
    }


def build_synthetic_examples(seed: int = 42) -> List[Dict]:
    random.seed(seed)
    examples: List[Dict] = []

    templates = [
        # Restricted zone entries
        ("restricted_zone_entry", "truck", 5.2, 0.87, "HIGH",
         "A truck entered a configured restricted road zone for 5.2s based on uncalibrated tracking.",
         ["Vehicle tracking ID {id} (truck) entered the configured polygon.", "Observed inside the zone across multiple frames for 5.2s."],
         "Request human operator verification of the restricted-zone clip."),
        ("restricted_zone_entry", "bus", 3.4, 0.81, "HIGH",
         "A bus potentially entered a configured restricted zone for 3.4s.",
         ["Vehicle tracking ID {id} (bus) crossed into the configured polygon.", "Mean detector confidence was 0.81 across multiple frames."],
         "Have an operator inspect the video clip to confirm zone boundaries and vehicle intent."),
        ("restricted_zone_entry", "car", 1.8, 0.74, "HIGH",
         "A car briefly entered a configured restricted zone polygon for 1.8s.",
         ["Vehicle tracking ID {id} (car) center coordinates entered the polygon.", "Uncalibrated perspective; operator confirmation required."],
         "Request human operator verification before logging an incident."),
        ("restricted_zone_entry", "motorcycle", 0.9, 0.38, "MEDIUM",
         "A low-confidence potential restricted-zone entry by a motorcycle was flagged; evidence is insufficient for a definitive claim.",
         ["Vehicle tracking ID {id} (motorcycle) briefly overlapped the polygon.", "Low mean confidence (0.38); evidence may be insufficient."],
         "Queue for human operator review and avoid automated escalation."),
        # Stationary vehicles
        ("stationary_vehicle", "car", 9.5, 0.91, "HIGH",
         "A car remained nearly stationary for 9.5s in the camera view; this could indicate a stopped hazard or normal congestion.",
         ["Vehicle tracking ID {id} (car) moved less than 12 px over 9.5s.", "Camera is uncalibrated; congestion cannot be ruled out."],
         "Have an operator inspect the live feed to distinguish a stopped vehicle from traffic queuing."),
        ("stationary_vehicle", "truck", 6.2, 0.85, "HIGH",
         "A heavy truck appeared stationary for 6.2s inside the monitored scene.",
         ["Vehicle tracking ID {id} (truck) remained within 10 px displacement for 6.2s.", "Requires human confirmation of roadway context."],
         "Prioritize operator review to verify whether the truck is obstructing a lane."),
        ("stationary_vehicle", "bus", 4.0, 0.79, "HIGH",
         "A bus remained stationary for 4.0s; this may represent a scheduled stop or obstruction.",
         ["Vehicle tracking ID {id} (bus) displacement remained below threshold for 4.0s.", "Insufficient scene context to distinguish a bus stop from a hazard."],
         "Request human operator verification against nearby stop signage."),
        ("stationary_vehicle", "car", 3.2, 0.41, "MEDIUM",
         "A potential stationary car was flagged for 3.2s with modest detection confidence; evidence is limited.",
         ["Vehicle tracking ID {id} (car) stayed below pixel threshold for 3.2s.", "Confidence (0.41) is borderline; verify visually."],
         "Request human operator verification before taking any action."),
        # Wrong-way movement
        ("wrong_way_movement", "truck", 3.8, 0.88, "CRITICAL",
         "Potential wrong-way movement was detected for a truck moving opposite the configured road direction.",
         ["Vehicle tracking ID {id} (truck) heading deviated >150 deg from configured direction.", "Uncalibrated image-plane trajectory; requires immediate verification."],
         "Trigger immediate human operator review of the camera feed to confirm travel direction."),
        ("wrong_way_movement", "car", 2.4, 0.82, "CRITICAL",
         "A car exhibited a trajectory strongly opposed to the configured expected lane direction.",
         ["Vehicle tracking ID {id} (car) traveled approximately opposite the configured heading.", "Perspective distortion may affect angle estimates."],
         "Prioritize human operator verification before dispatching any alert."),
        ("wrong_way_movement", "motorcycle", 1.2, 0.44, "HIGH",
         "A low-confidence potential wrong-way trajectory was flagged for a motorcycle; evidence may be insufficient.",
         ["Vehicle tracking ID {id} (motorcycle) deviated from expected heading over 1.2s.", "Low detector confidence (0.44); track could be noisy."],
         "Request human operator review of the clip before confirming."),
        # Negative / insufficient evidence scenarios
        ("restricted_zone_entry", "car", 0.5, 0.31, "MEDIUM",
         "Insufficient evidence to confirm a restricted-zone entry; detection confidence was very low and observation was brief.",
         ["Vehicle tracking ID {id} (car) appeared near zone edge for 0.5s.", "Mean confidence 0.31 is below reliable confirmation threshold."],
         "Log as uncertain and request human operator review only if repeated."),
    ]

    vid = 100
    for _repeat in range(5):
        for etype, vtype, dur, conf, sev, summary, ev_templates, action in templates:
            vid += 1
            jitter_dur = round(max(0.4, dur + random.uniform(-0.3, 0.5)), 2)
            jitter_conf = round(min(0.98, max(0.25, conf + random.uniform(-0.04, 0.04))), 2)
            ev = [t.format(id=vid) for t in ev_templates]
            examples.append(
                _make_example(
                    event_type=etype,
                    vehicle_type=vtype,
                    vehicle_id=vid,
                    duration=jitter_dur,
                    confidence=jitter_conf,
                    severity=sev,
                    summary=summary,
                    evidence=ev,
                    action=action,
                )
            )
    random.shuffle(examples)
    return examples


def validate_jsonl_record(record: Dict) -> None:
    msgs = record.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 3:
        raise ValueError("Each JSONL record must contain exactly 3 chat messages (system, user, assistant).")
    assistant_text = msgs[2]["content"]
    parsed = json.loads(assistant_text)
    for key in ("incident_type", "severity", "incident_summary", "evidence", "recommended_action", "requires_human_review"):
        if key not in parsed:
            raise ValueError(f"Assistant JSON missing required key '{key}'")
    if parsed["requires_human_review"] is not True:
        raise ValueError("Assistant JSON must set requires_human_review to true.")


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            validate_jsonl_record(row)
            f.write(json.dumps(row) + "\n")


def main() -> None:
    examples = build_synthetic_examples(seed=42)
    n = len(examples)
    n_train = int(n * 0.70)
    n_valid = int(n * 0.15)

    train_rows = examples[:n_train]
    valid_rows = examples[n_train : n_train + n_valid]
    test_rows = examples[n_train + n_valid :]

    write_jsonl(DATA_DIR / "train.jsonl", train_rows)
    write_jsonl(DATA_DIR / "valid.jsonl", valid_rows)
    write_jsonl(DATA_DIR / "test.jsonl", test_rows)

    print(
        f"Generated SYNTHETIC dataset splits in {DATA_DIR}: "
        f"train={len(train_rows)}, valid={len(valid_rows)}, test={len(test_rows)} (disjoint splits)."
    )
    print("NOTE: Synthetic data is for pipeline validation only, not real-world performance claims.")


if __name__ == "__main__":
    main()
