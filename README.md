# RoadGuard AI — Agentic Road Safety Intelligence

**RoadGuard AI** is a local-first, Apple Silicon–accelerated road and traffic safety intelligence prototype that analyzes surveillance footage, detects and tracks vehicles, flags potential road safety events using deterministic computer vision rules, and generates structured incident reports via a local quantized Small Language Model (SLM).

> **Applied AI Prototype Notice:** All traffic intelligence rules operate on uncalibrated image-plane coordinates. Flagged events represent *potential* incidents pending human operator verification — RoadGuard AI does **not** estimate physical vehicle speeds, assert legal traffic violations, or make autonomous enforcement decisions.

---

## 1. Problem Statement

Municipal traffic operators and fleet safety teams face massive volumes of CCTV footage where manual monitoring is error-prone and expensive. Pure black-box LLM approaches hallucinate observations when fed raw frames, while raw object detectors produce noisy frame-level boxes without operational context.

**RoadGuard AI** combines:
1. **Deterministic Computer Vision** (YOLO11n + ByteTrack + geometric rules) for verifiable, reproducible evidence.
2. **A Grounded Local SLM Agent** (Qwen2.5-3B-Instruct 4-bit via Apple MLX + LangGraph) to synthesize structured operator reports strictly from CV evidence.
3. **Human-in-the-Loop Governance** enforcing `requires_human_review: true` across every incident report.

---

## 2. Architecture

```mermaid
flowchart LR
    A["Traffic Video Upload<br/>(MP4 / AVI / MOV)"] --> B["OpenCV Ingestion<br/>& Validation"]
    B --> C["YOLO11n Detection<br/>(MPS GPU)"]
    C --> D["ByteTrack Tracking<br/>(Unique Vehicle IDs)"]
    D --> E["Deterministic Rules Engine<br/>(Zone / Stationary / Wrong-Way)"]
    E --> F["LangGraph Investigation Agent<br/>(Evidence Check + Baseline Severity)"]
    F --> G["Local MLX SLM<br/>(Qwen2.5-3B-Instruct 4-bit)"]
    G --> H["Pydantic Validation<br/>& Safe Fallback"]
    H --> I["SQLite Store<br/>& Evidence Frames"]
    I --> J["Streamlit Operations Dashboard<br/>& Plotly Analytics"]
```

---

## 3. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Computer Vision** | Ultralytics YOLO11n, OpenCV, ByteTrack, PyTorch (`mps`) |
| **Traffic Intelligence** | Deterministic polygon, displacement, and trajectory-angle rules |
| **Local SLM & Fine-Tuning** | Apple MLX, MLX-LM, `mlx-community/Qwen2.5-3B-Instruct-4bit`, LoRA |
| **Agentic Workflow** | LangGraph (`StateGraph`), LangChain Core, Pydantic v2 |
| **Storage** | SQLite (`roadguard.db`), local filesystem (`uploads/`, `outputs/`, `adapters/`) |
| **Dashboard** | Streamlit (dark operational UI), Plotly |

Designed and verified on **MacBook Pro M4 Pro (24 GB unified memory, macOS ARM64)** with zero paid external APIs and zero cloud dependencies.

---

## 4. Computer Vision Pipeline (`detector.py`)

- Validates uploaded `.mp4`, `.avi`, and `.mov` files and extracts FPS, resolution, frame count, and duration.
- Filters COCO vehicle classes:
  - `2`: `car`
  - `3`: `motorcycle`
  - `5`: `bus`
  - `7`: `truck`
- Uses **ByteTrack** (`persist=True`) to assign persistent tracking IDs and avoid double-counting unique vehicles.
- Computes unique vehicle counts (majority-vote class per track ID), class distribution, total detections, and confidence statistics (`mean`, `min`, `max`, `median`, `std`).
- Streams frames incrementally (never loads the whole video into memory) and guarantees `cap.release()` and `writer.release()`.
- Outputs an annotated MP4 (preferring `avc1`/H.264 for browser playback, falling back to `mp4v`) and extracts JPEG evidence snapshots for incidents.

---

## 5. Traffic Intelligence Engine (`traffic_rules.py`)

Three deterministic MVP event rules evaluate tracked vehicle trajectories:

1. **Restricted-zone entry (`restricted_zone_entry`)** — checks vehicle center coordinates against a configurable normalized polygon using `cv2.pointPolygonTest`.
2. **Stationary vehicle (`stationary_vehicle`)** — detects tracks whose maximum image-plane displacement stays below a pixel threshold for at least a minimum duration.
3. **Wrong-way movement (`wrong_way_movement`)** — compares net trajectory heading against a configured expected road direction once enough observations exist.

Each event produces a Pydantic-validated `TrafficEvent` with `event_id`, `camera_id`, `event_type`, `vehicle_id`, `vehicle_type`, `timestamp`, `duration`, `confidence`, `evidence`, `frame_refs`, `source_video`, and `severity_candidate`.

---

## 6. SLM Architecture & Agent Workflow (`slm.py`, `agent.py`)

The LangGraph `IncidentInvestigatorAgent` executes four lightweight nodes:
1. `assess_evidence` — checks confidence and supporting frame count.
2. `baseline_severity` — computes a deterministic baseline severity anchor.
3. `slm_analyze` — invokes local `Qwen2.5-3B-Instruct-4bit` via `mlx-lm` (loading a trained LoRA adapter from `adapters/qwen25-3b-roadguard-lora` if present), otherwise falls back gracefully to a grounded deterministic report.
4. `finalize` — validates output with Pydantic, preserves original CV evidence verbatim, and enforces `requires_human_review = True`.

### Example Incident Output

```json
{
  "incident_type": "restricted_zone_entry",
  "severity": "HIGH",
  "incident_summary": "A potential restricted-zone entry was detected for truck (track #42) over 5.2s (mean confidence 0.87).",
  "evidence": [
    "Vehicle tracking ID 42 (truck) entered the configured restricted-zone polygon.",
    "Observed inside the zone across 52 frames (frames 110–162).",
    "Estimated dwell time inside zone: 5.20s (mean detector confidence 0.87).",
    "Note: Uncalibrated CCTV zone check — operator confirmation required."
  ],
  "recommended_action": "Request human operator verification of the restricted-zone clip before taking action.",
  "requires_human_review": true
}
```

---

## 7. Local SLM Fine-Tuning (`training/`)

Fine-tuning is strictly **opt-in via explicit CLI commands** and is never launched automatically when starting the dashboard.

```bash
# 1. Generate disjoint SYNTHETIC train/valid/test JSONL splits
.venv/bin/python training/build_dataset.py

# 2. Preview the MLX-LM LoRA command (dry run)
.venv/bin/python training/train.py --dry-run

# 3. Run local LoRA fine-tuning (downloads Qwen2.5-3B-Instruct-4bit once)
.venv/bin/python training/train.py --config training/config.yaml

# 4. Evaluate base vs adapted model on held-out synthetic data/test.jsonl
.venv/bin/python training/evaluate.py --max-samples 10
```

Conservative defaults in `training/config.yaml` (tuned for 24 GB unified memory):
- Batch size: `1`
- Sequence length: `512`
- LoRA layers: `8`
- Iterations: `20`
- Learning rate: `1e-5`

> **Important:** The included generated dataset is **synthetic** (`SYNTHETIC DATA`) and includes negative/insufficient-evidence scenarios. It is intended only to validate the training pipeline and JSON schema compliance — it does not demonstrate real-world traffic safety accuracy.

---

## 8. Installation & Usage

```bash
# Create Python 3.12 virtual environment and install dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Launch the Streamlit dashboard
.venv/bin/streamlit run app.py
```

### Demo Workflow
1. Open the dashboard URL printed by Streamlit (typically `http://localhost:8501`).
2. Upload a short traffic video (`.mp4`, `.avi`, or `.mov`) — 5 to 20 seconds at 720p/1080p processes quickly on Apple Silicon MPS.
3. Configure the restricted-zone polygon preset, stationary threshold, expected direction, and optional **Use Local MLX Qwen2.5-3B-Instruct** toggle in the sidebar.
4. Click **Run Detection & Safety Analysis**.
5. Inspect the annotated playback video, incident feed, extracted evidence snapshot, AI summary, and Plotly analytics.

---

## 9. Running Tests

```bash
.venv/bin/python -m pytest -v
```

Tests cover:
- Video validation & metadata extraction
- Vehicle class mapping (COCO 2, 3, 5, 7)
- Unique tracking ID counting & confidence statistics
- Point-in-polygon & angular heading helpers
- Restricted-zone, stationary-vehicle, and wrong-way rules
- SLM JSON extraction, malformed-output fallback, and human-review invariants
- LangGraph investigation agent + SQLite round-trip persistence

---

## 10. Known Limitations

- **Uncalibrated Camera Geometry:** Pixel thresholds and polygon zones are camera-specific; perspective distortion affects directional estimates.
- **No Speed Estimation:** Physical speed (km/h or mph) is intentionally omitted without homography calibration.
- **No Real-World Benchmark Claimed:** This repository provides an end-to-end engineering prototype, not a validated traffic enforcement model.
- **Synthetic Fine-Tuning Data:** `data/*.jsonl` contains synthetic instruction examples only.
- **Local SLM First-Run Download:** Enabling Qwen2.5-3B-Instruct-4bit downloads ~1.8 GB from Hugging Face once; the deterministic fallback guarantees the app works immediately offline.

---

## 11. Future Improvements

- Interactive canvas polygon drawing and lane-direction arrows directly on the uploaded frame.
- Camera homography calibration tool for metric zone distances and reliable trajectories.
- Multi-camera ingestion queue with FastAPI worker service and WebSocket live updates.
- Real annotated traffic incident dataset curation for rigorous precision/recall and SLM faithfulness evaluation.
- Near-miss / Time-to-Collision (TTC) estimation once camera calibration is available.
