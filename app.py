"""RoadGuard AI — Agentic Road Safety Intelligence Dashboard (Streamlit MVP)."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

from agent import IncidentInvestigatorAgent
from config import (
    ALLOWED_VIDEO_EXTENSIONS,
    DEFAULT_CAMERA_ID,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_EXPECTED_DIRECTION_DEG,
    DEFAULT_RESTRICTED_ZONE_NORM,
    DEFAULT_STATIONARY_MIN_DURATION_SEC,
    DEFAULT_STATIONARY_MOVE_THRESHOLD_PX,
    DEFAULT_WRONG_WAY_ANGLE_THRESHOLD_DEG,
    FRAMES_DIR,
    OUTPUTS_DIR,
    SLM_MODEL_ID,
    UPLOADS_DIR,
)
from database import RoadGuardDB
from detector import (
    VehicleDetectorTracker,
    extract_video_metadata,
    get_preferred_device,
    save_evidence_frame,
)
from slm import LocalSLMClient
from traffic_rules import RuleConfig, TrafficIntelligenceEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

st.set_page_config(
    page_title="RoadGuard AI — Road Safety Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark operational enterprise CSS
st.markdown(
    """
    <style>
        :root {
            --bg-main: #0b0f17;
            --bg-card: #121826;
            --bg-card-hover: #171f31;
            --border-subtle: #232d42;
            --accent-cyan: #38bdf8;
            --accent-amber: #f59e0b;
            --accent-red: #ef4444;
            --accent-green: #22c55e;
            --text-primary: #e5ecf6;
            --text-muted: #8b9bb4;
        }
        .stApp {
            background-color: var(--bg-main);
            color: var(--text-primary);
        }
        section[data-testid="stSidebar"] {
            background-color: #0e1420;
            border-right: 1px solid var(--border-subtle);
        }
        .rg-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.9rem 1.25rem;
            background: linear-gradient(90deg, #11192a 0%, #0d1320 100%);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            margin-bottom: 1.1rem;
        }
        .rg-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #f1f5f9;
            margin: 0;
        }
        .rg-subtitle {
            font-size: 0.85rem;
            color: var(--text-muted);
            margin-top: 0.15rem;
        }
        .rg-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            background-color: rgba(34, 197, 94, 0.12);
            border: 1px solid rgba(34, 197, 94, 0.35);
            color: #86efac;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .rg-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #22c55e;
        }
        .metric-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .metric-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-muted);
            margin-bottom: 0.3rem;
        }
        .metric-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.1;
        }
        .metric-sub {
            font-size: 0.72rem;
            color: #64748b;
            margin-top: 0.25rem;
        }
        .incident-card {
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-left: 3px solid var(--accent-cyan);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.55rem;
        }
        .incident-card.CRITICAL, .incident-card.HIGH {
            border-left-color: var(--accent-red);
        }
        .incident-card.MEDIUM {
            border-left-color: var(--accent-amber);
        }
        .incident-card.LOW {
            border-left-color: var(--accent-green);
        }
        .sev-badge {
            display: inline-block;
            padding: 0.14rem 0.5rem;
            border-radius: 4px;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.05em;
        }
        .sev-CRITICAL { background: rgba(239, 68, 68, 0.25); color: #fca5a5; border: 1px solid rgba(239,68,68,0.5); }
        .sev-HIGH { background: rgba(249, 115, 22, 0.22); color: #fdba74; border: 1px solid rgba(249,115,22,0.45); }
        .sev-MEDIUM { background: rgba(245, 158, 11, 0.2); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
        .sev-LOW { background: rgba(34, 197, 94, 0.18); color: #86efac; border: 1px solid rgba(34,197,94,0.35); }
        .panel-box {
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-top: 0.6rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

ZONE_PRESETS: Dict[str, List[Tuple[float, float]]] = {
    "Left Shoulder (Default)": list(DEFAULT_RESTRICTED_ZONE_NORM),
    "Center Lane": [(0.32, 0.45), (0.68, 0.45), (0.74, 0.88), (0.26, 0.88)],
    "Right Shoulder": [(0.58, 0.50), (0.96, 0.50), (0.96, 0.92), (0.52, 0.92)],
    "Wide Intersection Box": [(0.18, 0.48), (0.82, 0.48), (0.86, 0.86), (0.14, 0.86)],
}

DIRECTION_PRESETS: Dict[str, float] = {
    "Left → Right (0°)": 0.0,
    "Top → Bottom (90°)": 90.0,
    "Right → Left (180°)": 180.0,
    "Bottom → Top (270°)": 270.0,
}


@st.cache_resource
def get_db() -> RoadGuardDB:
    return RoadGuardDB()


@st.cache_resource
def get_detector(conf_threshold: float) -> VehicleDetectorTracker:
    return VehicleDetectorTracker(conf_threshold=conf_threshold)


def _metric_card(label: str, value: str | int, sub: str = "", accent: str = "#f8fafc") -> str:
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{accent}">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f"</div>"
    )


def _render_header() -> None:
    device = get_preferred_device().upper()
    st.markdown(
        f"""
        <div class="rg-header">
            <div>
                <div class="rg-title">ROADGUARD AI</div>
                <div class="rg-subtitle">Agentic Road Safety Intelligence &bull; YOLO11n + ByteTrack + Local MLX SLM</div>
            </div>
            <div class="rg-status-pill">
                <span class="rg-dot"></span>
                Local AI inference &bull; Compute: {device}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> dict:
    with st.sidebar:
        st.markdown("### Pipeline Configuration")
        camera_id = st.text_input("Camera ID", value=DEFAULT_CAMERA_ID)
        conf_threshold = st.slider(
            "Detection Confidence Threshold",
            min_value=0.15,
            max_value=0.85,
            value=DEFAULT_CONF_THRESHOLD,
            step=0.05,
        )
        max_frames = st.number_input(
            "Max Frames to Process (0 = full video)",
            min_value=0,
            max_value=10000,
            value=0,
            step=30,
        )

        st.markdown("---")
        st.markdown("### Traffic Intelligence Rules")
        zone_choice = st.selectbox("Restricted Zone Polygon", list(ZONE_PRESETS.keys()))
        stationary_px = st.slider(
            "Stationary Movement Threshold (px)",
            min_value=4.0,
            max_value=40.0,
            value=DEFAULT_STATIONARY_MOVE_THRESHOLD_PX,
            step=2.0,
        )
        stationary_sec = st.slider(
            "Stationary Min Duration (s)",
            min_value=1.0,
            max_value=15.0,
            value=DEFAULT_STATIONARY_MIN_DURATION_SEC,
            step=0.5,
        )
        enable_wrong_way = st.checkbox("Enable Wrong-Way Rule", value=True)
        direction_choice = st.selectbox("Expected Traffic Direction", list(DIRECTION_PRESETS.keys()))
        wrong_way_angle = st.slider(
            "Wrong-Way Angle Threshold (°)",
            min_value=90.0,
            max_value=170.0,
            value=DEFAULT_WRONG_WAY_ANGLE_THRESHOLD_DEG,
            step=5.0,
        )

        st.markdown("---")
        st.markdown("### Local SLM Analyst")
        use_slm = st.checkbox(
            "Use Local MLX Qwen2.5-3B-Instruct",
            value=False,
            help=(
                "Loads the 4-bit quantized Qwen2.5-3B-Instruct model locally via Apple MLX "
                "(downloads ~1.8 GB on first run). When unchecked or unavailable, the deterministic "
                "grounded fallback report generator is used."
            ),
        )
        st.caption(f"Model: `{SLM_MODEL_ID}`")
        st.caption("Human-in-the-loop required for all incident actions.")

    return {
        "camera_id": camera_id.strip() or DEFAULT_CAMERA_ID,
        "conf_threshold": float(conf_threshold),
        "max_frames": int(max_frames) if int(max_frames) > 0 else None,
        "zone_norm": ZONE_PRESETS[zone_choice],
        "stationary_px": float(stationary_px),
        "stationary_sec": float(stationary_sec),
        "enable_wrong_way": bool(enable_wrong_way),
        "expected_direction_deg": DIRECTION_PRESETS[direction_choice],
        "wrong_way_angle": float(wrong_way_angle),
        "use_slm": bool(use_slm),
    }


def _process_uploaded_video(video_path: Path, display_name: str, cfg: dict, db: RoadGuardDB) -> str:
    video_id = f"VID-{uuid.uuid4().hex[:8].upper()}"
    annotated_path = OUTPUTS_DIR / f"{video_id}_annotated.mp4"

    progress_bar = st.progress(0.0, text="Initializing YOLO11n + ByteTrack pipeline...")

    def _on_progress(frac: float, done: int, total: int) -> None:
        progress_bar.progress(frac, text=f"Detecting & tracking vehicles: frame {done}/{total}")

    detector = get_detector(cfg["conf_threshold"])
    detector.conf_threshold = cfg["conf_threshold"]
    det_result = detector.process_video(
        video_path=video_path,
        output_video_path=annotated_path,
        restricted_zone_norm=cfg["zone_norm"],
        progress_callback=_on_progress,
        max_frames=cfg["max_frames"],
    )

    progress_bar.progress(0.92, text="Running deterministic traffic intelligence rules...")
    rule_cfg = RuleConfig(
        camera_id=cfg["camera_id"],
        restricted_zone_norm=cfg["zone_norm"],
        stationary_move_threshold_px=cfg["stationary_px"],
        stationary_min_duration_sec=cfg["stationary_sec"],
        expected_direction_deg=cfg["expected_direction_deg"],
        wrong_way_angle_threshold_deg=cfg["wrong_way_angle"],
    )
    engine = TrafficIntelligenceEngine(rule_cfg)
    events = engine.analyze_tracks(
        tracks=det_result.tracks,
        frame_width=det_result.metadata.width,
        frame_height=det_result.metadata.height,
        source_video=display_name,
        enable_wrong_way=cfg["enable_wrong_way"],
    )

    summary = {
        "unique_vehicles": det_result.unique_vehicles,
        "total_detections": det_result.total_detections,
        "vehicle_distribution": det_result.vehicle_distribution,
        "confidence_stats": det_result.confidence_stats,
    }
    db.save_video_result(
        video_id=video_id,
        filename=display_name,
        camera_id=cfg["camera_id"],
        source_path=str(video_path),
        annotated_path=str(annotated_path),
        metadata=det_result.metadata.model_dump(),
        summary=summary,
    )

    progress_bar.progress(0.96, text=f"Investigating {len(events)} potential incident(s)...")
    slm_client = LocalSLMClient(enabled=cfg["use_slm"])
    agent = IncidentInvestigatorAgent(slm_client=slm_client)

    for evt in events:
        evt_dict = evt.model_dump()
        frame_path = None
        if evt.frame_refs:
            out_frame = FRAMES_DIR / f"{evt.event_id}.jpg"
            frame_path = save_evidence_frame(
                video_path=annotated_path,
                frame_number=evt.frame_refs[0],
                output_path=out_frame,
                highlight_bbox=evt.evidence_bbox,
                label=f"{evt.event_type} | #{evt.vehicle_id}",
            )
        report, source = agent.investigate(evt_dict)
        db.save_incident(
            video_id=video_id,
            event=evt_dict,
            report=report.model_dump(),
            analysis_source=source,
            evidence_frame_path=frame_path,
        )

    progress_bar.progress(1.0, text="Processing complete.")
    return video_id


def _render_overview_metrics(db: RoadGuardDB) -> None:
    metrics = db.get_overview_metrics()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            _metric_card("Total Vehicles Detected", metrics["total_vehicles_detected"], "Unique tracked IDs"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _metric_card(
                "Active Incidents",
                metrics["active_incidents"],
                "Status: OPEN",
                accent="#fbbf24" if metrics["active_incidents"] > 0 else "#f8fafc",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _metric_card(
                "High-Severity Incidents",
                metrics["high_severity_incidents"],
                "HIGH + CRITICAL",
                accent="#f87171" if metrics["high_severity_incidents"] > 0 else "#f8fafc",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            _metric_card("Videos Processed", metrics["videos_processed"], "Stored in SQLite"),
            unsafe_allow_html=True,
        )


def _render_incident_detail(incident: dict, db: RoadGuardDB) -> None:
    st.markdown("#### Incident Detail & Investigation Report")
    report = incident.get("report", {})
    sev = incident.get("severity", "MEDIUM")
    st.markdown(
        f'<div class="panel-box">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">'
        f'<strong style="font-size:1rem;">{incident["event_id"]} &bull; {incident["event_type"].replace("_", " ").title()}</strong>'
        f'<span class="sev-badge sev-{sev}">{sev}</span>'
        f'</div>'
        f'<div style="color:#94a3b8;font-size:0.82rem;margin-bottom:0.65rem;">'
        f'Camera: <code>{incident["camera_id"]}</code> &bull; '
        f'Vehicle: <strong>{incident["vehicle_type"].upper()} #{incident["vehicle_id"]}</strong> &bull; '
        f'Timestamp: <strong>{incident["timestamp_sec"]:.2f}s</strong> &bull; '
        f'Duration: <strong>{incident["duration_sec"]:.2f}s</strong> &bull; '
        f'Mean Conf: <strong>{incident["confidence"]:.2f}</strong>'
        f'</div>'
        f'<p style="color:#e2e8f0;font-size:0.9rem;margin:0.4rem 0;"><strong>AI Summary:</strong> {report.get("incident_summary", "N/A")}</p>'
        f'<p style="color:#bae6fd;font-size:0.88rem;margin:0.4rem 0;"><strong>Recommended Action:</strong> {report.get("recommended_action", "Request human operator verification.")}</p>'
        f'<div style="color:#64748b;font-size:0.75rem;margin-top:0.45rem;">'
        f'Analysis Engine: <code>{incident.get("analysis_source", "deterministic_fallback")}</code> &bull; '
        f'Human Review Required: <strong>{"Yes" if incident.get("requires_human_review", True) else "No"}</strong>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    ev_col, img_col = st.columns([1.2, 1.0])
    with ev_col:
        st.markdown("**Supporting CV Evidence**")
        for item in report.get("evidence") or incident.get("evidence", []):
            st.markdown(f"- {item}")
        st.caption(f"Referenced frame indices: {incident.get('frame_refs', [])}")
    with img_col:
        frame_path = incident.get("evidence_frame_path")
        if frame_path and Path(frame_path).exists():
            st.image(frame_path, caption=f"Evidence snapshot ({incident['event_id']})", use_container_width=True)
        else:
            st.info("No evidence snapshot saved for this event.")

    s1, s2, s3 = st.columns(3)
    with s1:
        if st.button("Mark REVIEWED", key=f"rev_{incident['event_id']}", use_container_width=True):
            db.update_incident_status(incident["event_id"], "REVIEWED")
            st.rerun()
    with s2:
        if st.button("Mark OPEN", key=f"open_{incident['event_id']}", use_container_width=True):
            db.update_incident_status(incident["event_id"], "OPEN")
            st.rerun()
    with s3:
        if st.button("Dismiss False Positive", key=f"dis_{incident['event_id']}", use_container_width=True):
            db.update_incident_status(incident["event_id"], "DISMISSED")
            st.rerun()


def _render_analytics(videos: List[dict], incidents: List[dict]) -> None:
    st.markdown("---")
    st.markdown("### Traffic & Safety Analytics")
    if not videos:
        st.info("Process a surveillance video to populate vehicle distribution, confidence stats, and incident analytics.")
        return

    chart_template = "plotly_dark"
    c1, c2, c3 = st.columns(3)

    # Vehicle distribution across processed videos
    veh_counts: Dict[str, int] = {}
    for v in videos:
        for k, cnt in v.get("vehicle_distribution", {}).items():
            veh_counts[k] = veh_counts.get(k, 0) + int(cnt)
    with c1:
        if veh_counts:
            df_veh = pd.DataFrame(
                [{"Vehicle": k.title(), "Unique Count": v} for k, v in sorted(veh_counts.items())]
            )
            fig = px.bar(
                df_veh,
                x="Vehicle",
                y="Unique Count",
                title="Vehicle Distribution (Unique Tracks)",
                template=chart_template,
                color="Vehicle",
            )
            fig.update_layout(showlegend=False, margin=dict(l=16, r=16, t=42, b=16), height=280, paper_bgcolor="#121826", plot_bgcolor="#121826")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No vehicles detected yet.")

    # Incident distribution by event type
    with c2:
        if incidents:
            evt_counts: Dict[str, int] = {}
            for inc in incidents:
                label = inc["event_type"].replace("_", " ").title()
                evt_counts[label] = evt_counts.get(label, 0) + 1
            df_evt = pd.DataFrame([{"Event Type": k, "Count": v} for k, v in evt_counts.items()])
            fig2 = px.bar(
                df_evt,
                x="Event Type",
                y="Count",
                title="Incident Distribution by Type",
                template=chart_template,
                color_discrete_sequence=["#38bdf8"],
            )
            fig2.update_layout(margin=dict(l=16, r=16, t=42, b=16), height=280, paper_bgcolor="#121826", plot_bgcolor="#121826")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No incidents flagged yet.")

    # Severity breakdown
    with c3:
        if incidents:
            sev_counts: Dict[str, int] = {}
            for inc in incidents:
                sev_counts[inc["severity"]] = sev_counts.get(inc["severity"], 0) + 1
            df_sev = pd.DataFrame([{"Severity": k, "Count": v} for k, v in sev_counts.items()])
            color_map = {"CRITICAL": "#ef4444", "HIGH": "#f97316", "MEDIUM": "#f59e0b", "LOW": "#22c55e"}
            fig3 = px.pie(
                df_sev,
                names="Severity",
                values="Count",
                title="Incident Severity Breakdown",
                hole=0.45,
                template=chart_template,
                color="Severity",
                color_discrete_map=color_map,
            )
            fig3.update_layout(margin=dict(l=16, r=16, t=42, b=16), height=280, paper_bgcolor="#121826", plot_bgcolor="#121826")
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("No severity data yet.")

    # Confidence statistics table
    st.markdown("#### Detection Confidence Statistics (Per Video)")
    conf_rows = []
    for v in videos:
        cs = v.get("confidence_stats", {})
        conf_rows.append(
            {
                "Video ID": v["video_id"],
                "Filename": v["filename"],
                "Resolution": f'{v["width"]}x{v["height"]}',
                "FPS": v["fps"],
                "Frames": v["frame_count"],
                "Unique Vehicles": v["unique_vehicles"],
                "Total Detections": v["total_detections"],
                "Mean Conf": cs.get("mean", 0.0),
                "Min Conf": cs.get("min", 0.0),
                "Max Conf": cs.get("max", 0.0),
                "Std Conf": cs.get("std", 0.0),
            }
        )
    st.dataframe(pd.DataFrame(conf_rows), use_container_width=True, hide_index=True)

    # Event history table
    if incidents:
        st.markdown("#### Incident History")
        inc_rows = [
            {
                "Event ID": i["event_id"],
                "Camera": i["camera_id"],
                "Type": i["event_type"],
                "Vehicle": f'{i["vehicle_type"]} #{i["vehicle_id"]}',
                "Time (s)": i["timestamp_sec"],
                "Duration (s)": i["duration_sec"],
                "Conf": i["confidence"],
                "Severity": i["severity"],
                "Status": i["status"],
                "Engine": i["analysis_source"],
            }
            for i in incidents
        ]
        st.dataframe(pd.DataFrame(inc_rows), use_container_width=True, hide_index=True)


def main() -> None:
    db = get_db()
    _render_header()
    cfg = _render_sidebar()
    _render_overview_metrics(db)

    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        st.markdown("### Video Ingestion & Detection")
        uploaded = st.file_uploader(
            "Upload traffic surveillance video (MP4, AVI, MOV)",
            type=[ext.lstrip(".") for ext in ALLOWED_VIDEO_EXTENSIONS],
        )

        if uploaded is not None:
            saved_path = UPLOADS_DIR / uploaded.name
            if not saved_path.exists() or saved_path.stat().st_size != len(uploaded.getvalue()):
                saved_path.write_bytes(uploaded.getvalue())

            try:
                meta = extract_video_metadata(saved_path)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Resolution", f"{meta.width}x{meta.height}")
                m2.metric("FPS", f"{meta.fps:.1f}")
                m3.metric("Frames", meta.frame_count)
                m4.metric("Duration", f"{meta.duration_sec:.1f}s")
            except Exception as exc:
                st.error(f"Video validation failed: {exc}")
                saved_path = None

            if saved_path is not None and st.button("Run Detection & Safety Analysis", type="primary", use_container_width=True):
                try:
                    vid_id = _process_uploaded_video(saved_path, uploaded.name, cfg, db)
                    st.session_state["selected_video_id"] = vid_id
                    st.success(f"Completed processing {vid_id}.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Processing failed: {exc}")
        else:
            with st.expander("Need a sample traffic video?", expanded=False):
                st.markdown(
                    "- Place any short street/highway `.mp4` clip in `uploads/` and upload it above.\n"
                    "- Tip: Short 5–20 second clips (720p or 1080p) process very quickly on Apple Silicon MPS.\n"
                    "- You can also generate a smoke-test clip locally or download a royalty-free traffic clip from Pexels/Pixabay."
                )

        videos = db.list_videos()
        if videos:
            vid_options = {f"{v['video_id']} — {v['filename']} ({v['unique_vehicles']} vehicles)": v for v in videos}
            selected_label = st.selectbox("Select Processed Video", list(vid_options.keys()))
            active_vid = vid_options[selected_label]

            tab_ann, tab_orig = st.tabs(["Annotated Output", "Original Footage"])
            with tab_ann:
                ann_path = active_vid.get("annotated_path")
                if ann_path and Path(ann_path).exists():
                    st.video(ann_path)
                else:
                    st.warning("Annotated output file is missing on disk.")
            with tab_orig:
                src_path = active_vid.get("source_path")
                if src_path and Path(src_path).exists():
                    st.video(src_path)
                else:
                    st.warning("Original source video is missing on disk.")

    with right_col:
        st.markdown("### Incident Feed")
        incidents = db.list_incidents()
        if not incidents:
            st.info(
                "No incidents recorded yet. Upload and process a traffic video on the left to "
                "run YOLO11n + ByteTrack and generate grounded incident reports."
            )
        else:
            for inc in incidents[:8]:
                sev = inc["severity"]
                st.markdown(
                    f'<div class="incident-card {sev}">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                    f'<span style="font-weight:600;font-size:0.88rem;">{inc["event_type"].replace("_", " ").title()}</span>'
                    f'<span class="sev-badge sev-{sev}">{sev}</span>'
                    f'</div>'
                    f'<div style="color:#94a3b8;font-size:0.78rem;margin-top:0.25rem;">'
                    f'ID: <code>{inc["event_id"]}</code> &bull; '
                    f'{inc["vehicle_type"].upper()} #{inc["vehicle_id"]} &bull; '
                    f't={inc["timestamp_sec"]:.1f}s &bull; '
                    f'Status: <strong>{inc["status"]}</strong>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            options = {
                f'{i["event_id"]} [{i["severity"]}] {i["event_type"]} (t={i["timestamp_sec"]:.1f}s)': i
                for i in incidents
            }
            selected_inc_label = st.selectbox("Inspect Incident", list(options.keys()))
            _render_incident_detail(options[selected_inc_label], db)

    _render_analytics(db.list_videos(), db.list_incidents())


if __name__ == "__main__":
    main()
