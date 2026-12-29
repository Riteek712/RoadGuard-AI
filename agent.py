"""Lightweight LangGraph incident investigation workflow for RoadGuard AI."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple, TypedDict

from langgraph.graph import END, StateGraph

from slm import IncidentReport, LocalSLMClient, build_fallback_report
from traffic_rules import determine_baseline_severity

logger = logging.getLogger(__name__)


class InvestigationState(TypedDict, total=False):
    event: Dict[str, Any]
    evidence_sufficient: bool
    baseline_severity: str
    report: Dict[str, Any]
    analysis_source: str


class IncidentInvestigatorAgent:
    """Single-agent LangGraph workflow that grounds SLM analysis in CV evidence."""

    def __init__(self, slm_client: Optional[LocalSLMClient] = None) -> None:
        self.slm_client = slm_client or LocalSLMClient()
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        workflow = StateGraph(InvestigationState)
        workflow.add_node("assess_evidence", self._node_assess_evidence)
        workflow.add_node("baseline_severity", self._node_baseline_severity)
        workflow.add_node("slm_analyze", self._node_slm_analyze)
        workflow.add_node("finalize", self._node_finalize)

        workflow.set_entry_point("assess_evidence")
        workflow.add_edge("assess_evidence", "baseline_severity")
        workflow.add_edge("baseline_severity", "slm_analyze")
        workflow.add_edge("slm_analyze", "finalize")
        workflow.add_edge("finalize", END)
        return workflow.compile()

    def _node_assess_evidence(self, state: InvestigationState) -> InvestigationState:
        event = state["event"]
        conf = float(event.get("confidence", 0.0))
        frame_refs = event.get("frame_refs", [])
        evidence = event.get("evidence", [])
        sufficient = conf >= 0.40 and len(frame_refs) >= 2 and len(evidence) >= 1
        return {"evidence_sufficient": sufficient}

    def _node_baseline_severity(self, state: InvestigationState) -> InvestigationState:
        event = state["event"]
        severity = determine_baseline_severity(
            event_type=str(event.get("event_type", "")),
            vehicle_type=str(event.get("vehicle_type", "car")),
            duration_sec=float(event.get("duration", 0.0)),
            confidence=float(event.get("confidence", 0.0)),
        )
        return {"baseline_severity": severity}

    def _node_slm_analyze(self, state: InvestigationState) -> InvestigationState:
        event = dict(state["event"])
        event["severity_candidate"] = state.get("baseline_severity", event.get("severity_candidate", "MEDIUM"))
        if not state.get("evidence_sufficient", True):
            notes = list(event.get("evidence", []))
            notes.append("Evidence flagged as potentially insufficient (low confidence or few frames).")
            event["evidence"] = notes

        try:
            report, source = self.slm_client.generate_report(event)
        except Exception as exc:
            logger.warning("Agent SLM node failed, falling back: %s", exc)
            report = build_fallback_report(event, reason=str(exc))
            source = "deterministic_fallback"

        return {"report": report.model_dump(), "analysis_source": source}

    def _node_finalize(self, state: InvestigationState) -> InvestigationState:
        report = dict(state.get("report", {}))
        event = state["event"]

        # Safety invariants: always preserve original CV evidence & require human review
        original_ev = list(event.get("evidence", []))
        current_ev = list(report.get("evidence", []))
        for item in original_ev:
            if item not in current_ev:
                current_ev.insert(0, item)
        report["evidence"] = current_ev
        report["requires_human_review"] = True

        # Ensure Pydantic schema validity
        validated = IncidentReport(**report)
        return {
            "report": validated.model_dump(),
            "analysis_source": state.get("analysis_source", "deterministic_fallback"),
        }

    def investigate(self, event: Dict[str, Any]) -> Tuple[IncidentReport, str]:
        """Run the investigation graph for a single structured TrafficEvent dict."""
        result = self._graph.invoke({"event": event})
        report = IncidentReport(**result["report"])
        source = str(result.get("analysis_source", "deterministic_fallback"))
        return report, source
