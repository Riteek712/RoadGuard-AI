"""Local Small Language Model (Qwen2.5-3B-Instruct 4-bit via Apple MLX) wrapper."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from config import (
    DEFAULT_ADAPTER_DIR,
    SLM_ADAPTER_PATH,
    SLM_ENABLED,
    SLM_MAX_TOKENS,
    SLM_MODEL_ID,
)

logger = logging.getLogger(__name__)

SeverityType = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]

SYSTEM_PROMPT = (
    "You are RoadGuard AI, an intelligent transportation safety analyst. "
    "You analyze structured computer-vision events strictly from the provided JSON evidence. "
    "Never invent observations, speeds, license plates, or legal violations. "
    "Always acknowledge uncalibrated camera limitations when evidence is insufficient. "
    "Never make autonomous enforcement decisions; recommend human operator review. "
    "Respond with a single valid JSON object matching this schema:\n"
    '{"incident_type": str, "severity": "LOW"|"MEDIUM"|"HIGH"|"CRITICAL", '
    '"incident_summary": str, "evidence": [str], "recommended_action": str, '
    '"requires_human_review": true}'
)


class IncidentReport(BaseModel):
    """Structured incident report validated by Pydantic."""

    incident_type: str
    severity: SeverityType
    incident_summary: str
    evidence: List[str] = Field(default_factory=list)
    recommended_action: str
    requires_human_review: bool = True


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Robustly extract the first JSON object from model text output."""
    text = raw_text.strip()
    if not text:
        return None

    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # Direct parse attempt
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def build_fallback_report(event: Dict[str, Any], reason: str = "deterministic baseline") -> IncidentReport:
    """Create a grounded, conservative IncidentReport without inventing facts."""
    event_type = str(event.get("event_type", "unknown_event"))
    vehicle_type = str(event.get("vehicle_type", "vehicle"))
    vehicle_id = event.get("vehicle_id", "unknown")
    severity = str(event.get("severity_candidate", "MEDIUM")).upper()
    if severity not in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
        severity = "MEDIUM"
    duration = float(event.get("duration", 0.0))
    confidence = float(event.get("confidence", 0.0))
    evidence_list = list(event.get("evidence", []))

    summary_map = {
        "restricted_zone_entry": (
            f"A potential restricted-zone entry was detected for {vehicle_type} (track #{vehicle_id}) "
            f"over {duration:.1f}s (mean confidence {confidence:.2f})."
        ),
        "stationary_vehicle": (
            f"A potential stationary {vehicle_type} (track #{vehicle_id}) was observed "
            f"for {duration:.1f}s (mean confidence {confidence:.2f})."
        ),
        "wrong_way_movement": (
            f"Potential wrong-way movement was detected for {vehicle_type} (track #{vehicle_id}) "
            f"over {duration:.1f}s (mean confidence {confidence:.2f})."
        ),
    }
    action_map = {
        "restricted_zone_entry": "Request human operator verification of the restricted-zone clip before taking action.",
        "stationary_vehicle": "Have an operator inspect the camera feed to distinguish a stopped hazard from normal traffic congestion.",
        "wrong_way_movement": "Prioritize immediate human operator review of the camera feed to confirm travel direction.",
    }

    if confidence < 0.45:
        evidence_list.append(
            "Detection confidence is relatively low; evidence may be insufficient for definitive assessment."
        )
    if reason:
        logger.debug("Using fallback report (%s)", reason)

    return IncidentReport(
        incident_type=event_type,
        severity=severity,  # type: ignore[arg-type]
        incident_summary=summary_map.get(
            event_type,
            f"Potential road safety event '{event_type}' detected for {vehicle_type} (track #{vehicle_id}).",
        ),
        evidence=evidence_list,
        recommended_action=action_map.get(
            event_type, "Request human operator verification using the supporting video clip."
        ),
        requires_human_review=True,
    )


def parse_and_validate_report(
    raw_text: str,
    event: Dict[str, Any],
) -> Tuple[IncidentReport, bool]:
    """Parse raw SLM text into a validated IncidentReport while preserving CV evidence.

    Returns (report, used_slm_output).
    """
    parsed = extract_json_object(raw_text)
    if parsed is None:
        return build_fallback_report(event, reason="malformed JSON from SLM"), False

    try:
        # Preserve original CV evidence verbatim alongside any concise model points
        original_evidence = list(event.get("evidence", []))
        model_evidence = parsed.get("evidence", [])
        if not isinstance(model_evidence, list):
            model_evidence = []
        merged_evidence = original_evidence + [
            str(e) for e in model_evidence if str(e) not in original_evidence
        ]

        severity = str(parsed.get("severity", event.get("severity_candidate", "MEDIUM"))).upper()
        if severity not in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
            severity = str(event.get("severity_candidate", "MEDIUM")).upper()

        report = IncidentReport(
            incident_type=str(event.get("event_type", parsed.get("incident_type", "unknown"))),
            severity=severity,  # type: ignore[arg-type]
            incident_summary=str(parsed.get("incident_summary", "")).strip()
            or build_fallback_report(event).incident_summary,
            evidence=merged_evidence[:8],
            recommended_action=str(parsed.get("recommended_action", "")).strip()
            or "Request human operator verification.",
            requires_human_review=True,  # Enforce human-in-the-loop safety invariant
        )
        return report, True
    except Exception as exc:
        logger.warning("SLM output validation failed: %s", exc)
        return build_fallback_report(event, reason=f"validation error: {exc}"), False


class LocalSLMClient:
    """Lazy-loading local MLX-LM client for Qwen2.5-3B-Instruct (4-bit)."""

    def __init__(
        self,
        model_id: str = SLM_MODEL_ID,
        adapter_path: Optional[str] = None,
        max_tokens: int = SLM_MAX_TOKENS,
        enabled: bool = SLM_ENABLED,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path if adapter_path is not None else SLM_ADAPTER_PATH
        self.max_tokens = max_tokens
        self.enabled = enabled
        self._model: Any = None
        self._tokenizer: Any = None
        self._load_error: Optional[str] = None
        self._active_source: str = "unloaded"

    def _resolve_adapter(self) -> Optional[str]:
        candidates = []
        if self.adapter_path:
            candidates.append(Path(self.adapter_path))
        candidates.append(DEFAULT_ADAPTER_DIR)
        for cand in candidates:
            if cand.exists() and (cand / "adapters.safetensors").exists():
                return str(cand)
        return None

    def load(self) -> bool:
        """Load local MLX model (and optional LoRA adapter). Returns True on success."""
        if not self.enabled:
            self._load_error = "SLM disabled by configuration"
            return False
        if self._model is not None and self._tokenizer is not None:
            return True
        try:
            from mlx_lm import load

            adapter = self._resolve_adapter()
            if adapter:
                logger.info("Loading MLX SLM '%s' with LoRA adapter '%s'", self.model_id, adapter)
                self._model, self._tokenizer = load(self.model_id, adapter_path=adapter)
                self._active_source = "mlx_lora_adapter"
            else:
                logger.info("Loading base MLX SLM '%s' (no trained adapter found)", self.model_id)
                self._model, self._tokenizer = load(self.model_id)
                self._active_source = "mlx_base_model"
            self._load_error = None
            return True
        except Exception as exc:
            self._load_error = str(exc)
            self._active_source = "deterministic_fallback"
            logger.warning("Unable to load local MLX SLM: %s", exc)
            return False

    @property
    def status(self) -> str:
        if self._model is not None:
            return self._active_source
        return f"unavailable ({self._load_error})" if self._load_error else "not_loaded"

    def generate_report(self, event: Dict[str, Any]) -> Tuple[IncidentReport, str]:
        """Generate a validated IncidentReport for a structured CV event."""
        if not self.load():
            return build_fallback_report(event, reason=self._load_error or "model unavailable"), "deterministic_fallback"

        try:
            from mlx_lm import generate

            user_prompt = (
                "Analyze the following structured traffic safety event from an uncalibrated CCTV camera "
                "and return only the JSON incident report:\n"
                f"{json.dumps(event, indent=2)}"
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            raw_output = generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=self.max_tokens,
                verbose=False,
            )
            report, ok = parse_and_validate_report(raw_output, event)
            source = self._active_source if ok else "deterministic_fallback"
            return report, source
        except Exception as exc:
            logger.warning("Local SLM generation failed: %s", exc)
            return build_fallback_report(event, reason=str(exc)), "deterministic_fallback"
