"""
Structured 5-stage progress protocol for the OVERBOARD solver and verification pipeline (KI-060).

Every progress event is emitted as a single machine-readable stdout line:
    ##OVERBOARD-PROGRESS## {json}

Stages and canonical weights:
  1. seeding             (stage_index: 1, weight: 0.01)
  2. solve               (stage_index: 2, weight: 0.25)
  3. audit_cpu           (stage_index: 3, weight: 0.04)
  4. reachability_immrax (stage_index: 4, weight: 0.68)
  5. scoring             (stage_index: 5, weight: 0.02)
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Callable, Dict, Optional, Tuple

PROGRESS_MARKER = "##OVERBOARD-PROGRESS## "
PROGRESS_PREFIX = "##OVERBOARD-PROGRESS##"

STAGE_ORDER: Tuple[str, ...] = (
    "seeding",
    "solve",
    "audit_cpu",
    "reachability_immrax",
    "scoring",
)

STAGE_TOTAL: int = len(STAGE_ORDER)

STAGE_INDEX: Dict[str, int] = {
    name: idx for idx, name in enumerate(STAGE_ORDER, start=1)
}

STAGE_WEIGHTS: Dict[str, float] = {
    "seeding": 0.01,
    "solve": 0.25,
    "audit_cpu": 0.04,
    "reachability_immrax": 0.68,
    "scoring": 0.02,
}

STAGE_BASE_WEIGHTS: Dict[str, float] = {
    "seeding": 0.00,
    "solve": 0.01,
    "audit_cpu": 0.26,
    "reachability_immrax": 0.30,
    "scoring": 0.98,
}

IMMRAX_SUBSTAGES: Tuple[str, ...] = (
    "compiling_xla",
    "interval_rollout",
    "clearance_audit",
)


def _finite_float(value: Any, ndigits: Optional[int] = None) -> Optional[float]:
    """Convert value to a finite float, or None if NaN/Inf/non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, ndigits) if ndigits is not None else num


def sanitize_progress_value(value: Any) -> Any:
    """Recursively sanitize a value so json.dumps(..., allow_nan=False) never fails."""
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_progress_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_progress_value(v) for v in value]
    try:
        num = float(value)
        return num if math.isfinite(num) else None
    except (TypeError, ValueError):
        return str(value)


def compute_overall_percent(
    stage: str,
    stage_fraction: float = 0.0,
    candidate_index: int = 1,
    candidate_total: int = 1,
) -> float:
    """Compute overall pipeline completion percentage in [0.0, 100.0].

    For per-candidate validation stages (`audit_cpu` and `reachability_immrax`),
    their combined 72% weight (26%..98%) is partitioned across candidates so
    that sequential candidate verification progresses monotonically from 26% to 98%.
    """
    if stage not in STAGE_WEIGHTS:
        raise ValueError(f"Unknown progress stage {stage!r}; expected one of {STAGE_ORDER}")

    frac = _finite_float(stage_fraction)
    frac = 0.0 if frac is None else max(0.0, min(1.0, frac))
    c_total = max(1, int(candidate_total or 1))
    c_idx = max(1, min(c_total, int(candidate_index or 1)))

    if stage == "seeding":
        overall = STAGE_BASE_WEIGHTS["seeding"] + STAGE_WEIGHTS["seeding"] * frac
    elif stage == "solve":
        cand_progress = ((c_idx - 1) + frac) / float(c_total)
        overall = STAGE_BASE_WEIGHTS["solve"] + STAGE_WEIGHTS["solve"] * cand_progress
    elif stage in ("audit_cpu", "reachability_immrax"):
        val_base = STAGE_BASE_WEIGHTS["audit_cpu"]
        val_total_weight = STAGE_WEIGHTS["audit_cpu"] + STAGE_WEIGHTS["reachability_immrax"]
        cand_slice = val_total_weight / float(c_total)
        cand_base = val_base + (c_idx - 1) * cand_slice
        audit_share = STAGE_WEIGHTS["audit_cpu"] / val_total_weight
        reach_share = STAGE_WEIGHTS["reachability_immrax"] / val_total_weight
        if stage == "audit_cpu":
            overall = cand_base + cand_slice * (audit_share * frac)
        else:
            overall = cand_base + cand_slice * (audit_share + reach_share * frac)
    else:  # scoring
        overall = STAGE_BASE_WEIGHTS["scoring"] + STAGE_WEIGHTS["scoring"] * frac

    return round(max(0.0, min(100.0, overall * 100.0)), 1)


def build_progress_payload(
    stage: str,
    *,
    detail: str = "",
    substage: Optional[str] = None,
    stage_fraction: float = 0.0,
    overall_percent: Optional[float] = None,
    candidate_index: int = 1,
    candidate_total: int = 1,
    elapsed_s: float = 0.0,
    eta_s: Optional[float] = None,
    job_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a standardized, JSON-safe progress event dictionary."""
    if stage not in STAGE_INDEX:
        raise ValueError(f"Unknown progress stage {stage!r}; expected one of {STAGE_ORDER}")

    c_total = max(1, int(candidate_total or 1))
    c_idx = max(1, min(c_total, int(candidate_index or 1)))
    if overall_percent is None:
        pct = compute_overall_percent(
            stage,
            stage_fraction=stage_fraction,
            candidate_index=c_idx,
            candidate_total=c_total,
        )
    else:
        raw_pct = _finite_float(overall_percent)
        pct = round(max(0.0, min(100.0, raw_pct if raw_pct is not None else 0.0)), 1)

    elapsed = _finite_float(elapsed_s, 2)
    if elapsed is None or elapsed < 0.0:
        elapsed = 0.0

    eta = _finite_float(eta_s, 1)
    if eta is None and pct >= 2.0 and elapsed > 0.0:
        remaining = elapsed * max(0.0, 100.0 - pct) / max(pct, 1e-3)
        eta = _finite_float(remaining, 1)

    payload: Dict[str, Any] = {
        "job_id": str(job_id) if job_id else None,
        "stage": stage,
        "stage_index": STAGE_INDEX[stage],
        "stage_total": STAGE_TOTAL,
        "overall_percent": pct,
        "candidate_index": c_idx,
        "candidate_total": c_total,
        "substage": str(substage) if substage else None,
        "detail": str(detail or ""),
        "elapsed_s": elapsed,
        "eta_s": eta,
    }
    if extra:
        for key, value in extra.items():
            if key not in payload:
                payload[key] = sanitize_progress_value(value)
    return sanitize_progress_value(payload)


def format_progress_line(payload: Dict[str, Any]) -> str:
    """Serialize a progress payload as a single ##OVERBOARD-PROGRESS## JSON line."""
    clean = sanitize_progress_value(payload)
    return PROGRESS_MARKER + json.dumps(clean, separators=(",", ":"), allow_nan=False)


def parse_progress_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse a ##OVERBOARD-PROGRESS## line into a dict, or return None if not a valid progress line."""
    if not isinstance(line, str):
        return None
    text = line.strip()
    if not text.startswith(PROGRESS_PREFIX):
        return None
    raw_json = text[len(PROGRESS_PREFIX):].strip()
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json)
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, dict) or "stage" not in parsed:
        return None
    return parsed


class ProgressTracker:
    """Tracks elapsed time and emits structured ##OVERBOARD-PROGRESS## lines."""

    def __init__(
        self,
        *,
        candidate_total: int = 1,
        job_id: Optional[str] = None,
        enabled: bool = True,
        started_monotonic: Optional[float] = None,
        emit_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.candidate_total = max(1, int(candidate_total or 1))
        self.job_id = str(job_id) if job_id else None
        self.enabled = bool(enabled)
        self.started_monotonic = (
            float(started_monotonic)
            if started_monotonic is not None
            else time.monotonic()
        )
        self._emit_fn = emit_fn
        self._last_percent = 0.0

    def worker_meta(self, candidate_index: int) -> Dict[str, Any]:
        """Return picklable metadata so a worker subprocess can emit progress."""
        return {
            "candidate_index": max(1, int(candidate_index)),
            "candidate_total": self.candidate_total,
            "job_id": self.job_id,
            "enabled": self.enabled,
            "started_monotonic": self.started_monotonic,
        }

    @classmethod
    def from_worker_meta(cls, meta: Optional[Dict[str, Any]]) -> Optional["ProgressTracker"]:
        """Reconstruct a ProgressTracker inside a worker process from picklable metadata."""
        if not isinstance(meta, dict) or not meta.get("enabled"):
            return None
        return cls(
            candidate_total=int(meta.get("candidate_total", 1)),
            job_id=meta.get("job_id"),
            enabled=True,
            started_monotonic=meta.get("started_monotonic"),
            emit_fn=lambda line: print(line, flush=True),
        )

    def emit(
        self,
        stage: str,
        *,
        detail: str = "",
        substage: Optional[str] = None,
        stage_fraction: float = 0.0,
        candidate_index: int = 1,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Build and emit a progress event if enabled."""
        if not self.enabled:
            return None
        elapsed = max(0.0, time.monotonic() - self.started_monotonic)
        pct = compute_overall_percent(
            stage,
            stage_fraction=stage_fraction,
            candidate_index=candidate_index,
            candidate_total=self.candidate_total,
        )
        if pct < self._last_percent:
            pct = self._last_percent
        else:
            self._last_percent = pct

        payload = build_progress_payload(
            stage,
            detail=detail,
            substage=substage,
            stage_fraction=stage_fraction,
            overall_percent=pct,
            candidate_index=candidate_index,
            candidate_total=self.candidate_total,
            elapsed_s=elapsed,
            job_id=self.job_id,
            extra=extra,
        )
        line = format_progress_line(payload)
        if self._emit_fn is not None:
            self._emit_fn(line)
        else:
            print(line, flush=True)
        return payload

    def emit_solver_iteration(
        self,
        candidate_index: int,
        info: Dict[str, Any],
        max_iter: int = 500,
    ) -> Optional[Dict[str, Any]]:
        """Emit a Stage 2 ('solve') event from an optimizer progress_callback dict."""
        if not self.enabled or not isinstance(info, dict):
            return None
        iteration = int(info.get("iter", 0) or 0)
        cost = _finite_float(info.get("cost"), 4)
        inf_pr = _finite_float(info.get("inf_pr"), 6)
        inf_du = _finite_float(info.get("inf_du"), 6)
        stage_label = info.get("stage_label")
        done = bool(info.get("done", False))
        denom = max(50, int(max_iter or 500))
        frac = 1.0 if done else min(0.95, float(iteration) / float(denom))

        parts = [f"Candidate {candidate_index}/{self.candidate_total}"]
        if stage_label:
            parts.append(f"stage {stage_label}")
        if done:
            parts.append(f"converged at iter {iteration}" if info.get("converged", True) else f"stopped at iter {iteration}")
        else:
            parts.append(f"IPOPT iter {iteration}")
        if cost is not None:
            parts.append(f"cost={cost:.3f}")
        if inf_pr is not None:
            parts.append(f"inf_pr={inf_pr:.2e}")

        extra: Dict[str, Any] = {"iter": iteration}
        if cost is not None:
            extra["cost"] = cost
        if inf_pr is not None:
            extra["inf_pr"] = inf_pr
        if inf_du is not None:
            extra["inf_du"] = inf_du

        return self.emit(
            "solve",
            detail=" | ".join(parts),
            stage_fraction=frac,
            candidate_index=candidate_index,
            extra=extra,
        )
