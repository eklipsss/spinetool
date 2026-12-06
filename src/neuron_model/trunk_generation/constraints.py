"""Validity checks of a generated branch (t-module-technical-spec.md, section 7).

Every sample, whatever the model, passes the same checks; the thresholds are calibrated on the training branches
(real branches must pass with <= 1 % rejections, otherwise the thresholds are wrong, not the branches)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .. import branch_geometry as bg


@dataclass(frozen=True)
class TrunkLimits:
    radius_min_nm: float = 80.0
    radius_max_nm: float = 1500.0
    c_r_kappa: float = 0.5  # max r * kappa (necessary for a fold-free tube; 0.5 leaves a margin for the discretisation)
    kappa_max: Optional[float] = None  # nm^-1; None = not checked
    tortuosity_max: Optional[float] = None
    check_contact: bool = True
    # optional radius classes of the kappa threshold: [[upper median radius of the trunk, nm (None = no bound), kappa_max], ...]
    # in increasing order; a trunk is checked against the first class whose bound exceeds its median radius. None: one
    # threshold ``kappa_max`` for all trunks (the old behaviour; old limits.json files have no such field)
    kappa_max_by_radius: Optional[List[List[Optional[float]]]] = None

    @classmethod
    def from_data(cls, kappa: Sequence[np.ndarray], tortuosity: Sequence[float], *, quantile: float = 99.9, safety: float = 1.2,
                  radii: Optional[Sequence[np.ndarray]] = None, radius_edges_nm: Optional[Sequence[float]] = None, min_branches: int = 200,
                  only_relax: bool = True, radius_min_from_data: bool = False, **kwargs: Any) -> "TrunkLimits":
        """kappa_max / tortuosity_max from the training branches (99.9 % quantile x ``safety`` / quantile).

        With ``radii`` (node radii of the same branches, nm) and ``radius_edges_nm``: a kappa threshold per class of the
        median branch radius, by the same rule (bending amplitude falls with the radius, roughly r^-0.9, so one pooled
        threshold cuts the thin branches far more often than the thick ones). A class with < ``min_branches`` branches
        gets the pooled threshold; ``only_relax``: a class threshold is never below the pooled one (only thin classes are
        relaxed, the checks of thick trunks stay as before). ``radius_min_from_data``: ``radius_min_nm`` = min(default,
        (100 - quantile) % quantile of the node radii / ``safety``), so that real thin branches pass the radius check."""
        flat = np.concatenate([np.asarray(k, dtype=float)[np.isfinite(k)] for k in kappa])
        pooled = float(np.percentile(flat, quantile) * safety)
        extra: Dict[str, Any] = {}
        if radii is not None and radius_edges_nm:
            med = np.array([float(np.median(np.asarray(r, dtype=float))) for r in radii])
            edges = sorted(float(e) for e in radius_edges_nm)
            classes: List[List[Optional[float]]] = []
            for lo, hi in zip([0.0] + edges, edges + [None]):
                sel = (med >= lo) & (med < (np.inf if hi is None else hi))
                value = pooled
                if sel.sum() >= min_branches:
                    ks = [np.asarray(kappa[i], dtype=float) for i in np.flatnonzero(sel)]
                    kk = np.concatenate([k[np.isfinite(k)] for k in ks])
                    if len(kk):
                        value = float(np.percentile(kk, quantile) * safety)
                        if only_relax:
                            value = max(value, pooled)
                classes.append([hi, value])
            extra["kappa_max_by_radius"] = classes
        if radii is not None and radius_min_from_data:
            nodes = np.concatenate([np.asarray(r, dtype=float)[np.isfinite(r)] for r in radii])
            default = kwargs.pop("radius_min_nm", cls.radius_min_nm)
            extra["radius_min_nm"] = float(min(default, np.percentile(nodes, 100.0 - quantile) / safety))
        return cls(kappa_max=pooled, tortuosity_max=float(np.percentile(np.asarray(tortuosity, dtype=float), quantile)), **extra, **kwargs)

    def kappa_threshold(self, median_radius_nm: float) -> Optional[float]:
        """kappa threshold of a trunk with this median radius (``kappa_max`` without radius classes)."""
        if not self.kappa_max_by_radius:
            return self.kappa_max
        for upper, value in self.kappa_max_by_radius:
            if upper is None or median_radius_nm < float(upper):
                return None if value is None else float(value)
        return self.kappa_max

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def check_trunk(gamma: np.ndarray, radius: np.ndarray, kappa1: np.ndarray, kappa2: np.ndarray, step: float, limits: TrunkLimits) -> Dict[str, Any]:
    """``{"passed": bool, "reasons": [...], metrics...}``; kappa arrays have M-1 steps (a trailing NaN is ignored)."""
    m = len(radius)
    k = np.hypot(np.asarray(kappa1, dtype=float)[: m - 1], np.asarray(kappa2, dtype=float)[: m - 1])
    nodes = np.arange(m) * step
    reasons = []
    if not (np.isfinite(radius).all() and np.isfinite(gamma).all() and np.isfinite(k).all()):
        return {"passed": False, "reasons": ["non_finite"]}
    if radius.min() < limits.radius_min_nm or radius.max() > limits.radius_max_nm:
        reasons.append("radius_range")
    r_mid = 0.5 * (radius[:-1] + radius[1:])
    max_r_kappa = float((r_mid * k).max()) if len(k) else 0.0
    if max_r_kappa >= limits.c_r_kappa:
        reasons.append("r_kappa")
    kappa_limit = limits.kappa_threshold(float(np.median(radius)))
    if kappa_limit is not None and len(k) and k.max() > kappa_limit:
        reasons.append("kappa_max")
    chord = float(np.linalg.norm(gamma[-1] - gamma[0]))
    tortuosity = float(nodes[-1] / max(chord, 1e-9))
    if limits.tortuosity_max is not None and tortuosity > limits.tortuosity_max:
        reasons.append("tortuosity")
    contact, margin = (False, float("inf"))
    if limits.check_contact and not reasons:
        contact, margin = bg.tube_self_contact(gamma, radius, nodes, step)
        if contact:
            reasons.append("self_contact")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "max_r_kappa": max_r_kappa,
        "kappa_max_observed": float(k.max()) if len(k) else 0.0,
        "tortuosity": tortuosity,
        "contact_margin_nm": float(margin),
    }
