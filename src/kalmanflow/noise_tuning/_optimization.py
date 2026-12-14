"""Bounded local likelihood search. Requires SciPy (``kalmanflow[tuning]``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

Array = np.ndarray


@dataclass(frozen=True)
class _SearchOutcome:
    point: Array
    evaluations: int
    converged: bool
    message: str


# SciPy's default projected-gradient tolerance for L-BFGS-B.
_PROJECTED_GRADIENT_TOLERANCE = 1e-5
_INVALID_STEP = "a step reached numerically invalid noise settings"


def _local_search(
    objective: Callable[[Array], float], start: Array, max_evaluations: int
) -> _SearchOutcome:
    """Minimize ``objective`` over the unit cube from ``start`` with L-BFGS-B.

    The objective is deterministic and smooth in log-parameter space, so a
    quasi-Newton method with finite-difference gradients converges in far
    fewer evaluations than a global surrogate search.

    L-BFGS-B cannot step through a non-finite value. It restores the previous
    point and restarts, which can back off and converge, but a restart that
    makes no progress ends with SciPy reporting success at the point where
    the invalid value was met. After a non-finite value, a search therefore
    counts as converged only if SciPy reports success at a valid, stationary
    point: a finite projected gradient (so its finite-difference probes were
    valid too) within SciPy's tolerance. Other stops keep SciPy's message
    with a note.
    """

    evaluations = 0
    met_invalid_value = False
    # Whether each evaluated point was valid. SciPy's final ``fun`` can belong
    # to a rejected trial point rather than the returned ``x``.
    valid_points: dict[bytes, bool] = {}

    def counted(point: Array) -> float:
        nonlocal evaluations, met_invalid_value
        evaluations += 1
        value = objective(point)
        valid = bool(np.isfinite(value))
        valid_points[np.asarray(point, dtype=float).tobytes()] = valid
        if valid:
            return value
        # NaN would leave SciPy's final value NaN; inf keeps it comparable.
        met_invalid_value = True
        return np.inf

    # Differences of infinite values are expected here and handled below.
    with np.errstate(invalid="ignore"):
        result = minimize(
            counted,
            np.asarray(start, dtype=float),
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * len(start),
            options={"maxfun": max_evaluations},
        )
    point = np.asarray(result.x, dtype=float)
    message = str(result.message)
    if not met_invalid_value:
        return _SearchOutcome(point, evaluations, bool(result.success), message)
    key = point.tobytes()
    if key not in valid_points:
        counted(point)
    if not valid_points[key]:
        message = "stopped at numerically invalid noise settings"
        return _SearchOutcome(point, evaluations, False, message)
    if not result.success:
        return _SearchOutcome(point, evaluations, False, f"{message}; {_INVALID_STEP}")
    if _is_stationary(point, result.jac):
        return _SearchOutcome(point, evaluations, True, message)
    # SciPy reports success where a restart after the invalid value stalled.
    return _SearchOutcome(point, evaluations, False, f"stopped early: {_INVALID_STEP}")


def _is_stationary(point: Array, gradient: Array) -> bool:
    """Apply SciPy's projected-gradient convergence test on the unit cube."""

    gradient = np.asarray(gradient, dtype=float)
    if not np.isfinite(gradient).all():
        return False
    projected = np.clip(point - gradient, 0.0, 1.0) - point
    return float(np.max(np.abs(projected))) <= _PROJECTED_GRADIENT_TOLERANCE
