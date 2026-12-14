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


# Largest finite-difference projected gradient at which a point counts as
# stationary. SciPy's own test is 1e-5, but on a noisy likelihood it usually
# stops on its relative-reduction test instead, leaving gradients near 1e-4
# at real optima; stalled searches leave gradients of 1e-2 or more.
_STATIONARITY_TOLERANCE = 1e-3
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
    counts as converged only if SciPy reports success at a valid point that
    was first reached after the last invalid value, or that is stationary: a
    finite projected gradient (so its finite-difference probes were valid
    too) within ``_STATIONARITY_TOLERANCE``. Other stops keep SciPy's
    message with a note.
    """

    evaluations = 0
    last_invalid = 0  # Number of the last non-finite evaluation; 0 for none.
    # Evaluation number and validity of each point when first evaluated.
    # SciPy's final ``fun`` can belong to a rejected trial point rather than
    # the returned ``x``, so validity is looked up here instead.
    first_seen: dict[bytes, tuple[int, bool]] = {}

    def counted(point: Array) -> float:
        nonlocal evaluations, last_invalid
        evaluations += 1
        value = objective(point)
        valid = bool(np.isfinite(value))
        first_seen.setdefault(
            np.asarray(point, dtype=float).tobytes(), (evaluations, valid)
        )
        if valid:
            return value
        # NaN would leave SciPy's final value NaN; inf keeps it comparable.
        last_invalid = evaluations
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
    if not last_invalid:
        return _SearchOutcome(point, evaluations, bool(result.success), message)
    key = point.tobytes()
    if key not in first_seen:
        counted(point)
    reached_at, valid = first_seen[key]
    if not valid:
        message = "stopped at numerically invalid noise settings"
        return _SearchOutcome(point, evaluations, False, message)
    if not result.success:
        return _SearchOutcome(point, evaluations, False, f"{message}; {_INVALID_STEP}")
    if reached_at > last_invalid or _is_stationary(point, result.jac):
        return _SearchOutcome(point, evaluations, True, message)
    # SciPy reports success where a restart after the invalid value stalled.
    return _SearchOutcome(point, evaluations, False, f"stopped early: {_INVALID_STEP}")


def _is_stationary(point: Array, gradient: Array) -> bool:
    """Return whether the projected gradient on the unit cube is near zero."""

    gradient = np.asarray(gradient, dtype=float)
    if not np.isfinite(gradient).all():
        return False
    projected = np.clip(point - gradient, 0.0, 1.0) - point
    return float(np.max(np.abs(projected))) <= _STATIONARITY_TOLERANCE
