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


def _local_search(
    objective: Callable[[Array], float], start: Array, max_evaluations: int
) -> _SearchOutcome:
    """Minimize ``objective`` over the unit cube from ``start`` with L-BFGS-B.

    The objective is deterministic and smooth in log-parameter space, so a
    quasi-Newton method with finite-difference gradients converges in far
    fewer evaluations than a global surrogate search. L-BFGS-B cannot step
    through or back off from a non-finite value: it stops at the last valid
    point and SciPy still reports success. A search that meets one is
    therefore reported as not converged instead of trusting that message.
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
    if met_invalid_value:
        key = point.tobytes()
        if key not in valid_points:
            counted(point)
        return _SearchOutcome(
            point=point,
            evaluations=evaluations,
            converged=False,
            message=(
                "stopped early: a step reached numerically invalid noise settings"
                if valid_points[key]
                else "stopped at numerically invalid noise settings"
            ),
        )
    return _SearchOutcome(
        point=point,
        evaluations=evaluations,
        converged=bool(result.success),
        message=str(result.message),
    )
