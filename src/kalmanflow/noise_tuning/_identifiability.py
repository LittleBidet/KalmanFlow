"""Local identifiability of the tuned noise terms at the selected optimum.

A flat or ridge-shaped objective means the data cannot separate some noise
terms, for example storage process noise from inflow process noise. The
curvature of the total negative log-likelihood in log-parameter space, and
the correlations implied by its inverse, make such trade-offs visible. Terms
held at a search bound are excluded: the optimum is not stationary in their
direction, so curvature there says nothing about identifiability.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations

import numpy as np
import pandas as pd

Array = np.ndarray
Objective = Callable[[Mapping[str, float]], float]

_LOG_STEP = 0.05
_STRONG_CORRELATION = 0.95
# A log standard error of one means the value is uncertain by a factor of e.
_MAX_LOG_STANDARD_ERROR = 1.0


def _log_space_hessian(
    objective: Objective, parameters: Mapping[str, float], names: Sequence[str]
) -> tuple[Array, bool]:
    """Return the central-difference Hessian with respect to the log of ``names``.

    The flag says whether any probe that passed the validity checks scored
    below the center.
    """

    center = np.log([parameters[name] for name in names])
    size = len(names)
    step = _LOG_STEP
    scores: list[float] = []

    def value(offset: Array) -> float:
        moved = dict(parameters)
        moved.update(zip(names, np.exp(center + offset), strict=True))
        score = objective(moved)
        scores.append(score)
        return score

    def unit(axis: int) -> Array:
        vector = np.zeros(size)
        vector[axis] = step
        return vector

    middle = value(np.zeros(size))
    hessian = np.empty((size, size))
    for i in range(size):
        hessian[i, i] = (value(unit(i)) - 2.0 * middle + value(-unit(i))) / step**2
    for i, j in combinations(range(size), 2):
        cross = (
            value(unit(i) + unit(j))
            - value(unit(i) - unit(j))
            - value(-unit(i) + unit(j))
            + value(-unit(i) - unit(j))
        ) / (4.0 * step**2)
        hessian[i, j] = hessian[j, i] = cross
    better_nearby = any(np.isfinite(score) and score < middle for score in scores)
    return hessian, better_nearby


def _convex_where_measured(information: Array) -> bool:
    """Return whether every fully measured principal submatrix is positive definite.

    Non-finite entries come from failed probes. Any principal submatrix made
    only of measured entries that is not positive definite still proves the
    point is not a strict minimum. With four or more terms, a non-chordal
    pattern of failed probes can hide measured entries that admit no
    positive-definite completion; this check does not detect that.
    """

    size = len(information)
    return all(
        float(np.min(np.linalg.eigvalsh(block))) > 0.0
        for count in range(1, size + 1)
        for subset in combinations(range(size), count)
        if np.isfinite(block := information[np.ix_(subset, subset)]).all()
    )


def _confound_warnings(names: Sequence[str], correlation: Array) -> list[str]:
    """Name each pair whose correlation exceeds the strong-confounding threshold."""

    return [
        f"{names[i]} and {names[j]} are strongly confounded "
        f"(correlation {correlation[i, j]:+.2f})"
        for i, j in combinations(range(len(names)), 2)
        if abs(correlation[i, j]) > _STRONG_CORRELATION
    ]


def _identifiability_report(
    hessian: Array, names: Sequence[str], *, better_nearby: bool = False
) -> tuple[pd.DataFrame, list[str]]:
    """Summarize how well the data pin down each log noise term.

    ``hessian`` is taken of the total negative log-likelihood over every
    scored component, not of the window-weighted objective, so it is the
    observed Fisher information of the log parameters whatever the window
    sizes and weights. Its inverse gives approximate standard errors and
    correlations. They assume a correct Gaussian model; heavy-tailed
    innovations make them optimistic. ``better_nearby`` says whether a valid
    probe scored below the center; it is reported only when another probe
    failed, since otherwise the curvature itself describes the point.
    """

    names = list(names)
    information = np.asarray(hessian, dtype=float)
    frame = pd.DataFrame(np.nan, index=names, columns=["curvature", *names])
    frame.index.name = "parameter"
    frame["curvature"] = np.diag(hessian)
    warnings = []
    positive_definite = np.isfinite(information).all() and (
        float(np.min(np.linalg.eigvalsh(information))) > 0.0
    )
    if positive_definite:
        covariance = np.linalg.inv(information)
        log_standard_error = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(log_standard_error, log_standard_error)
        frame[names] = correlation
        warnings += _confound_warnings(names, correlation)
    else:
        # Without a positive-definite information matrix only each term's own
        # curvature is usable, and correlations are unavailable. A non-finite
        # entry comes from a probe that failed the validity checks, so it says
        # nothing about convexity or about how well the term is identified.
        diagonal = np.diag(information)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_standard_error = np.where(
                ~np.isfinite(diagonal),
                np.nan,
                np.where(diagonal > 0.0, 1.0 / np.sqrt(diagonal), np.inf),
            )
        reason = (
            f"a step of {_LOG_STEP:g} in log space reached noise settings that "
            "fail the validity checks"
        )
        unknown = [
            name
            for name, curvature in zip(names, diagonal, strict=True)
            if not np.isfinite(curvature)
        ]
        if unknown:
            warnings.append(f"{', '.join(unknown)} could not be checked: {reason}")
        # A pair with an unmeasured term is already covered by that term.
        warnings += [
            f"the correlation of {names[i]} and {names[j]} could not be checked: "
            f"{reason}"
            for i, j in combinations(range(len(names)), 2)
            if np.isfinite(diagonal[i])
            and np.isfinite(diagonal[j])
            and not np.isfinite(information[i, j])
        ]
        # Each pair with a measured, positive-definite 2x2 block still shows a
        # confound, holding the other terms fixed.
        positive = np.isfinite(diagonal) & (diagonal > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            pairwise = -information / np.sqrt(np.outer(diagonal, diagonal))
        usable = np.outer(positive, positive) & (np.abs(pairwise) < 1.0)
        warnings += _confound_warnings(names, np.where(usable, pairwise, np.nan))
        if better_nearby and not np.isfinite(information).all():
            warnings.append(
                f"a valid setting a step of {_LOG_STEP:g} away in log space scores "
                "better than the selected point, so it is not a likelihood optimum"
            )
        if not _convex_where_measured(information):
            warnings.append(
                "the objective is not strictly convex at the selected optimum, "
                "so parameter correlations are unavailable"
            )
        if not np.isfinite(information).all():
            warnings.append(
                "parameter correlations are unavailable because some curvature "
                "could not be measured"
            )
    frame.insert(1, "log_standard_error", log_standard_error)
    poorly_identified = [
        name
        for name, error in zip(names, log_standard_error, strict=True)
        if not np.isnan(error) and not error <= _MAX_LOG_STANDARD_ERROR
    ]
    if poorly_identified:
        warnings.insert(
            0,
            f"{', '.join(poorly_identified)} are poorly identified by these data "
            "(each is uncertain by more than a factor of e)",
        )
    return frame, warnings
