from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import sqrt
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..reservoir_config import ReservoirConfig
from . import (
    _candidate,
    _diagnostics,
    _identifiability,
    _preparation,
    _proxy,
    _storage_noise,
)
from ._parameters import _base_parameters, _ParameterSpace
from ._types import (
    _PARAMETER_NAMES,
    ConfigEvaluationResult,
    NoiseEvaluationSettings,
    NoiseTuningError,
    NoiseTuningProgress,
    NoiseTuningResult,
    NoiseTuningSettings,
    ValidationWindow,
    _DiagnosticPlan,
    _Pass,
    _Prepared,
)

Array = np.ndarray

if TYPE_CHECKING:
    from typing import Protocol

    from ._optimization import _SearchOutcome

    class _Optimizer(Protocol):
        """The optional SciPy-backed search module."""

        def _local_search(
            self,
            objective: Callable[[Array], float],
            start: Array,
            max_evaluations: int,
        ) -> _SearchOutcome: ...


_CALIBRATION_COLUMNS = (
    "joint_nis",
    "storage_nis",
    "outflow_nis",
    "storage_nis_variance",
    "outflow_nis_variance",
    "storage_coverage_50",
    "storage_coverage_90",
    "outflow_coverage_50",
    "outflow_coverage_90",
    "storage_bias",
    "outflow_bias",
    "max_material_elapsed_lag_autocorrelation",
)
_WINDOW_COLUMNS = (
    "window",
    "start",
    "end",
    "storage_nlpd",
    "joint_nlpd",
    "joint_nis",
    "storage_nis",
    "outflow_nis",
    "scored_fraction",
    "storage_count",
    "joint_count",
)
# L-BFGS-B's default forward-difference step in the searches' unit-cube
# coordinates, and the slack ``_ParameterSpace.names_at_bounds`` allows.
_GRADIENT_STEP = 1e-8
_BOUND_SLACK = 1e-6
# Largest projected-gradient component at which a kept base counts as an
# optimum. L-BFGS-B has no single equivalent: it also stops when one step
# barely reduces the objective, and searches that stop that way typically
# leave a gradient near 1e-4, ten times its own 1e-5 gradient test.
_STATIONARITY_TOLERANCE = 1e-3
_PROXY_COLUMNS = (
    "proxy_aligned_count",
    "proxy_best_lag_seconds",
    "proxy_shape_correlation",
    "proxy_change_correlation",
    "proxy_check_passed",
)


def _hard_validity(
    candidate: _Pass,
    windows: Sequence[ValidationWindow],
    settings: NoiseEvaluationSettings,
) -> tuple[bool, list[str]]:
    """Apply the numerical checks shared by search and frozen evaluation."""

    reasons = list(candidate.reasons)
    for window in windows:
        row = candidate.window_rows.get(window.name, {})
        try:
            storage_count = int(row.get("storage_count", 0))
        except (TypeError, ValueError):
            storage_count = 0
        if storage_count < settings.min_scored_storage_observations:
            reasons.append(
                f"window {window.name!r} has {storage_count} scored storage "
                "observations; "
                f"at least {settings.min_scored_storage_observations} are required"
            )
        try:
            joint_loss = float(row.get("joint_nlpd", np.nan))
        except (TypeError, ValueError):
            joint_loss = np.nan
        if not np.isfinite(joint_loss):
            reasons.append(f"window {window.name!r} has no finite joint NLPD")
    unique_reasons = list(dict.fromkeys(reasons))
    return not unique_reasons, unique_reasons


class _ProgressReporter:
    """Send :class:`NoiseTuningProgress` updates to an optional callback."""

    def __init__(
        self,
        callback: Callable[[NoiseTuningProgress], None] | None,
        phase_count: int,
    ) -> None:
        self._callback = callback
        self._phase_count = phase_count
        self._started = perf_counter()
        self._phase = ""
        self._phase_number = 0
        self._limit = 0
        self._evaluations = 0
        self._best = np.inf
        self._proposable = True

    def start_phase(self, phase: str, limit: int, *, proposable: bool = True) -> None:
        """Begin a phase; passes in a non-proposable one leave the best alone."""

        self._phase, self._limit, self._evaluations = phase, limit, 0
        self._proposable = proposable
        self._phase_number += 1
        self._emit()

    def evaluated(self, score: float) -> None:
        self._evaluations += 1
        if self._proposable:
            self._best = min(self._best, score)
        self._emit()

    def _emit(self) -> None:
        if self._callback is None:
            return
        self._callback(
            NoiseTuningProgress(
                phase=self._phase,
                phase_number=self._phase_number,
                phase_count=self._phase_count,
                evaluations=self._evaluations,
                evaluation_limit=self._limit,
                best_objective=float(self._best),
                elapsed_seconds=perf_counter() - self._started,
            )
        )


class _Objective:
    """Weighted mean causal joint NLPD of a parameter set over the windows.

    This is the negative log-likelihood of the validation-window innovations
    per observed component, so minimizing it is maximum-likelihood
    estimation. Scores and total negative log-likelihoods are cached, so
    finite-difference steps and the identifiability check never refilter the
    same parameters. The full passes of the last few new points (enough for
    an L-BFGS-B iterate and its finite-difference probes) and of the best
    point since :meth:`start_search` are kept too, so a converged search's
    optimum needs no extra pass for its diagnostics. Passes returned by
    :meth:`evaluate` are kept for reuse, so searches that reach the same
    optimum share one pass. A parameter set that fails the hard validity
    checks scores ``inf``.
    """

    def __init__(
        self,
        prepared: _Prepared,
        windows: Sequence[ValidationWindow],
        settings: NoiseEvaluationSettings,
        plan: _DiagnosticPlan,
        progress: _ProgressReporter,
    ) -> None:
        self.prepared = prepared
        self.windows = tuple(windows)
        self.settings = settings
        self.plan = plan
        self.weights = _preparation._window_weights(windows)
        self.progress = progress
        self._scores: dict[tuple[float, ...], float] = {}
        self._totals: dict[tuple[float, ...], float] = {}
        # An iterate plus one forward-difference probe per term.
        self._recent: deque[tuple[tuple[float, ...], _Pass]] = deque(
            maxlen=len(_PARAMETER_NAMES) + 1
        )
        self._best: tuple[tuple[float, ...], _Pass] | None = None
        self._evaluated: dict[tuple[float, ...], _Pass] = {}

    def start_search(self) -> None:
        """Forget the best pass so far, so the next search keeps its own."""

        self._best = None

    def evaluate(self, parameters: Mapping[str, float]) -> _Pass:
        """Return the full diagnostics of ``parameters``, filtering if needed."""

        key = self._cached(parameters)
        if key not in self._evaluated:
            kept = dict(self._recent)
            if self._best is not None:
                kept[self._best[0]] = self._best[1]
            self._evaluated[key] = (
                kept[key] if key in kept else self._filter(parameters)
            )
        return self._evaluated[key]

    def _filter(self, parameters: Mapping[str, float]) -> _Pass:
        """Run one causal filtering pass."""

        result = _candidate._evaluate_candidate(
            self.prepared,
            q_inflow=parameters["q_inflow"],
            q_storage_override=parameters["q_storage"],
            q_outflow_override=parameters["q_outflow"],
            r_override=np.diag([parameters["r_storage"], parameters["r_outflow"]]),
            windows=self.windows,
            settings=self.settings,
            plan=self.plan,
        )
        self.progress.evaluated(self.score(result))
        return result

    def window_losses(self, candidate: _Pass) -> Array:
        return np.asarray(
            [
                candidate.window_rows[window.name].get("joint_nlpd", np.nan)
                for window in self.windows
            ],
            dtype=float,
        )

    def score(self, candidate: _Pass) -> float:
        valid, _ = _hard_validity(candidate, self.windows, self.settings)
        if not valid:
            return np.inf
        return float(np.dot(self.weights, self.window_losses(candidate)))

    def total_negative_log_likelihood(self, candidate: _Pass) -> float:
        """Sum the joint NLPD over every scored component, ignoring weights."""

        if not np.isfinite(self.score(candidate)):
            return np.inf
        return float(
            sum(
                float(row["joint_nlpd"]) * int(row["joint_count"])
                for row in (candidate.window_rows[w.name] for w in self.windows)
            )
        )

    def __call__(self, parameters: Mapping[str, float]) -> float:
        return self._scores[self._cached(parameters)]

    def total(self, parameters: Mapping[str, float]) -> float:
        """Return the cached total negative log-likelihood of ``parameters``."""

        return self._totals[self._cached(parameters)]

    def _cached(self, parameters: Mapping[str, float]) -> tuple[float, ...]:
        key = tuple(float(parameters[name]) for name in _PARAMETER_NAMES)
        if key not in self._scores:
            result = self._filter(parameters)
            self._scores[key] = self.score(result)
            self._totals[key] = self.total_negative_log_likelihood(result)
            self._recent.append((key, result))
            if self._best is None or self._scores[key] < self._scores[self._best[0]]:
                self._best = (key, result)
        return key


@dataclass(frozen=True)
class _Candidate:
    """A fully evaluated noise setting: the base configuration or an optimum."""

    name: str
    parameters: dict[str, float]
    result: _Pass
    search: _SearchOutcome | None = None  # None for the base configuration.


def _load_optimizer() -> _Optimizer:
    # Keep filtering and frozen evaluation usable without the optimizer stack.
    try:
        from . import _optimization
    except ModuleNotFoundError as error:
        if error.name != "scipy":
            raise
        raise ImportError(
            "Noise tuning requires optional dependencies. "
            "Install them with: pip install 'kalmanflow[tuning]'"
        ) from error
    return _optimization


def tune_inflow_noise(
    storage: pd.Series,
    discharge: pd.Series,
    base_config: ReservoirConfig,
    inflow_increment_sd_seeds: Sequence[float],
    validation_windows: Sequence[ValidationWindow],
    *,
    settings: NoiseEvaluationSettings | None = None,
    tuning_settings: NoiseTuningSettings | None = None,
    upstream_proxy: pd.Series | None = None,
    proposed_configuration_version: str | None = None,
    progress: Callable[[NoiseTuningProgress], None] | None = None,
) -> NoiseTuningResult:
    """Fit diagonal ``Q`` and ``R`` by maximizing the causal innovation likelihood.

    Each inflow increment seed (an hourly standard deviation) gives one
    starting point. The best ``local_searches`` starts are refined with
    bounded L-BFGS-B in log-parameter space. The valid optimum with the lowest
    objective is proposed, unless the base configuration scores lower, in
    which case the base terms are kept and a warning says so. Requires the
    optional ``kalmanflow[tuning]`` dependencies.
    Calibration, identifiability, and upstream-proxy checks are reported as
    warnings and never change the selection; the identifiability check is
    skipped when kept base terms are not a likelihood optimum. Proposals
    require independent validation before operational use.

    ``progress``, when given, receives a :class:`NoiseTuningProgress` update
    at the start of each phase and after every filtering pass. Exceptions it
    raises propagate, so raising one cancels the run.
    """

    optimizer = _load_optimizer()
    options = settings or NoiseEvaluationSettings()
    search = tuning_settings or NoiseTuningSettings()
    _validate_tuning_arguments(
        base_config, proposed_configuration_version, upstream_proxy, progress
    )
    windows = _preparation._validate_windows(validation_windows)
    if len(windows) < 3:
        raise NoiseTuningError("at least three validation windows are required")
    prepared = _preparation._prepare(storage, discharge, base_config)
    plan = _preparation._diagnostic_plan(prepared, windows, options)
    storage_noise = (
        _storage_noise._storage_noise_frame(
            prepared.timestamps, prepared.observations[:, 0], windows, plan.score_mask
        )
        if search.estimate_r_storage
        else pd.DataFrame()
    )
    r_storage_estimate = _storage_noise._pooled_estimate(storage_noise)
    space = _ParameterSpace.from_settings(
        base_config,
        search,
        r_storage_center=(
            r_storage_estimate
            if np.isfinite(r_storage_estimate) and r_storage_estimate > 0.0
            else None
        ),
    )
    starts = space.starting_points(inflow_increment_sd_seeds)
    # Screening, one phase per local search, then the optional identifiability check.
    phase_count = (
        1 + min(search.local_searches, len(starts)) + int(search.check_identifiability)
    )
    objective = _Objective(
        prepared, windows, options, plan, _ProgressReporter(progress, phase_count)
    )

    started = perf_counter()
    candidates = _search(optimizer, objective, space, starts, search)
    search_seconds = perf_counter() - started
    base, selected = candidates[0], _select(candidates, objective)

    started = perf_counter()
    identifiability, identifiability_warnings = (
        _check_identifiability(objective, space, selected)
        if search.check_identifiability
        else (pd.DataFrame(), [])
    )
    identifiability_seconds = perf_counter() - started

    summary = pd.DataFrame(
        [_candidate_row(candidate, objective, space) for candidate in candidates]
    )
    summary["selected"] = summary["candidate"] == selected.name
    proxy_frame = _proxy_frame(
        candidates, selected, prepared, upstream_proxy, search, plan
    )
    improvement, improvement_error = _improvement_over_base(objective, base, selected)
    warnings = [
        *(
            _improvement_warnings(improvement, improvement_error, options)
            if selected is not base
            else []
        ),
        *_selection_warnings(selected, space, len(windows)),
        *_kept_base_r_storage_warnings(selected, space, r_storage_estimate),
        *(
            f"calibration: {warning}"
            for warning in _diagnostics._calibration_warnings(
                selected.result.physical, options
            )
        ),
        *identifiability_warnings,
        *_storage_noise._storage_noise_warnings(storage_noise),
        *_proxy_warnings(proxy_frame),
    ]
    selected_objective = objective.score(selected.result)
    base_objective = objective.score(base.result)
    return NoiseTuningResult(
        selected_config=_proposed_config(
            base_config,
            selected.parameters,
            str(proposed_configuration_version),
            selection={
                "selected_candidate": selected.name,
                "selected_objective": selected_objective,
                "base_objective": base_objective,
                "improvement_standard_error": improvement_error,
                "r_storage_estimate": r_storage_estimate,
            },
        ),
        selected_parameters=selected.parameters,
        selected_objective=selected_objective,
        base_objective=base_objective,
        improvement_standard_error=improvement_error,
        candidate_summary=summary,
        window_diagnostics=_window_frame(
            (base,) if selected is base else (base, selected), windows
        ),
        identifiability=identifiability,
        storage_noise=storage_noise,
        proxy_diagnostics=proxy_frame,
        warnings=tuple(dict.fromkeys(warnings)),
        timing_seconds={
            "search_seconds": search_seconds,
            "identifiability_seconds": identifiability_seconds,
        },
    )


def _validate_tuning_arguments(
    base_config: object,
    proposed_configuration_version: object,
    upstream_proxy: object,
    progress: object,
) -> None:
    if not isinstance(base_config, ReservoirConfig):
        raise TypeError("base_config must be a ReservoirConfig")
    version = (
        ""
        if proposed_configuration_version is None
        else str(proposed_configuration_version)
    )
    if not version.strip():
        raise ValueError("proposed_configuration_version is required")
    if version == base_config.configuration_version:
        raise ValueError("proposed_configuration_version must be new")
    if upstream_proxy is not None:
        _proxy._validate_proxy(upstream_proxy)
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable or None")


def _search(
    optimizer: _Optimizer,
    objective: _Objective,
    space: _ParameterSpace,
    starts: Sequence[Array],
    search: NoiseTuningSettings,
) -> list[_Candidate]:
    """Screen every start, refine the best ones, and return base plus optima."""

    def unit_objective(point: Array) -> float:
        return objective(space.decode(point))

    # Screening scores every start, then the base configuration.
    objective.progress.start_phase("screening", len(starts) + 1)
    ranked_starts = sorted(starts, key=unit_objective)
    candidates = [_Candidate("base", dict(space.base), objective.evaluate(space.base))]
    for number, start in enumerate(ranked_starts[: search.local_searches], start=1):
        # One spare pass in case the optimum's diagnostics were not kept.
        objective.progress.start_phase(
            f"search-{number}", search.max_evaluations_per_search + 1
        )
        objective.start_search()
        outcome = optimizer._local_search(
            unit_objective, start, search.max_evaluations_per_search
        )
        parameters = space.decode(outcome.point)
        candidates.append(
            _Candidate(
                f"search-{number}",
                parameters,
                objective.evaluate(parameters),
                outcome,
            )
        )
    return candidates


def _select(candidates: Sequence[_Candidate], objective: _Objective) -> _Candidate:
    """Return the valid candidate with the lowest objective.

    The base configuration competes with the local optima, so a search that
    stops early at worse settings never replaces it. A tie keeps the optimum.
    """

    valid = [
        candidate
        for candidate in candidates
        if np.isfinite(objective.score(candidate.result))
    ]
    if not valid:
        raise NoiseTuningError(
            "neither the base configuration nor any local search reached noise "
            "settings that pass the hard validity checks"
        )
    return min(
        valid,
        key=lambda candidate: (
            objective.score(candidate.result),
            candidate.search is None,
        ),
    )


def _check_identifiability(
    objective: _Objective, space: _ParameterSpace, selected: _Candidate
) -> tuple[pd.DataFrame, list[str]]:
    """Report curvature at the selected terms if they are a likelihood optimum.

    A local search's optimum is taken as one. A kept base is checked first,
    because curvature away from a stationary point says nothing about
    identifiability.
    """

    at_bounds = space.names_at_bounds(selected.parameters)
    free = [name for name in _PARAMETER_NAMES if name not in at_bounds]
    if not free:
        return pd.DataFrame(), []
    is_base = selected.search is None
    if is_base and not _inside_search_box(space, selected.parameters):
        return pd.DataFrame(), [
            "identifiability was not checked because the kept base terms lie "
            "outside the search bounds"
        ]
    # A central-difference Hessian over n terms needs 2n² points plus the
    # center; checking a kept base adds one gradient probe per tuned term and
    # possibly a center.
    objective.progress.start_phase(
        "identifiability",
        2 * len(free) ** 2 + 1 + (len(_PARAMETER_NAMES) + 1 if is_base else 0),
        proposable=False,
    )
    if is_base:
        gap, toward_bound = _stationarity(objective, space, selected)
        if gap > _STATIONARITY_TOLERANCE:
            return pd.DataFrame(), [
                "identifiability was not checked because the kept base terms are "
                f"not a likelihood optimum (projected gradient {gap:.3g}, "
                f"tolerance {_STATIONARITY_TOLERANCE:g})"
            ]
        # A term still falling toward a nearby bound is treated as on it.
        free = [name for name in free if name not in toward_bound]
        if not free:
            return pd.DataFrame(), []
    hessian = _identifiability._log_space_hessian(
        objective.total, selected.parameters, free
    )
    return _identifiability._identifiability_report(hessian, free)


def _inside_search_box(space: _ParameterSpace, parameters: Mapping[str, float]) -> bool:
    point = space.encode(parameters)
    return bool(np.all(np.abs(point - np.clip(point, 0.0, 1.0)) <= _BOUND_SLACK))


def _stationarity(
    objective: _Objective, space: _ParameterSpace, candidate: _Candidate
) -> tuple[float, tuple[str, ...]]:
    """Return the largest projected-gradient component and terms facing a bound.

    The gradient is taken as the local searches see it: by forward
    differences in their unit-cube coordinates, stepping backward from an
    upper bound, and projected onto the box as L-BFGS-B projects it, which
    caps a component pointing at a bound by the distance to it. Those terms
    are returned, because their likelihood keeps falling toward the bound.
    The center is the candidate's cached score unless clipping into the box
    moved it, so this costs one filtering pass per tuned term. A probe that
    fails the validity checks makes the largest component infinite.
    """

    encoded = space.encode(candidate.parameters)
    point = np.clip(encoded, 0.0, 1.0)
    center = (
        objective(candidate.parameters)
        if np.array_equal(point, encoded)
        else objective(space.decode(point))
    )
    gradient = np.empty(len(point))
    for axis, value in enumerate(point):
        step = _GRADIENT_STEP if value + _GRADIENT_STEP <= 1.0 else -_GRADIENT_STEP
        probe = point.copy()
        probe[axis] += step
        gradient[axis] = (objective(space.decode(probe)) - center) / step
    if not np.isfinite(gradient).all():
        return np.inf, ()
    projected = np.where(
        gradient < 0.0, np.maximum(point - 1.0, gradient), np.minimum(point, gradient)
    )
    toward_bound = tuple(
        name
        for name, value, raw in zip(_PARAMETER_NAMES, projected, gradient, strict=True)
        if value != raw
    )
    return float(np.max(np.abs(projected))), toward_bound


def _candidate_row(
    candidate: _Candidate, objective: _Objective, space: _ParameterSpace
) -> dict[str, Any]:
    valid, reasons = _hard_validity(
        candidate.result, objective.windows, objective.settings
    )
    losses = objective.window_losses(candidate.result)
    calibration = _diagnostics._calibration_warnings(
        candidate.result.physical, objective.settings
    )
    search = candidate.search
    return {
        "candidate": candidate.name,
        **candidate.parameters,
        "inflow_increment_sd": sqrt(candidate.parameters["q_inflow"] * 3600.0),
        "objective": objective.score(candidate.result),
        "window_standard_error": (
            _diagnostics._weighted_standard_error(losses, objective.weights)
            if valid
            else np.nan
        ),
        "eligible": valid,
        "rejection_reasons": "; ".join(reasons),
        "calibrated": valid and not calibration,
        "at_bounds": (
            ", ".join(space.names_at_bounds(candidate.parameters)) if search else ""
        ),
        "evaluations": search.evaluations if search else 1,
        "converged": search.converged if search else True,
        "search_message": search.message if search else "",
        **{
            column: candidate.result.physical.get(column, np.nan)
            for column in _CALIBRATION_COLUMNS
        },
    }


def _improvement_over_base(
    objective: _Objective, base: _Candidate, selected: _Candidate
) -> tuple[float, float]:
    """Return the weighted per-window NLPD gain over base and its paired SE.

    A base that fails the hard validity checks has no comparable score, even
    when its per-window losses are finite, so the gain is unknown.
    """

    if not np.isfinite(objective.score(base.result)):
        return np.nan, np.nan
    differences = objective.window_losses(base.result) - objective.window_losses(
        selected.result
    )
    if not np.isfinite(differences).all():
        return np.nan, np.nan
    improvement = float(np.dot(objective.weights, differences))
    error = _diagnostics._paired_standard_error(
        differences, objective.weights, objective.settings
    )
    return improvement, error


def _improvement_warnings(
    improvement: float, error: float, settings: NoiseEvaluationSettings
) -> list[str]:
    if not np.isfinite(improvement):
        return ["the base configuration could not be scored; improvement is unknown"]
    if improvement > max(error, settings.practical_equivalence_tolerance):
        return []
    return [
        "the selected configuration is not clearly better than the base "
        f"configuration (improvement {improvement:.4g} ± {error:.4g} nats per "
        "observed component)"
    ]


def _selection_warnings(
    selected: _Candidate, space: _ParameterSpace, window_count: int
) -> list[str]:
    warnings = []
    if selected.search is None:
        warnings.append(
            "no local search scored better than the base configuration, so the "
            "proposal keeps the base noise terms"
        )
    else:
        if not selected.search.converged:
            warnings.append(
                "the selected local search did not converge: "
                f"{selected.search.message}"
            )
        capped = space.names_at_base_caps(selected.parameters)
        at_bounds = [
            name
            for name in space.names_at_bounds(selected.parameters)
            if name not in capped
        ]
        if at_bounds:
            warnings.append(
                f"selected {', '.join(at_bounds)} at the edge of the search "
                "bounds; the likelihood optimum may lie outside them"
            )
    if window_count < 5:
        warnings.append(
            "fewer than five validation windows are available; uncertainty is weak"
        )
    return warnings


def _kept_base_r_storage_warnings(
    selected: _Candidate, space: _ParameterSpace, r_storage_estimate: float
) -> list[str]:
    """Warn when a kept base contradicts the storage-noise estimate.

    The base competes without being held to the estimate-centred
    ``r_storage`` range that bounds every search.
    """

    if selected.search is not None or not (
        np.isfinite(r_storage_estimate) and r_storage_estimate > 0.0
    ):
        return []
    axis = _PARAMETER_NAMES.index("r_storage")
    low, high = space.lows[axis], space.highs[axis]
    value = selected.parameters["r_storage"]
    if low <= value <= high:
        return []
    return [
        f"the kept base r_storage of {value:.4g} is outside {low:.4g} to "
        f"{high:.4g}, the range searched around the storage-noise estimate of "
        f"{r_storage_estimate:.4g}"
    ]


def _window_frame(
    candidates: Sequence[_Candidate], windows: Sequence[ValidationWindow]
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "candidate": candidate.name,
                **{
                    column: candidate.result.window_rows[window.name].get(column)
                    for column in _WINDOW_COLUMNS
                },
            }
            for candidate in candidates
            for window in windows
        ]
    )


def _proxy_frame(
    candidates: Sequence[_Candidate],
    selected: _Candidate,
    prepared: _Prepared,
    upstream_proxy: pd.Series | None,
    search: NoiseTuningSettings,
    plan: _DiagnosticPlan,
) -> pd.DataFrame:
    if upstream_proxy is None:
        return pd.DataFrame()
    rows = []
    for candidate in candidates:
        metrics = _proxy._proxy_metrics(
            candidate.result.filter_result, prepared, upstream_proxy, search, plan
        )
        rows.append(
            {
                "candidate": candidate.name,
                **{column: metrics[column] for column in _PROXY_COLUMNS},
                "selected": candidate is selected,
            }
        )
    return pd.DataFrame(rows)


def _proxy_warnings(proxy_frame: pd.DataFrame) -> list[str]:
    if proxy_frame.empty:
        return []
    if proxy_frame.loc[proxy_frame["selected"], "proxy_check_passed"].iloc[0]:
        return []
    return ["the selected configuration fails the upstream-proxy shape/timing check"]


def _proposed_config(
    base: ReservoirConfig,
    selected: Mapping[str, float],
    proposed_configuration_version: str,
    *,
    selection: Mapping[str, object],
) -> ReservoirConfig:
    q = np.asarray(base.q, dtype=float).copy()
    r = np.asarray(base.r, dtype=float).copy()
    q[0, 0], q[1, 1], q[2, 2] = (
        selected["q_storage"],
        selected["q_inflow"],
        selected["q_outflow"],
    )
    r[0, 0], r[1, 1] = selected["r_storage"], selected["r_outflow"]
    metadata = dict(base.metadata)
    # A kept base was not tuned, so it keeps its own calibration method.
    tuned = selection["selected_candidate"] != "base"
    if tuned:
        metadata["calibration_method"] = "causal-innovation-maximum-likelihood"
    metadata.update(
        {
            "tuned_parameters": list(_PARAMETER_NAMES) if tuned else [],
            "selected_parameters": dict(selected),
            "selection": dict(selection),
        }
    )
    return ReservoirConfig(
        reservoir_id=base.reservoir_id,
        reservoir_name=base.reservoir_name,
        q=q,
        r=r,
        p0=np.asarray(base.p0).copy(),
        smoothing_lag=base.smoothing_lag,
        model_version=base.model_version,
        configuration_version=proposed_configuration_version,
        metadata=metadata,
        unit_system=base.unit_system,
    )


def evaluate_configuration(
    storage: pd.Series,
    discharge: pd.Series,
    config: ReservoirConfig,
    *,
    evaluation_window: ValidationWindow | None = None,
    settings: NoiseEvaluationSettings | None = None,
) -> ConfigEvaluationResult:
    """Evaluate one frozen configuration on an independent validation period.

    This is an assessment operation only: it does not search or modify the
    supplied configuration and is suitable for held-out post-search checks.
    """

    options = settings or NoiseEvaluationSettings()
    if not isinstance(config, ReservoirConfig):
        raise TypeError("config must be a ReservoirConfig")
    prepared = _preparation._prepare(storage, discharge, config)
    if evaluation_window is None:
        evaluation_window = ValidationWindow(
            "evaluation",
            prepared.index[0],
            prepared.index[-1] + pd.Timedelta(nanoseconds=1),
        )
    windows = _preparation._validate_windows((evaluation_window,))
    terms = _base_parameters(config)
    candidate = _candidate._evaluate_candidate(
        prepared,
        q_inflow=terms["q_inflow"],
        windows=windows,
        settings=options,
        plan=_preparation._diagnostic_plan(prepared, windows, options),
    )
    eligible, validity_reasons = _hard_validity(candidate, windows, options)
    calibration_warnings = _diagnostics._calibration_warnings(
        candidate.physical, options
    )
    window_frame = pd.DataFrame(
        [
            {
                "window": window.name,
                "start": window.start,
                "end": window.end,
                **candidate.window_rows[window.name],
            }
            for window in windows
        ]
    )
    summary = pd.DataFrame(
        [
            {
                **terms,
                "eligible": eligible,
                "calibrated": eligible and not calibration_warnings,
                "rejection_reasons": "; ".join(validity_reasons),
                **candidate.physical,
            }
        ]
    )
    return ConfigEvaluationResult(
        config=config,
        candidate_summary=summary,
        window_diagnostics=window_frame,
        warnings=tuple(dict.fromkeys((*validity_reasons, *calibration_warnings))),
    )


__all__ = [
    "ConfigEvaluationResult",
    "NoiseEvaluationSettings",
    "NoiseTuningError",
    "NoiseTuningProgress",
    "NoiseTuningResult",
    "NoiseTuningSettings",
    "ValidationWindow",
    "evaluate_configuration",
    "tune_inflow_noise",
]
