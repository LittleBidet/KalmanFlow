from __future__ import annotations

import builtins
import sys
from collections.abc import Iterator
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from kalmanflow import (
    NoiseEvaluationSettings,
    NoiseTuningError,
    NoiseTuningSettings,
    ReservoirConfig,
    UnitSystem,
    ValidationWindow,
    evaluate_configuration,
    tune_inflow_noise,
)
from kalmanflow.noise_tuning import _candidate, _optimization, _types, _workflows


def _config() -> ReservoirConfig:
    return ReservoirConfig(
        reservoir_id="workflow-coverage",
        reservoir_name="Workflow coverage",
        q=np.diag([0.002, 1.0, 0.02]),
        r=np.diag([0.25, 4.0]),
        p0=np.diag([10.0, 20.0, 30.0]),
        smoothing_lag=timedelta(hours=1),
        model_version="model-v1",
        configuration_version="config-v1",
        unit_system=UnitSystem.us_customary(),
    )


def _inputs(count: int = 30) -> tuple[pd.Series, pd.Series]:
    index = pd.date_range("2025-01-01", periods=count, freq="h", tz="UTC")
    return (
        pd.Series(100.0 + np.arange(count), index=index),
        pd.Series(4.0, index=index),
    )


def _windows(index: pd.DatetimeIndex, count: int = 3) -> tuple[ValidationWindow, ...]:
    width = (len(index) - 2) // count
    return tuple(
        ValidationWindow(
            f"window-{i}",
            index[2 + i * width],
            (
                index[2 + (i + 1) * width]
                if i + 1 < count
                else index[-1] + pd.Timedelta(hours=1)
            ),
        )
        for i in range(count)
    )


def _tune_kwargs(
    count: int = 30,
    *,
    window_count: int = 3,
    search: NoiseTuningSettings | None = None,
) -> dict[str, object]:
    storage, discharge = _inputs(count)
    return {
        "storage": storage,
        "discharge": discharge,
        "base_config": _config(),
        "inflow_increment_sd_seeds": [2.0, 5.0, 10.0],
        "validation_windows": _windows(storage.index, window_count),
        "settings": NoiseEvaluationSettings(
            warmup=timedelta(0), min_scored_storage_observations=2
        ),
        "tuning_settings": search or NoiseTuningSettings(max_evaluations_per_search=10),
        "proposed_configuration_version": "config-v2",
    }


def test_hard_validity_tolerates_malformed_window_rows() -> None:
    candidate = SimpleNamespace(
        reasons=["duplicate"],
        window_rows={"one": {"storage_count": "bad", "joint_nlpd": "bad"}},
    )
    valid, reasons = _workflows._hard_validity(
        candidate,
        (
            ValidationWindow(
                "one",
                pd.Timestamp("2025-01-01", tz="UTC"),
                pd.Timestamp("2025-01-02", tz="UTC"),
            ),
        ),
        NoiseEvaluationSettings(min_scored_storage_observations=2),
    )
    assert valid is False
    assert reasons.count("duplicate") == 1
    assert any("scored storage observations" in reason for reason in reasons)
    assert any("no finite joint NLPD" in reason for reason in reasons)


@pytest.mark.parametrize(
    ("override", "error", "message"),
    [
        ({"base_config": object()}, TypeError, "base_config"),
        ({"proposed_configuration_version": None}, ValueError, "required"),
        ({"proposed_configuration_version": "  "}, ValueError, "required"),
        ({"proposed_configuration_version": "config-v1"}, ValueError, "must be new"),
        ({"upstream_proxy": object()}, TypeError, "pandas Series"),
        ({"progress": 42}, TypeError, "progress must be callable"),
    ],
)
def test_tuner_validates_public_arguments(
    override: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        tune_inflow_noise(**{**_tune_kwargs(), **override})  # type: ignore[arg-type]


def test_tuner_requires_three_validation_windows() -> None:
    kwargs = _tune_kwargs()
    windows = kwargs["validation_windows"]
    with pytest.raises(NoiseTuningError, match="at least three"):
        tune_inflow_noise(**{**kwargs, "validation_windows": windows[:2]})  # type: ignore[arg-type,index]


def _record_filtering(monkeypatch: pytest.MonkeyPatch) -> list[tuple[float, ...]]:
    """Record the noise terms of every causal filtering pass."""

    real_evaluate = _candidate._evaluate_candidate
    filtered: list[tuple[float, ...]] = []

    def recording_evaluate(prepared, **options):
        filtered.append(
            (
                options["q_storage_override"],
                options["q_inflow"],
                options["q_outflow_override"],
                *np.diag(options["r_override"]),
            )
        )
        return real_evaluate(prepared, **options)

    monkeypatch.setattr(_candidate, "_evaluate_candidate", recording_evaluate)
    return filtered


@pytest.mark.parametrize("keep_base", [False, True])
def test_tuner_filters_each_parameter_set_once(
    monkeypatch: pytest.MonkeyPatch, keep_base: bool
) -> None:
    filtered = _record_filtering(monkeypatch)
    if keep_base:
        real_search = _optimization._local_search

        def worse_than_base(
            objective, start: np.ndarray, max_evaluations: int
        ) -> _optimization._SearchOutcome:
            # The search really runs, then ends on a point worse than the base.
            outcome = real_search(objective, start, max_evaluations)
            point = outcome.point.copy()
            point[2] = 1.0
            objective(point)
            return _optimization._SearchOutcome(point, outcome.evaluations, True, "")

        monkeypatch.setattr(_optimization, "_local_search", worse_than_base)
    result = tune_inflow_noise(**_tune_kwargs())  # type: ignore[arg-type]
    selected = result.candidate_summary.query("selected")["candidate"].item()
    assert (selected == "base") is keep_base
    # This base is far from an optimum, so its stationarity probes run but
    # its curvature is not reported.
    assert result.identifiability.empty is keep_base
    skipped = any("not a likelihood optimum" in w for w in result.warnings)
    assert skipped is keep_base
    assert len(filtered) == len(set(filtered))


def test_converged_searches_reuse_the_optimum_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # After its last iterate L-BFGS-B evaluates finite-difference probes, one
    # of which can score a hair below the optimum it returns.
    filtered = _record_filtering(monkeypatch)
    tuning = NoiseTuningSettings(max_evaluations_per_search=200)
    result = tune_inflow_noise(**_tune_kwargs(search=tuning))  # type: ignore[arg-type]
    searches = result.candidate_summary.query("candidate != 'base'")
    assert searches["converged"].all()
    assert len(filtered) == len(set(filtered))


def test_tuner_refilters_an_optimum_that_is_neither_latest_nor_best(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    filtered = _record_filtering(monkeypatch)
    returned: list[tuple[float, ...]] = []

    def return_an_earlier_point(
        objective, start: np.ndarray, max_evaluations: int
    ) -> _optimization._SearchOutcome:
        worse, better = start.copy(), start.copy()
        worse[2], better[2] = 1.0, 0.0
        assert objective(better) < objective(worse)
        returned.append(filtered[-1])
        # Enough later points to push the returned one out of the kept passes.
        for step in range(1, len(_types._PARAMETER_NAMES) + 2):
            objective(np.clip(better + 0.01 * step, 0.0, 1.0))
        return _optimization._SearchOutcome(worse, 8, True, "")

    monkeypatch.setattr(_optimization, "_local_search", return_an_earlier_point)
    tuning = NoiseTuningSettings(max_evaluations_per_search=10, local_searches=1)
    result = tune_inflow_noise(**_tune_kwargs(search=tuning))  # type: ignore[arg-type]
    assert filtered.count(returned[0]) == 2
    row = result.candidate_summary.set_index("candidate").loc["search-1"]
    assert tuple(row[list(_types._PARAMETER_NAMES)]) == pytest.approx(returned[0])


def test_tuner_warns_when_selected_search_did_not_converge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stalled_search(
        objective: object, start: np.ndarray, max_evaluations: int
    ) -> _optimization._SearchOutcome:
        return _optimization._SearchOutcome(start, 1, False, "budget exhausted")

    monkeypatch.setattr(_optimization, "_local_search", stalled_search)
    result = tune_inflow_noise(**_tune_kwargs())  # type: ignore[arg-type]
    assert any("did not converge: budget exhausted" in w for w in result.warnings)


def test_tuner_warns_when_selection_sits_on_a_search_bound() -> None:
    search = NoiseTuningSettings(
        r_outflow_multiplier_bounds=(10.0, 20.0), max_evaluations_per_search=10
    )
    result = tune_inflow_noise(**_tune_kwargs(search=search))  # type: ignore[arg-type]
    selected = result.candidate_summary.query("selected").iloc[0]
    assert "r_outflow" in selected["at_bounds"]
    assert any("edge of the search bounds" in w for w in result.warnings)
    assert "r_outflow" not in result.identifiability.index


@pytest.mark.parametrize(
    ("q_outflow_coordinate", "warned"), [(0.0, "q_outflow"), (0.4, None)]
)
def test_bound_warning_leaves_out_terms_held_at_their_base_value(
    monkeypatch: pytest.MonkeyPatch, q_outflow_coordinate: float, warned: str | None
) -> None:
    # Starts hold q_storage and r_storage at their base values, which the
    # default (0.5, 1.0) bounds make deliberate caps.
    def search_from_start(
        objective: object, start: np.ndarray, max_evaluations: int
    ) -> _optimization._SearchOutcome:
        point = start.copy()
        point[2] = q_outflow_coordinate
        return _optimization._SearchOutcome(point, 1, True, "stub")

    monkeypatch.setattr(_optimization, "_local_search", search_from_start)
    result = tune_inflow_noise(**_tune_kwargs())  # type: ignore[arg-type]
    selected = result.candidate_summary.query("selected").iloc[0]
    assert selected["candidate"] != "base"
    assert "q_storage" in selected["at_bounds"]
    assert "r_storage" in selected["at_bounds"]
    bound_warnings = [w for w in result.warnings if "edge of the search" in w]
    if warned is None:
        assert bound_warnings == []
    else:
        assert bound_warnings == [
            f"selected {warned} at the edge of the search bounds; the likelihood "
            "optimum may lie outside them"
        ]


def test_identifiability_is_skipped_when_every_term_is_at_a_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def search_to_corner(
        objective: object, start: np.ndarray, max_evaluations: int
    ) -> _optimization._SearchOutcome:
        # The lower corner beats the base here, so it is selected.
        return _optimization._SearchOutcome(np.zeros(5), 1, True, "corner")

    monkeypatch.setattr(_optimization, "_local_search", search_to_corner)
    result = tune_inflow_noise(**_tune_kwargs())  # type: ignore[arg-type]
    assert result.candidate_summary.query("selected")["candidate"].item() == (
        "search-1"
    )
    assert result.identifiability.empty
    assert not any("identified" in warning for warning in result.warnings)


def _keep_the_base(monkeypatch: pytest.MonkeyPatch) -> None:
    def search_to_upper_corner(
        objective: object, start: np.ndarray, max_evaluations: int
    ) -> _optimization._SearchOutcome:
        # The upper corner scores worse than the base here.
        return _optimization._SearchOutcome(np.ones(5), 1, False, "corner")

    monkeypatch.setattr(_optimization, "_local_search", search_to_upper_corner)


@pytest.mark.parametrize("above_tolerance", [False, True])
def test_kept_base_is_checked_up_to_the_stationarity_tolerance(
    monkeypatch: pytest.MonkeyPatch, above_tolerance: bool
) -> None:
    _keep_the_base(monkeypatch)
    tolerance = _workflows._STATIONARITY_TOLERANCE
    gap = np.nextafter(tolerance, np.inf) if above_tolerance else tolerance
    monkeypatch.setattr(_workflows, "_stationarity", lambda *_: (gap, ()))
    result = tune_inflow_noise(**_tune_kwargs())  # type: ignore[arg-type]
    assert result.candidate_summary.query("selected")["candidate"].item() == "base"
    assert result.identifiability.empty is above_tolerance
    skipped = [w for w in result.warnings if "not a likelihood optimum" in w]
    assert len(skipped) == int(above_tolerance)


@pytest.mark.parametrize(
    "toward_bound", [("q_inflow",), ("q_inflow", "q_outflow", "r_outflow")]
)
def test_kept_base_terms_falling_toward_a_bound_are_not_reported(
    monkeypatch: pytest.MonkeyPatch, toward_bound: tuple[str, ...]
) -> None:
    # q_storage and r_storage sit on their bounds; the other three are free.
    _keep_the_base(monkeypatch)
    monkeypatch.setattr(_workflows, "_stationarity", lambda *_: (4e-4, toward_bound))
    result = tune_inflow_noise(**_tune_kwargs())  # type: ignore[arg-type]
    reported = set(result.identifiability.index)
    assert reported == {"q_inflow", "q_outflow", "r_outflow"} - set(toward_bound)
    assert not any("not checked" in w for w in result.warnings)


class _LinearObjective:
    """An objective linear in the searches' unit-cube coordinates.

    Like the real one, it scores the base at its own unclipped coordinates.
    """

    def __init__(self, space: Any, slopes: np.ndarray, *, fail: bool = False) -> None:
        self.space, self.slopes, self.fail = space, slopes, fail

    def __call__(self, parameters: dict[str, float]) -> float:
        # A failing objective scores every probe as invalid; the base itself
        # was already scored when it was kept.
        point = self.space.encode(parameters)
        if self.fail and parameters != self.space.base:
            return np.inf
        return float(self.slopes @ point)


def _space_with_base_r_storage_at(coordinate: float) -> Any:
    from kalmanflow.noise_tuning._parameters import _ParameterSpace

    # With factor 2 the r_storage box is [center / 2, 2 * center].
    center = 0.5 * 4.0 ** (-coordinate)
    space = _ParameterSpace.from_settings(
        _config(), NoiseTuningSettings(), r_storage_center=center
    )
    assert space.encode(space.base)[3] == pytest.approx(coordinate, abs=1e-12)
    return space


def _stationarity(objective: _LinearObjective) -> tuple[float, tuple[str, ...]]:
    space = objective.space
    base = _workflows._Candidate("base", dict(space.base), None)  # type: ignore[arg-type]
    return _workflows._stationarity(objective, space, base)  # type: ignore[arg-type]


def test_projected_gradient_follows_lbfgsb_bound_projection() -> None:
    from kalmanflow.noise_tuning._parameters import _ParameterSpace

    # Default bounds put q_storage and r_storage on their upper bound.
    space = _ParameterSpace.from_settings(_config(), NoiseTuningSettings())

    # Pushing past an upper bound is projected away; pulling inward is not.
    pushing = np.array([-2.0, 1e-4, -3e-4, 5e-4, 0.0])
    norm, toward_bound = _stationarity(_LinearObjective(space, pushing))
    assert norm == pytest.approx(5e-4, rel=1e-4)
    assert toward_bound == ("q_storage",)
    # An interior component is capped at the distance to the bound it points to.
    steep = np.array([0.0, 0.0, 2.0, 0.0, 0.0])
    norm, toward_bound = _stationarity(_LinearObjective(space, steep))
    assert norm == pytest.approx(0.5)
    assert toward_bound == ("q_outflow",)
    # A probe that fails the validity checks makes the base non-stationary.
    assert _stationarity(_LinearObjective(space, pushing, fail=True)) == (np.inf, ())


def test_a_term_falling_toward_a_nearby_bound_passes_but_is_flagged() -> None:
    # r_storage is 4e-4 inside its upper bound and its likelihood falls toward
    # it, so the projected component is small but the term is not stationary.
    space = _space_with_base_r_storage_at(1.0 - 4e-4)
    slopes = np.array([0.0, 0.0, 0.0, -0.5, 0.0])
    norm, toward_bound = _stationarity(_LinearObjective(space, slopes))
    assert norm == pytest.approx(4e-4, rel=1e-3)
    assert norm <= _workflows._STATIONARITY_TOLERANCE
    assert toward_bound == ("r_storage",)


def test_a_base_clipped_into_the_box_is_rescored_at_the_clipped_point() -> None:
    # 5e-7 outside the upper bound is within the bound slack, so the base is
    # checked; scoring its unclipped pass as the center would add
    # 5e-7 * 0.01 / 1e-8 = 0.5 to every other difference.
    space = _space_with_base_r_storage_at(1.0 + 5e-7)
    assert _workflows._inside_search_box(space, space.base)
    slopes = np.array([0.0, 0.0, 0.0, -0.01, 0.0])
    norm, toward_bound = _stationarity(_LinearObjective(space, slopes))
    assert norm < 1e-6
    assert toward_bound == ("r_storage",)


def test_improvement_is_unknown_when_the_base_fails_validity() -> None:
    # Finite per-window losses, but the base fails a hard validity check
    # (for example too much covariance regularization), so it scores inf.
    objective = SimpleNamespace(
        window_losses=lambda result: result,
        score=lambda result: np.inf if result[0] == 9.0 else 1.0,
        weights=np.array([0.5, 0.5]),
    )
    base = SimpleNamespace(result=np.array([9.0, 9.0]))
    selected = SimpleNamespace(result=np.array([1.0, 1.0]))
    improvement, error = _workflows._improvement_over_base(
        objective,  # type: ignore[arg-type]
        base,  # type: ignore[arg-type]
        selected,  # type: ignore[arg-type]
    )
    assert np.isnan(improvement)
    assert np.isnan(error)


def test_tuning_reports_unknown_improvement_for_an_invalid_base() -> None:
    from kalmanflow.noise_tuning import _parameters

    kwargs = _tune_kwargs()
    base_terms = _parameters._base_parameters(kwargs["base_config"])
    real_evaluate = _candidate._evaluate_candidate

    def regularize_base(prepared, **options):
        result = real_evaluate(prepared, **options)
        if options.get("q_storage_override") == base_terms["q_storage"] and (
            options["q_inflow"] == base_terms["q_inflow"]
        ):
            result.reasons.append("excessive covariance regularization")
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_candidate, "_evaluate_candidate", regularize_base)
        result = tune_inflow_noise(**kwargs)  # type: ignore[arg-type]
    assert result.base_objective == np.inf
    assert np.isnan(result.improvement_standard_error)
    assert result.selected_config.metadata["selection"]["base_objective"] == np.inf
    assert any("base configuration could not be scored" in w for w in result.warnings)


def test_five_windows_drop_the_weak_uncertainty_warning() -> None:
    result = tune_inflow_noise(**_tune_kwargs(32, window_count=5))  # type: ignore[arg-type]
    assert not any("fewer than five" in warning for warning in result.warnings)


def test_improvement_warnings_cover_unknown_unclear_and_clear_gains() -> None:
    settings = NoiseEvaluationSettings(practical_equivalence_tolerance=0.05)
    warn = _workflows._improvement_warnings
    assert "unknown" in warn(np.nan, np.nan, settings)[0]
    assert "not clearly better" in warn(0.04, 0.01, settings)[0]
    assert "not clearly better" in warn(0.5, 1.0, settings)[0]
    assert warn(0.5, 0.1, settings) == []


def test_improvement_is_unknown_when_base_cannot_be_scored() -> None:
    objective = SimpleNamespace(
        window_losses=lambda result: result,
        score=lambda result: 1.0,
        weights=np.array([0.5, 0.5]),
    )
    base = SimpleNamespace(result=np.array([np.nan, 1.0]))
    selected = SimpleNamespace(result=np.array([1.0, 1.0]))
    improvement, error = _workflows._improvement_over_base(
        objective,  # type: ignore[arg-type]
        base,  # type: ignore[arg-type]
        selected,  # type: ignore[arg-type]
    )
    assert np.isnan(improvement)
    assert np.isnan(error)


def test_frozen_evaluation_rejects_invalid_configuration_type() -> None:
    storage, discharge = _inputs()
    with pytest.raises(TypeError, match="config must be"):
        evaluate_configuration(storage, discharge, object())  # type: ignore[arg-type]


@pytest.fixture
def unloaded_optimizer() -> Iterator[None]:
    """Force the next tuning call to import the optimizer module afresh."""

    import kalmanflow.noise_tuning as package

    module_name = "kalmanflow.noise_tuning._optimization"
    saved_module = sys.modules.pop(module_name)
    saved_attribute = package.__dict__.pop("_optimization")
    yield
    sys.modules[module_name] = saved_module
    package._optimization = saved_attribute  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("missing_name", "expected", "message"),
    [
        ("scipy", ImportError, "kalmanflow\\[tuning\\]"),
        ("unrelated", ModuleNotFoundError, "synthetic failure"),
    ],
)
@pytest.mark.usefixtures("unloaded_optimizer")
def test_optimizer_import_failures_are_explained_or_propagated(
    monkeypatch: pytest.MonkeyPatch,
    missing_name: str,
    expected: type[Exception],
    message: str,
) -> None:
    original_import = builtins.__import__

    def failing_import(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".")[0] == "scipy":
            raise ModuleNotFoundError("synthetic failure", name=missing_name)
        return original_import(name, *args, **kwargs)

    kwargs = _tune_kwargs()
    monkeypatch.setattr(builtins, "__import__", failing_import)
    with pytest.raises(expected, match=message):
        tune_inflow_noise(**kwargs)  # type: ignore[arg-type]
