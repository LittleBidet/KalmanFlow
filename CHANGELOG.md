# Changelog

Changes that callers of `kalmanflow` can observe. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[PEP 440](https://peps.python.org/pep-0440/). Alpha releases may break the API.

## [Unreleased]

### Changed

- `tune_inflow_noise` compares the base configuration with the local search
  optima. If no search scores lower, the proposal keeps the base noise terms
  and a warning says so, instead of proposing a worse optimum. If every
  search fails the hard validity checks but the base passes them, the run
  returns the base instead of raising `NoiseTuningError`. ([#1], [#36])
- When the base terms are kept, `selected_config.metadata["tuned_parameters"]`
  is empty and the base's `calibration_method` is left unchanged. ([#38], [#49])
- The identifiability `curvature` column is now the curvature of the total
  negative log-likelihood rather than of the window-weighted mean objective.
  Values are larger by roughly the number of scored observation components
  and are not comparable with reports from 0.1.0a4. Window weights and sizes
  no longer change the curvature or the standard errors. ([#3], [#36])
- When the base terms are kept, the identifiability check runs only if they
  are a stationary point of the objective within the search bounds, at the
  cost of one extra filtering pass per tuned term. Otherwise
  `identifiability` is empty and a warning says why. ([#33], [#47])
- A selected term held at a bound whose multiplier is exactly 1 (such as the
  default `q_storage` cap) is no longer named in the "at the edge of the
  search bounds" warning. The `at_bounds` column still lists it. ([#8], [#53])
- A local search that meets numerically invalid noise settings can now count
  as converged, if it ends at a valid point reached after them or at a
  stationary one. When SciPy stopped for another reason, such as the
  evaluation budget, `search_message` now keeps that reason. ([#7], [#51])
- `NoiseTuningProgress.best_objective` no longer includes identifiability
  passes. ([#23], [#36])
- Tuning is faster and filters each parameter set once, so a run reports
  fewer filtering passes to the `progress` callback. Proposed terms can
  differ very slightly from 0.1.0a4. ([#6], [#9], [#36], [#54])
- `estimate_storage_noise`, and `tune_inflow_noise` when it estimates
  `r_storage`, reject a validation window named `"all"` with `ValueError`.
  That name is reserved for the pooled row. ([#22], [#36])
- `tune_inflow_noise` checks `upstream_proxy` before the search starts, so an
  invalid proxy raises at once instead of after the search. ([#21], [#36])
- `OnlineInflowPipeline.restore_state` rejects malformed snapshots that it
  used to accept, such as replay observations that are not `Observation`
  instances or initialization observations without finite values. ([#11],
  [#36])

### Added

- A warning when kept base terms have an `r_storage` outside the range
  searched around the storage-noise estimate. ([#39], [#50])
- Identifiability warnings for a term or pair whose curvature could not be
  measured because a probe failed the validity checks, and a warning that
  correlations are then unavailable. Strong confounding is still reported
  for pairs that were measured. ([#32], [#55])

### Fixed

- An interrupt such as Ctrl-C during `OnlineReservoirInflow.process` now
  leaves the stream `failed` unless it arrives before the observation is
  absorbed. Previously the stream could stay usable with inconsistent
  state. Check `failed` after an interrupt. ([#13], [#31], [#36], [#48])
- A failed cross probe is no longer reported as "the objective is not
  strictly convex"; that warning now appears only when measured curvature
  shows it. An unmeasured term's `log_standard_error` is NaN instead of 0.
  ([#2], [#32], [#36], [#55])
- When the base configuration fails the validity checks, the improvement and
  `improvement_standard_error` are NaN and a warning says the improvement is
  unknown. ([#4], [#36])
- Documentation of `OnlineReservoirInflow.process`, of how `r_storage` is
  searched, and of when `NoiseTuningError` is raised. ([#12], [#25], [#37],
  [#36], [#52])

## [0.1.0a4] - 2026-11-10

### Changed

- Noise tuning is now maximum-likelihood: bounded L-BFGS-B over the five
  diagonal terms, with an identifiability report and calibration checks as
  warnings. `kalmanflow.bayesian_tuning` is renamed `kalmanflow.noise_tuning`,
  `tune_inflow_noise_bayesian` and the `Bayesian*` classes become
  `tune_inflow_noise`, `NoiseEvaluationSettings`, `NoiseTuningSettings`,
  `NoiseTuningResult` and `NoiseTuningError`, and `bayesian_settings=` is now
  `tuning_settings=`. The result schema changed, window rows report
  `scored_fraction` instead of `coverage`, and the `tuning` extra no longer
  installs scikit-learn. ([#26])
- `ReservoirConfig.model_version` and `configuration_version` are required.
- A stream call that fails after the observation was absorbed marks the
  stream `failed`; restore it from a checkpoint.
- Custom pipeline smoothers must implement the full `PipelineSmoother`
  protocol, checked at construction. Non-datetime pipeline timestamps raise
  `TypeError`.
- Smoothed values may differ from 0.1.0a3 in the last bits.

### Added

- `estimate_storage_noise`, and an `r_storage` search centred on that
  estimate by default (`estimate_r_storage`, `r_storage_estimate_factor`).
  ([#26])
- A `progress` callback for `tune_inflow_noise` receiving
  `NoiseTuningProgress`. ([#26])
- A `failed` property on `OnlineReservoirInflow` and `OnlineInflowPipeline`.

### Removed

- The keyword form of `OnlineReservoirInflow.process`; pass an
  `Observation`.
- `PipelineUpdate.filtered_state`. Use `filtered_states[-1]` when
  `filtered_states` is non-empty; it is empty where `filtered_state` was
  `None`.
- `ReservoirConfig.initialization_strategy`, `InitializationStrategy`,
  `ReservoirConfig.inflow_units`, `InflowUnits` and
  `pipeline.InitializationObservation` (use `Observation`).
- Control inputs of `kalman_filter`, `kalman_step` and `predict_state`.

### Fixed

- Window diagnostics of a candidate whose filter failed now use
  `scored_fraction` like every other row. ([#5])

## [0.1.0a3] - 2026-09-25

### Added

- A `unit_system` keyword on `OnlineReservoirInflow` and
  `get_reservoir_inflow`; pass `UnitSystem.si()` for m³ and m³/s.
- `ReservoirConfig.to_units` and `UnitSystem.conversion_factors_to` for
  converting configurations and data between unit systems.

### Changed

- `ReservoirConfig.inflow_units` is optional.

### Fixed

- Fixed-lag smoothing when the smoother window is at its limit.

## [0.1.0a2] - 2026-09-09

### Added

- Opt-in inflow standard deviations: `include_uncertainty=True` on the batch
  and streaming estimators, `ReservoirFlowEstimate.standard_deviation` and
  `uncertainty_interval`, and `add_inflow_uncertainty_intervals` for batch
  results.

## [0.1.0a1] - 2026-09-09

First public alpha release.

[Unreleased]: https://github.com/LittleBidet/KalmanFlow/compare/v0.1.0a4...HEAD
[0.1.0a4]: https://github.com/LittleBidet/KalmanFlow/compare/v0.1.0a3...v0.1.0a4
[0.1.0a3]: https://github.com/LittleBidet/KalmanFlow/compare/v0.1.0a2...v0.1.0a3
[0.1.0a2]: https://github.com/LittleBidet/KalmanFlow/compare/v0.1.0a1...v0.1.0a2
[0.1.0a1]: https://github.com/LittleBidet/KalmanFlow/releases/tag/v0.1.0a1
[#1]: https://github.com/LittleBidet/KalmanFlow/issues/1
[#2]: https://github.com/LittleBidet/KalmanFlow/issues/2
[#3]: https://github.com/LittleBidet/KalmanFlow/issues/3
[#4]: https://github.com/LittleBidet/KalmanFlow/issues/4
[#5]: https://github.com/LittleBidet/KalmanFlow/issues/5
[#6]: https://github.com/LittleBidet/KalmanFlow/issues/6
[#7]: https://github.com/LittleBidet/KalmanFlow/issues/7
[#8]: https://github.com/LittleBidet/KalmanFlow/issues/8
[#9]: https://github.com/LittleBidet/KalmanFlow/issues/9
[#11]: https://github.com/LittleBidet/KalmanFlow/issues/11
[#12]: https://github.com/LittleBidet/KalmanFlow/issues/12
[#13]: https://github.com/LittleBidet/KalmanFlow/issues/13
[#21]: https://github.com/LittleBidet/KalmanFlow/issues/21
[#22]: https://github.com/LittleBidet/KalmanFlow/issues/22
[#23]: https://github.com/LittleBidet/KalmanFlow/issues/23
[#25]: https://github.com/LittleBidet/KalmanFlow/issues/25
[#26]: https://github.com/LittleBidet/KalmanFlow/pull/26
[#31]: https://github.com/LittleBidet/KalmanFlow/issues/31
[#32]: https://github.com/LittleBidet/KalmanFlow/issues/32
[#33]: https://github.com/LittleBidet/KalmanFlow/issues/33
[#36]: https://github.com/LittleBidet/KalmanFlow/pull/36
[#37]: https://github.com/LittleBidet/KalmanFlow/issues/37
[#38]: https://github.com/LittleBidet/KalmanFlow/issues/38
[#39]: https://github.com/LittleBidet/KalmanFlow/issues/39
[#47]: https://github.com/LittleBidet/KalmanFlow/pull/47
[#48]: https://github.com/LittleBidet/KalmanFlow/pull/48
[#49]: https://github.com/LittleBidet/KalmanFlow/pull/49
[#50]: https://github.com/LittleBidet/KalmanFlow/pull/50
[#51]: https://github.com/LittleBidet/KalmanFlow/pull/51
[#52]: https://github.com/LittleBidet/KalmanFlow/pull/52
[#53]: https://github.com/LittleBidet/KalmanFlow/pull/53
[#54]: https://github.com/LittleBidet/KalmanFlow/pull/54
[#55]: https://github.com/LittleBidet/KalmanFlow/pull/55
