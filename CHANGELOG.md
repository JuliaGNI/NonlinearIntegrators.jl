# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.0] — 2027-01-02

A breaking release. It requires Julia 1.13 and GeometricIntegratorsBase 0.9, and solves the steps with
GeometricSolvers.jl in place of SimpleSolvers.jl. `VISEBasis` is renamed to `NestedSymbolicBasis`, a
failed step solve is a status in place of an exception, and several default options change. New are
`RidgeSplitting`, an explicit symplectic integrator for sums of ridge functions, and `TemporalELM`.

The entries below cite known issues by an ID such as K53 of `KNOWN_ISSUES.md`. That file is removed:
the issues that are still open are GitHub issues, most of them with the ID in the title.

### New Features

- **Add `RidgeSplitting`, an explicit symplectic integrator for a Hamiltonian that is a finite sum
  of ridge functions `ϕᵢ(wᵢᵀ z)`, separable or not.** `RidgeSplitting(W, dϕ, splitting)` composes
  the exact shear flows of the ridges with a splitting method, `Strang()` of
  GeometricIntegratorsBase.jl by default, or for example `TripleJump()` of GeometricIntegrators.jl
  for order four. It is explicit, symplectic in `(q, p)` and nonlinear in its parameters, and every
  polynomial Hamiltonian is a finite sum of ridges.

- **A comparison of moving and fixed features at equal numbers of unknowns.**
  `scripts/ode_benchmark_features.jl` runs Galerkin steps with a polynomial, with frozen features
  and with moving features on five problems, two initial states and three step sizes, with rows of
  package methods beside them. It computes from the records whether the error of the moving features
  is at most a third of the smallest error of the others at two neighbouring step sizes, with the
  error of the reference counted against the moving features. The errors are those of the runs where
  every step of the moving features converged, and else those of the best approximation of the exact
  curve, which decides 178 of the 180 comparisons in the stored records. There the condition holds
  for none of the five problems, on either initial state. The documentation gains two pages, "Moving
  Features", with the rule, the conditions, the limits of the comparison and the rows, and the
  records in `docs/src/assets/ode_features.tsv`. `feature_study_figure` and `plot_feature_study` of
  `scripts/ode_benchmark_plots.jl` draw the errors against the work.
  `scripts/ode_benchmark.jl` holds the final times of its core study in `CORE_FINAL_TIMES`, which
  `scripts/ode_benchmark_autodiff.jl` reads too. Nothing public of the package changes.
  `test/integration/ode_benchmark_features.jl` tests the script.

- **One step with three dictionaries of trial functions in `scripts/ode_features.jl`.** The Galerkin
  variational step takes a polynomial, a polynomial of degree 3 with frozen features, or a
  polynomial of degree 3 with features whose slopes and biases the step solves for, on a
  `LODEProblem`, with one solver and one tolerance. A fourth form fits the features before each
  step and then holds them fixed; it is not symplectic and serves as a control. The record of a
  step holds its relative residual on a second rule, with 64 nodes or more, which says whether the
  quadrature rule of the step decides its result.
  `scripts/ode_benchmark_diagnostics.jl` gains the dual residual of the curve of a step, the error
  of each coordinate over its amplitude, and a count of the evaluations of the force.
  `scripts/ode_benchmark_problems.jl` gains the stiff spring pendulum (`K = 1000`), the perturbed
  pendulum with the phase `φ₀ + Ωt`, and `with_initial_state`. No study runs them, and nothing
  public of the package changes. `test/integration/ode_features.jl` tests them.

### Bug Fixes

- **`ShallowNet` `TrainingMethod` trains at the working element type.** `initial_params!` passes
  `eltype(network_inputs)` to `AbstractNeuralNetworks.NeuralNetwork` via `shallownet_training_fit`,
  so `Float32` runs fit a `Float32` network instead of promoting the seeding fit to `Float64`.
- **`densenet_training_fit`, `mae_loss`, and `ShallowNetAutodiff` consistency fixes.**
  `densenet_training_fit` passes the bare network `NN` rather than the `NeuralNetwork` wrapper to
  `mae_loss`, `mae_loss` removes the unused `λ` boundary-penalty keyword, and
  `ShallowNetAutodiff`'s `update_solution!` initialises its accumulator with `zero(DT)`.
- **Documentation and benchmark script fixes.** Docstrings and documentation clarify
  `TrainingMethod` early-exit behaviour in `ShallowNet` versus `DenseNet`, state that
  `SharedMirrorPairs` shares output weights only in the OGA seed while
  `ShallowNetAutodiffReversible` treats all `S` output weights as independent unknowns in the step
  solve, and describe `ShallowNetBasis(; symbolic = false)` as zero-allocation construction.
  `scripts/default_tolerance_floor.jl` builds `NestedSymbolicBasis` with flat initial weight
  vectors so its `VISE` and `VISEpert` families run, and `benchmark/compare_float16_activations.jl`
  reports its `Newton/Backtracking` strategy accurately.

### Breaking

- **`VISEBasis` is renamed to `NestedSymbolicBasis`, with no alias, and `VISE` solves for one
  flat parameter vector.** `NestedSymbolicBasis{T}` has three constructors: one chain of
  `AbstractNeuralNetworks`, such as a `NestedSymbolicChain`, with the time as its one input and
  `D` outputs, whose parameters every output shares; one such chain of one output per degree of
  freedom; and the symbolic expressions of `VISEBasis`, with the same arguments. Each compiles
  `q(θ, t) ∈ ℝ^D`, `v = ∂q/∂t`, `∂q/∂θ` and `∂v/∂θ` over one vector `θ ∈ ℝ^S`. For a chain, `θ` is
  the vector of `flatten(ps)` of `NeuralNetworkParameters`, so `parameter_partition(chain, ps)`
  indexes it; for chains per degree of freedom it is their flat vectors, chain 1 first; for the
  expressions it is `vcat(W...)`. The basis reports `D` and `S`, and its compiled functions return
  the element type `T`. `VISE(basis, quadrature, init_w)` now takes `init_w` as one vector of
  length `S`, in place of one vector per degree of freedom: write `reduce(vcat, init_w)` for an
  old one. The unknowns of a step are `[θ; p̃]`, and the discrete Euler–Lagrange equation of each
  `θ_i` sums over every degree of freedom. A constructor throws an `ArgumentError` for a basis
  with no parameter, a chain of one degree of freedom with no parameter, a chain or list of the
  wrong size, or weight arrays that share a symbol, `VISE` for an `init_w` of another
  length, and the cache a `DimensionMismatch` for a problem of another dimension than `D`. `VISE`
  and `VISECache` keep their names.
- **`AbstractNeuralNetworks` 0.11, `SymbolicNeuralNetworks` 0.11, `GeometricOptimizers` 0.10.3 and
  `GeometricSolvers` 0.1.9 are the floors.** In `Project.toml`, `AbstractNeuralNetworks` goes from `0.10` to `0.11`, the first
  release with `NestedSymbolicChain`, `nested_symbolic_pr` and `parameter_partition`, for which
  the chain form of the basis is built, and `SymbolicNeuralNetworks` from `0.10` to `0.11`, its
  release for `AbstractNeuralNetworks` 0.11.
  `GeometricOptimizers` goes from `0.10` to `0.10.3`, the first release whose weak compat admits
  `AbstractNeuralNetworks` 0.11; 0.10.0 to 0.10.2 admit 0.10 only.
  `GeometricSolvers`, a new dependency, has the floor `0.1.9`, the first release in which `_collect_dual_types!`
  does not throw an `UndefVarError` for parameters that hold an array type with no element type,
  which its changelog records for a variational integrator of this package on a problem of two
  degrees of freedom.
- **Julia 1.13 is the floor**, from 1.12, because GeometricSolvers requires it (see *Changed*). An
  environment on Julia 1.12 cannot install this release.
- **`GeometricIntegratorsBase` 0.9 is the floor.** In `Project.toml`, `GeometricIntegratorsBase`
  goes from `0.7` to `0.9`, the release with the splitting methods of `RidgeSplitting`. It includes the
  change of 0.8.4, the first release whose `MidpointExtrapolation` splits a long
  extrapolation by the distance from its start time,
  `while abs(t + Δt - oldsol.t) < abs(newsol.t - oldsol.t)`. Before 0.8.4 the loop compared
  absolute times, `while abs(t + Δt) < abs(newsol.t)`, so from a start time away from zero it took
  unit steps through `t = 0`: from `t₀ = 1.05` back to `1.045` it stepped `1.05 → 0.05 → −0.95`
  and then extrapolated over `−0.95 → 1.045`. The sub-step predictor of `IntegratorExtrapolation`
  and `VISE`, which initialises at the absolute time `t₀` of each step with
  `MidpointExtrapolation(5)` (`Δt = 1.0`), then got wrong starting states, of order `1e97` on a
  double pendulum, and a `DomainError` from `cos(Inf)`. The sub-step predictor that integrates each
  step at its own time, under `### Fixed`, needs this floor to give correct starting states from a
  start time other than zero. A problem that `integrate` starts at `t = 0` is not affected.
- **`ShallowNetAutodiff` defaults to `initial_guess_method = OGA1d()`, and to an `f_abstol` of
  1.2e-14 in `Float64` and 2e-5 in `Float32`.** The seed is that of its three siblings, in place of
  `OGA1dNormalized()`, and the tolerances are those of `ShallowNetAutodiffReversible`. A run with
  the default options gives other numbers and can end with another return code. On the pendulum
  `L = v²/2 + cos(q)/2` from `q = 0.5`, `p = 0.3`, with ReLU³, `S = 4`, 8 Gauss–Legendre nodes and
  `dict_amount = 400`, for the steps 0.1, 0.5 and 1, over 1 and 10 steps, with
  `regularization_factor` 0 and 1e-5, all 12 runs in `Float64` end `Success` with an error of `q`
  below 1e-10, where 11 ended without `Success`. With 4 nodes a run can still end without `Success`.
  In `Float32`, a run with the option `OGA1dNormalized()` can end `Stalled` at the new tolerance:
  `KNOWN_ISSUES.md` K53 records its level. This fixes K73.
- **A network integrator refuses `initial_trajectory_method = HermiteExtrapolation()` without an
  initial guess that gives a trajectory.** `GeometricIntegrator`, and so `integrate`, throws an
  `ArgumentError` unless `initialguess` is `HermiteExtrapolation()` or
  `NormalizedHermiteExtrapolation()`. Before, the option alone took a zero trajectory, or `NaN` for
  `DenseNet`: on one step of 0.5 of the same pendulum, `ShallowNet` ended `Stalled` at `q = 0`, and
  `ShallowNetAutodiffReversible` ended `Success` with an error of 2.9e-4. Pass both options. This
  fixes K75.
- **A step of `FreeKnotSpline` returns the status of its worst inner solve.** A run can end with
  another return code than `Success`, and throws under `on_failure = :error`, where an inner Newton
  solve is accepted above its tolerance. Before, every run that raised no error ended `Success`
  with 0 iterations and the residual 0. A code that ends a run is worse than any other failure, a
  failure is worse than `SUCCESS`, and within each the larger residual is worse. The iterations are
  the sum over the inner solves, those of an attempt whose knot is dropped included. The states of
  a step do not change. A GeometricSolvers method as `solver` raises an `ArgumentError` at the
  construction, in place of an `ErrorException` at the first step. The outcome states neither the
  accuracy of a step nor that its knots are a minimum: some runs with an error at round-off level
  end `MaxIters` (`KNOWN_ISSUES.md` K97). This fixes K79.

### Added

- **ODE benchmark harness in `scripts/`.** Added `scripts/ode_benchmark_problems.jl`,
  `scripts/ode_benchmark_diagnostics.jl`, `scripts/ode_benchmark.jl`,
  `scripts/ode_benchmark_alloc_hotspots.jl`, `scripts/ode_benchmark_plots.jl`, and
  `scripts/run_all_ode_benchmarks.jl` covering 11 regular Lagrangian ODE problems, canonical
  symplecticity and time-reversibility audits, Jacobian rank and active-kink diagnostics,
  step-size convergence ladders, 10-activation comparisons, hybrid `VISE`+NN ansätze,
  `TemporalELM`, and wall-clock/allocation hotspot profiling. `run_all_ode_benchmarks.jl` runs
  from the shell (`julia --project=scripts scripts/run_all_ode_benchmarks.jl`); its exit status
  is 0 only when every run ends with its `expected_status` (a run expected `:unconverged` that
  converges counts as unexpected too, and so does a run expected `:failed` whose error message
  lacks the text of its `expected_error` keyword of `run_ode_case`; a row without one matches any
  message) and the self-checks pass, and `run_all_ode()` returns the number of runs with an
  unexpected status. The self-checks test this with another message and with a stale `:ok` row as
  negative controls.
  The Jacobian rank audit takes the Jacobian at the solution that the solver accepts on the last
  step, not at the iterate of the last Newton iteration, which lies one step before it at a far
  larger residual norm; the rank, gap, condition number, residual norm and kink columns of the
  `:structure` study describe the accepted solution. `ShallowNet` with the ReLU³ basis of
  `S = 4` on the oscillator at `h = 0.5` has a gap of 11.6 orders at the accepted solution
  (residual norm 2.2e-13) and of 6.9 at the last iterate (1.7e-7), and the self-check requires
  a gap above 8.
  Every archived record and every Markdown summary states the Julia and package versions, the
  thread count, the CPU and the load average. The symplecticity and reversibility audits count
  the solves whose `retcode` is not `Success`, and the performance rows record the `retcode` of
  the timed runs; per-step timings exclude the construction of the integrator and use one step
  count for every `D`. The figures do not pass a run that is not ok off as a good one: a run
  with a status other than `:ok`, an unconverged solve in a structure row's symplecticity or
  reversibility audit, a performance row whose timed runs did not end `Success`, or no run at
  all is drawn with hollow markers or unfilled bars, and the legend label of its time series
  ends in `[not ok]`. Two long-time rows of the `:structure` study end `:unconverged` on
  solver floors of this package, and the harness expects that, so the exit status stays 0 for
  them: `VISE` with the single-cosine ansatz on the perturbed pendulum (K60) and `ShallowNet`
  with the ReLU³ basis on Hénon–Heiles (K61), each recorded in `KNOWN_ISSUES.md`. Rows of the
  core and convergence studies that end `:unconverged` are expected as such too, each citing its
  entry in `KNOWN_ISSUES.md`: `ShallowNet` with the ReLU³ basis of `S = 6` on the convergence
  ladder (K65); `ShallowNetAutodiffReversible` with the ReLU³ basis of `S = 4` on
  `GaussLegendreQuadrature(8)`, on 10 rows of the convergence ladder and the core Morse row (K66);
  `VISE` with the single-cosine ansatz, on the convergence row of the Morse oscillator at `h = 2`
  and the core pendulum row (K67); the core Toda lattice rows of `ShallowNet` and
  `ShallowNetAutodiffReversible` with the ReLU³ basis (K68); and the core double-pendulum rows
  of `ShallowNet`, `ShallowNetReversible`, `ShallowNetAutodiff` and
  `ShallowNetAutodiffReversible` with the ReLU³ basis (K69). The expected statuses follow a full
  sweep of the harness with Julia 1.13.5, `GeometricIntegratorsBase` 0.8.4, `GeometricSolvers`
  0.1.10 and the SVD cut `eps(T)^(2/3)`, and those of the `ShallowNetAutodiff` rows with the ReLU³
  basis later runs of these rows on 8 nodes. Apart from the double pendulum and from Kepler's
  problem with `e = 0.9`, named below, each core and structure row of `ShallowNetAutodiff` with the
  ReLU³ basis is expected `:ok`.
  The expected statuses of the `FreeKnotSpline(2)` convergence rows follow a re-run after #166
  with the same versions: the row on the Morse oscillator at `h = 2` raises on its first step and
  is expected `:failed` (K62) with the error text "the reduced action has no minimum in z". The
  rows whose inner solves end above their tolerance are expected `:unconverged` (K97): the
  convergence rows on the perturbed pendulum at `h` = 0.25, 0.5 and 2 and on the Morse oscillator
  at `h` = 0.25 and 0.5, the core rows on these two problems, and the structure row on the
  perturbed pendulum. Apart from the three rows named next, every other `FreeKnotSpline(2)` row of
  the three studies is expected `:ok`. Round-off decides the status of seven rows: the convergence
  rows of `FreeKnotSpline(2)` on the perturbed pendulum at `h = 1`, on the Morse oscillator at
  `h = 0.125` and on the harmonic oscillator at `h = 0.25` (K97), the rows of
  `ShallowNetAutodiffReversible` with the ReLU³ basis of `S = 4` on Kepler's problem in the core
  study with `e = 0.9`, in the convergence study with `e = 0.7` at `h = 0.025` and in the structure
  study with `e = 0.7`, and the core row of `ShallowNetAutodiff` with this basis on Kepler's problem
  with `e = 0.9` (K66). They are expected `:ok_or_unconverged`, which `ode_unexpected` and the
  summary tables accept for `:ok` and `:unconverged` and for no other status. The self-checks run
  the three studies on a few problems and test the marks of the four rows on Kepler's problem.
  Every row of `ShallowNetAutodiff` and of `ShallowNetAutodiffReversible` with the ReLU³ basis of
  `S = 4` in the core, structure, long-time, convergence and performance studies, and both methods
  in the allocation profile, use `GaussLegendreQuadrature(8)`. On it the long-time rows of
  `ShallowNetAutodiffReversible` on the perturbed pendulum and on Hénon–Heiles end every step
  `SUCCESS` (Gauss-4 leaves a residual of the step equations that scales with h, and fails every
  step of both long runs, K59). The performance row of `ShallowNetAutodiffReversible` on the Toda
  lattice of 4 particles ends `InternalLineSearchFailed`, with 2 of 10 steps failed, so its time and
  bytes per step include steps that do not converge (K68). The `VISE` single-cosine ansatz for the
  pendulum fixes its centre at π, and the `ShallowNet` ReLU³ S=6 convergence rows and the ReLU³
  seed-ablation rows run without the `regularization_factor` shift.
  Two more rows are expected `:unconverged` and cite no entry: `VPRKGauss(7)` on Hénon–Heiles at
  `h = 5`, where one of two steps ends at the iteration cap, and `VISE` with the single-sine
  ansatz on the oscillator from 0.9 times its usual start.
- **A script runs the autodiff pair of the ODE benchmark on 4 and 8 nodes.**
  `scripts/ode_benchmark_autodiff.jl <directory> [problem …]` makes the core run of
  `ShallowNetAutodiff` and `ShallowNetAutodiffReversible` with ReLU³ and `S = 4` on 4 and 8
  Gauss–Legendre nodes, with a `regularization_factor` of 0 and of 1e-5, which gives 8 rows per
  problem. Its default problems are the ten of the core study. It writes its records and the table
  `summary_autodiff.md`, with the return code, the failed steps, the largest residual and the
  largest error of each row, into the directory.
- **The ODE benchmark and the convergence study record and show the outcome of the step solves.**
  - Each record of `run_ode_case` and `run_control_case` holds `retcode`, the failed solves
    `n_failed` of the planned `n_solves`, the largest absolute residual norm `max_residual` and
    `refinement_diff`, and the summary tables print them (K77). A run without solver statistics,
    which is one that threw or one of RK4, holds `-1` and `NaN` and prints "—". The predictor
    records its own `VPRKGauss(1)` run, and its row ends `:unconverged` where a solve of that run
    fails. The performance table prints the failed steps and the residual too.
  - A structure row with an unconverged solve ends `:unconverged` in place of `:ok`, and its
    table prints the first unconverged return code and the largest residual (K78). The study
    states which rows it expects to end so. `run_study_structure` takes `problems_subset` and
    `longtime`, and `run_study_convergence` takes `problems_subset`.
  - An archive of `run_convergence.jl` holds `retcodes`, `failed_steps` and `max_residuals`, and
    the convergence figure draws each point whose run did not end `Success` with an open marker,
    through the new keyword `unconverged` of `Diagnostics.plot_convergence` (K76). An archive
    without these keys still gives its figure, with filled markers only.
  - The core, long-time and convergence studies have rows of `VPRKGauss(7)`, whose polynomial
    degree is that of `TemporalELM` with `:chebykan` and 6 features (K83).
  - The labels of the `VISE` and hybrid rows on the oscillator say that the step solve starts near
    the exact solution, and two core rows start at 1.1 and 0.9 times that start (K84).
  - Every reference solution is checked: `refinement_diff` is its difference in `q` from a run
    with half the step, or, for an exact solution, from a run of `VPRKGauss(8)` on the first grid
    times (K85).
- **`TemporalELMBasis` and `TemporalELM` variational ODE integrator.** `TemporalELMBasis`
  builds extreme-learning-machine features of the normalised slab time `τ ∈ [0, 1]`, each
  multiplied by the bubble envelope `4τ(1 - τ)` so that it vanishes at both ends of the slab,
  and orthonormalises them in the quadrature inner product by a two-pass weighted SVD and QR.
  Exactly, `∫₀¹ Φₘ'(τ) dτ = Φₘ(1) - Φₘ(0) = 0`, but a quadrature rule that does not integrate
  `Φτ` exactly leaves `s = Φτᵀ b ≠ 0`, with `b` the quadrature weights. That couples the bubbles
  to the chord velocity and makes the step inconsistent: its error does not fall with the step
  size `h`. When `‖s‖` exceeds the rank cut relative to the weighted norm of `Φτ`, a third pass
  removes the direction `s` from the bubble coefficients, so that `Φτᵀ b = 0` and the rank `r`
  falls by one. The basis stays a fixed, state-independent linear trial space, so the step map
  stays symplectic. On the harmonic oscillator in `Float64`, `:chebykan` spans the polynomials of
  degree `nfeatures + 1`, and `nfeatures = 2` on 4 Gauss nodes has observed order 6; the other
  eight families with `nfeatures = 6` on 8 Gauss nodes converge at observed order 2. The
  built-in feature families are listed in the exported constant `TEMPORAL_ELM_FEATURES`:
  `:chebykan`, `:silu`, `:mish`, `:gelu`, `:tanh`, `:sin`, `:swish`, `:snake` and `:rational`;
  the activation families use palindromic pairs of weights. `TemporalELM` integrates one ODE
  time slab per step with the strong chord-plus-bubble lift
  `q_h(τ) = (1 - τ) qₙ + τ qₙ₊₁ + Σ_m a_m Φ_m(τ)`. It is symplectic by construction
  (`issymplectic == true`), solves its discrete Euler–Lagrange equations with
  `LUFactorization()`, and runs `initial_guess!`, `residual!` and `record_finer_solution!` at
  `0 B` heap allocations. Its default `f_abstol` is `7500 eps(T)`, 1.7e-12 in `Float64` and 8.9e-4
  in `Float32`, with `min_iterations = 1` and `f_reltol = 0` from `GeometricIntegratorsBase`: the
  residual floor of the step solve scales with `eps(T)` and is at most 744 `eps` in `Float64` and
  565 `eps` in `Float32` on the problems of the ODE benchmark, so the default is ten times the
  largest floor, and with `GeometricIntegratorsBase`'s `8 eps(T)` 66 to 68 of the 400 step solves
  of the double pendulum end unconverged in `Float64` and 105 in `Float32`, where every step ends
  `SUCCESS` with the default. A caller's `f_abstol` wins.

### Changed

- **The package requires GeometricIntegratorsBase 0.9, whose splitting methods `RidgeSplitting`
  composes.** `RidgeSplitting` takes any `AbstractSplittingMethod` of GeometricIntegratorsBase.jl,
  so the package loads without GeometricIntegrators.jl; a program that also loads
  GeometricIntegrators.jl, for its integrators or for splitting methods such as `TripleJump()`,
  needs a release of it on GeometricIntegratorsBase 0.9. The weights of the stages have the real
  floating-point type of the matrix of directions, so a run in `BigFloat` with a `BigFloat` matrix
  has the precision of `BigFloat`. A matrix and an initial condition of dual numbers of
  ForwardDiff.jl give the derivative of a run with respect to the directions.
- **`RidgeSplitting` evaluates no vector field of the problem and answers `issymmetric`.** A run
  skips the extrapolation of the history and the evaluation of `v` and `f` at each step, which the
  method does not read. `issymmetric` gives the answer of the splitting method, such as `true` for
  `Strang()` and `false` for `LieA()`.

- **The ODE benchmark takes the stiff spring pendulum and the perturbed pendulum with a phase in
  time from GeometricProblems.** The entries `:spring_pendulum` and `:perturbed_pendulum_phase` of
  `scripts/ode_benchmark_problems.jl` build their problems with `lodeproblem` of
  `GeometricProblems.SpringPendulum` and `GeometricProblems.PerturbedPendulumTimeDependent`, in
  place of copies in the script, so each problem has one definition. Their labels, step sizes,
  final times and initial states are the same. The functions ϑ, f, v̄ and H agree with those of the
  copies to round-off, below 1e-14 of the sum of the magnitudes of their terms, and the reference
  solutions to 1e-11. The parameters of the second problem have the names `ϵ` and `ϕ`, where the
  copy had `ε` and `φ₀`. The Hamiltonian of both entries returns the floating-point type of the
  state when the time argument has that type or an integer type. The environments of `scripts/` and
  `test/` require GeometricProblems 0.11.2, which needs GeometricEquations 0.21.11, so the package
  requires that release too. The study of the features did not run again, and no code of the package
  changes.

- **The scripts compute each unit Gauss rule once.** `composite_rule` of
  `scripts/ode_benchmark_diagnostics.jl` stores the rule for each number of nodes and each precision
  of `BigFloat`. A step of `fitted_galerkin` computed the 79 nodes of its trial functions again for
  each degree of freedom, which was most of its time in one degree of freedom. The results are the
  same bit for bit. The docstring of `moving_galerkin` states that a step can end without
  convergence and what does not hold for it then, with counts in issue #217. The
  docstring of `feature_step` states that a step from an equilibrium away from zero can end
  `:stalled` with an exact end point.

- **`VISE` parameter continuation and predictor configuration; the default restart behaviour and
  the default predictor change.** `VISE` accepts `reset_threshold`, whose default `T(Inf)`
  continues each step from the previous step's converged parameters and resets them to `init_w`
  only on step 1 or when a parameter is non-finite. Before, `initial_guess!` also reset them to
  `init_w` whenever they had drifted more than 1 from `init_w` in the Euclidean norm; the default
  never resets on drift. A finite `reset_threshold` resets on a drift above it, so
  `reset_threshold = 1` restores the old restart rule. `VISE` honors `extrapolation_substep`, whose
  default is `10` where the predictor used a fixed `100`, and accepts `extrapolation_integrator`
  (default `ImplicitMidpoint()`); `extrapolation_substep = 100` restores the old predictor. The
  results of a default-configured `VISE` run can therefore differ from earlier releases, in
  the initial guess of each step and so in which solution a Newton solve reaches. `VISE` also
  detects the first step for both positive and negative timesteps.
- **Zero-allocation `residual!` hot paths and cached per-step predictors and OGA dictionaries.**
  `ShallowNet`, `ShallowNetReversible`, and `DenseNet` now evaluate `SymbolicNeuralNetworks`'
  in-place `dqdθ` and `dvdθ` kernels directly into pre-allocated cache buffers and read
  linear-output-layer activations (`r₀`, `r₁`, `m`, and `DenseNet`'s `Q`/`V`/`q`/`q0`) from the
  trailing output-weight derivative block, bringing `residual!` to `0 B` per call. This evaluation
  relies on internals of `SymbolicNeuralNetworks` that it does not declare public
  (`KNOWN_ISSUES.md` K58).
  `ShallowNetAutodiff` and `ShallowNetAutodiffReversible` now evaluate `∂NN_ansatz_∂params!` and
  `∂VNN_ansatz_∂params!` with the closed-form scalar chain rule (using `ForwardDiff.derivative`
  only for `σ'` and `σ''`), eliminating the per-node `ForwardDiff.GradientConfig` allocations and
  bringing `residual!` to `0 B`. `IntegratorExtrapolation` and `VISE` now reuse a lazily cached
  sub-step `GeometricIntegrator` and `SolutionStep`, held per integrator cache and rebuilt
  whenever the problem of the integrator is not the one it was built from, so each member of an
  `EnsembleProblem`, which shares one cache between members, uses its own parameters. The cached
  predictor otherwise gives the results of 0.6.1, which called `integrate` on a sub-problem: the
  default initial guess of the method and a history seeded at the start of the step. It differs for
  a failing sub-step only. When a sub-step ends `NONFINITE` or `SINGULAR`, the predictor stops with
  a warning naming the sub-step and holds the last finite state for the remaining labels and the
  end point; in 0.6.1 the entries after the failed step stayed at the zeros of the freshly
  allocated solution, so the labels, `q̃` and `p̃` were zero from there on.
  Shallow-network `initial_params!` reuses a lazily cached `OGACache` (precomputed dictionary
  matrix, row norms, and scratch buffers). For a full-rank design, `scaled_lstsq` uses
  `qr(Â) \ ŷ` to avoid LAPACK `gelsy` workspace allocations; full rank is read from the diagonal
  of `R` at the tolerance `min(m, n)·eps` that `\` uses for a rectangular matrix, and otherwise
  `scaled_lstsq` takes the rank-truncating `Â \ ŷ` as in 0.6.1. A rank-deficient design thus
  behaves as in 0.6.1, and a full-rank one can differ from 0.6.1 by a few ulps.
- **`Statistics` 1.11.1 is the floor.** In `Project.toml`, `Statistics` goes from `1` to `1.11.1`,
  the first registered release whose `SparseArrays` is a weak dependency with the extension
  `SparseArraysExt`, as in the Statistics 1.11.2 that Julia 1.13 ships; 1.11.1 also keeps
  `SparseArrays` in `[deps]`. At the floor `1`, the Downgrade job's manifest recorded Statistics
  1.11.0, which has no `[weakdeps]` and no `[extensions]`. The stdlib's `SparseArraysExt` then
  failed to precompile, and the `Plots` testset failed to load CairoMakie
  (``UndefVarError: `ComputePipeline` not defined in `Makie` ``).
- **`GeometricBase` 0.15.5 is the floor.** In `Project.toml`, `GeometricBase` goes from `0.15` to
  `0.15.5`. `GeometricBase` 0.15.4 already has `interface_violations`; 0.15.5 is the release whose
  contract lets `order` on a method type answer a string, and the new test below checks that
  contract. The method of `GeometricBase.interface_violations` for `GeometricMethod`, which the
  test calls, is in every `GeometricIntegratorsBase` from 0.7.2, so the floor 0.9 has it.
- **The Newton solve of `FreeKnotSpline` is a `GeometricSolvers.solve`, and Julia 1.13 is the
  floor.** `dense_newton`, the solve of stages 1, 2 and 4 of every step, is now one
  `GeometricSolvers.solve` with `Newton(; linsolve = SVDFactorization(), best = true)` and
  `Options(f_abstol = tol, f_reltol = 0, norm = MaxNorm(), max_iterations = max(iterations, 0))`,
  in place of the hand-written Newton with a ForwardDiff Jacobian and a column-pivoted QR. It
  returns the iterate when the solve ends `SUCCESS`, or when the max norm of the residual at the
  returned (best) iterate is at most `10_000 * tol`, the round-off floor of a step; otherwise it
  returns `nothing`. As before, a NaN or negative `tol` returns `nothing` and a negative
  `iterations` takes no step, so a non-finite state still ends in the step's own error. The step
  tolerance, the three call sites, `reduced_derivatives`, `descend_knots`, `knots_from_gaps` and
  the error messages do not change. Three effects reach a caller:
  - a solve that ends at its iteration cap above `tol` returns its best iterate, the one of the
    smallest `|F|₂` of the whole solve, when that lies under the floor; before, it returned
    `nothing`, or, once a step from under the floor did not halve `|F|∞`, the better of that
    step's two iterates (on `x² + 1` from `0.5` with `tol = 1.5e-4`, the start `0.5`);
  - the step-size and rate tests of the default `Options` end a solve `SUCCESS` once its iterate
    stops moving, also above `tol`, and that iterate is returned: on `1e30 (x² − 2)` from `1` with
    `tol = 1e-12`, the root `√2` at `|F|∞ = 4.4e14`, where the hand-written Newton returned
    `nothing`;
  - with `iterations = 0`, a start whose max-norm residual is in `(tol, 10⁴ tol]` is accepted. No
    caller passes 0.

  In `Project.toml`, `GeometricSolvers` is a new dependency, and the `julia`
  floor goes from `1.12` to `1.13`, because GeometricSolvers 0.1.0 requires Julia 1.13. The `ForwardDiff` floor goes from `1` to
  `1.4`, the floor that GeometricSolvers 0.1.0 requires. In `test/Project.toml`, the `JET` bound
  goes from `0.10.1, 0.11, 0.12` to `0.12`, because the General registry registers JET 0.10 and
  0.11 for `julia = "1.12"` only, so on Julia 1.13 only 0.12 resolves; the test environment of
  this release cannot hold an older JET.
- **The network integrators and `VISE` solve their steps with GeometricSolvers' `Newton`.** The
  `default_solver` of the five network integrators and of `VISE` is
  `GeometricSolvers.Newton(; linsolve = SVDFactorization(), globalization = Backtracking())`, in
  place of SimpleSolvers' `Newton()`, whose linear solve the network integrators set to
  `SimpleSolvers.PivotedQR()`. The Newton Jacobian of these methods is exactly rank deficient, so
  the step stays a minimum-norm one: `initsolver` sets the cut `rtol = √eps(T)` of the truncated
  SVD, the default cut of `PivotedQR`, with `T` the real type of the iterate, on an
  `SVDFactorization` that has no cut, and keeps a caller's cut and any other linear solver. The
  line search is GeometricSolvers' `Backtracking`, with SimpleSolvers' constants `c₁ = 1e-4` and
  `p = 0.5`. `VISE` gets the same truncated SVD step, which it did not have. Five effects reach a
  caller:
  - `regularization_factor = μ` becomes the diagonal shift `regularization` of the GeometricSolvers
    `Newton`; a `Newton` that already has another nonzero shift raises an `ArgumentError`, and a
    negative or non-finite `μ` raises GeometricSolvers' `ArgumentError`.
  - The `default_options` of these methods add `max_iterations = 1000`, the cap of SimpleSolvers'
    `Newton`, which GeometricSolvers' `Options` would lower to 100; a caller's `max_iterations`
    wins.
  - At `Float16` the default linear solve is `SVDFactorization(Float32; rtol = √eps(Float16))`:
    the dense SVD of GeometricSolvers factorises a LAPACK element type only, so the `Float16`
    Jacobian is factorised in `Float32`, and the cut stays the one of the `Float16` iterate. A
    caller's `SVDFactorization` with no factor type and no cut gets the same; one with no factor
    type and a numeric `rtol` is kept, and raises a `MethodError` at `Float16`.
  - A SimpleSolvers-only option, such as `linear_solver_method` or `linesearch`, raises an
    `ArgumentError` that names its replacement.
  - A negative or NaN `f_abstol`, or a `max_iterations` below `min_iterations` (1 by default, so a
    cap of 0 or a negative cap), raises an `ArgumentError` when the integrator is built.

  The `ImplicitMidpoint` sub-integrations of the initial trajectory pass
  `solver = GeometricSolvers.Newton()` with `max_iterations = 1000`, the cap of SimpleSolvers'
  `Newton`, so they keep their cap of 1000 Newton steps; GeometricSolvers' default is 100.
- **The benchmark in `benchmark/` solves with GeometricSolvers.** Its four solver strategies are
  `GeometricSolvers.Newton(; linsolve = SVDFactorization(), globalization = G)`, with `G` one of
  `Static()`, `Backtracking()`, `StrongWolfe()` and `DogLeg()`, each with its GeometricSolvers
  defaults, in place of SimpleSolvers' `Newton` with three line searches and SimpleSolvers'
  `DogLeg`. The labels and their order stay, so the quick preset, the reports and the CSV columns
  are unchanged. In `benchmark/Project.toml`, `GeometricSolvers` replaces `SimpleSolvers`. The
  benchmark needs GeometricSolvers 0.1.5 or later, which the floor 0.1.9 gives: at `Float16`, the
  `SVDFactorization` that the network `initsolver` gives the factor type `Float32` is wider than
  the iterate. Before 0.1.5, a failed `Float32` factor or refinement, or two slow steps, made
  `Newton` factorise the Jacobian again in `Float16`, which raised a `MethodError` that
  `integrate` does not catch. Under 0.1.5, the six `Float16` cases of the quick harmonic
  oscillator preset raise no `MethodError` on any of the four strategies.
- **`SimpleSolvers` is no dependency of the package, its tests or its scripts.** It leaves
  `[deps]` and `[compat]` of `Project.toml` and `[deps]` of `test/Project.toml` and
  `scripts/Project.toml`; `scripts/Project.toml` gains `GeometricSolvers`. The method of
  `initsolver` that gave a caller's SimpleSolvers `Newton`, `QuasiNewton` or `DogLeg` the linear
  solve `SimpleSolvers.PivotedQR()` is gone, and `GeometricIntegratorsBase` 0.8 refuses a
  SimpleSolvers solver with an `ArgumentError`. `VISE_SOLVER_OPTIONS` of `experiments.jl` holds
  `max_iterations = 1000` only, because the default solver of `VISE` already searches the line
  with `Backtracking`.
- **The benchmark and the scripts read the outcome of a run on `GeometricIntegratorsBase` 0.8.**
  The status of a case of `benchmark/` and of `oga_sweep.jl` and `oga_double_pendulum.jl` is now
  the return code that the run writes into its solution (`sol.retcode`), in place of the return
  code of the last step from the removed `solverstate`: `ok`, `maxiter`, `stalled` and
  `linesearch_failed` as before, and `singular` and `nonfinite` for a run that a singular or a
  non-finite step ends. The return code is that of the first failed step, unless a later step
  ends the run, so a case whose earlier steps hit the cap and whose last step converges is now
  `maxiter`, where it was `ok`. The class `diverged`, the label of a `NonlinearSolverException`,
  is gone: no step throws one on `GeometricIntegratorsBase` 0.8. The `iterations` column is the
  iteration count of the last step that the run copies into the solution, which a callback of the
  run keeps. `newton_jacobian_rank.jl` reads the solver as `solver(int)` and the status of its
  last step from the same callback. The benchmark and the scripts name nothing that
  `GeometricIntegratorsBase` 0.8 removes.
- **The tests, the benchmark and the scripts run on `GeometricIntegrators` 0.23.** The `[compat]`
  bound of `GeometricIntegrators` is `0.23` in `scripts/Project.toml`, where it was `0.19`, in
  `benchmark/Project.toml`, which had none, and in `test/Project.toml`, where it is a new dependency.
  0.23 is the first `GeometricIntegrators` release on `GeometricIntegratorsBase` 0.9.
- **The package uses the run loop of `GeometricIntegratorsBase` 0.8 and later.** In `Project.toml`,
  the bound of `GeometricSolutions` goes from `0.6.7, 0.7` to `0.7.4, 0.8` and that of
  `GeometricEquations` from `0.21.5` to `0.21.11`. In `test/Project.toml`, `GeometricProblems` goes from
  `0.10` to `0.11.2`. The step of the network integrators and of `VISE` calls
  its `solve_step!` and returns the `GeometricSolvers.SolverStatus` of the solve, inferred as the
  concrete `SolverStatus{R}`; their `initsolver` takes the parameters of a step as its fourth
  argument and keeps the cut, the shift of `regularization_factor` and the cap of 1000. Six
  effects reach a caller:
  - A failed step solve is a status, not an exception. The run writes `retcode` and `stats` into
    the solution. Under the default `on_failure = :warn`, a `NONFINITE` or `SINGULAR` step ends
    the run with a warning, where it threw an exception, and a `MAXITERS`, `STALLED` or
    `LINESEARCH_FAILED` step warns and the run goes on; under `on_failure = :error` every failed
    status throws an `ErrorException`.
  - A `NaN` in the state ends the run with a warning and the `retcode` `Unstable`. The network
    integrators warned and went on, and `VISE` did not check.
  - `integrate(problem, method)` and `integrate!(sol, int, n₁, n₂)` of the network integrators and
    of `VISE` keep their return values `(sol, internal_values)` and
    `(sol, internal_values, each_step_solution)`, and run `GeometricIntegratorsBase`'s run with a
    callback that records the stage values of each step. The vectors hold one entry per step that
    the run copies into the solution, so a run that ends early returns the entries of its copied
    steps. Both take the keywords `on_failure`, `record` and `callback`; a caller's
    `callback(run, n, status)` is called after the entry of step `n` is recorded. `integrate` of
    an `EnsembleProblem` of these methods returns its solutions only.
  - The ShallowNet families have their own default `f_abstol`: `ShallowNet` 6e-13 / 5e-4,
    `ShallowNetReversible` 5e-13 / 2e-4, and `ShallowNetAutodiff` and
    `ShallowNetAutodiffReversible` 1.2e-14 / 2e-5 (`Float64` / `Float32`), each converted to the
    element type. Their solve stops at the floor of the residual (K16), which can lie above
    `GeometricIntegratorsBase`'s default `f_abstol = max(8, solversize)·eps(T)`: with that
    default, every measured run of `ShallowNet` and `ShallowNetReversible` ended `Stalled` or
    `InternalLineSearchFailed`, and `ShallowNetAutodiffReversible` ended `Stalled` on the coupled
    oscillator in `Float32` (`KNOWN_ISSUES.md` K50, which leaves the file). Each value lies above
    the largest floor measured with the default seed on the oscillator over 2 and 10 steps and the
    coupled oscillator over 3 steps, at `regularization_factor` 0 and 1e-5, and every run of these
    cases ends `Success` at it; the new script `scripts/default_tolerance_floor.jl` repeats the
    measurement. The measurement uses one ansatz, the ReLU³ activation with S = 4 neurons, R = 8
    Gauss nodes and the step 0.1; other activations and widths are not measured, and their floor
    can lie above the default. The values bound the 2-norm of the residual, GeometricSolvers'
    default stopping norm. With the seed `OGA1dNormalized()` or on 4 nodes, the solve of
    `ShallowNetAutodiff` can stop at a level of up to 1.2e-5 in `Float64`, above its default, and
    such a run ends without `Success` (`KNOWN_ISSUES.md` K53). At any other element type, `Float16`
    included, and for `DenseNet` and `VISE`, the default stays `GeometricIntegratorsBase`'s; a
    caller's `f_abstol` wins. A `DenseNet` run with the default options does not converge:
    `MaxIters` in `Float64`, `InternalLineSearchFailed` or `Stalled` in `Float32`, which
    `KNOWN_ISSUES.md` K52 records.
  - The solver holds the cut of a caller's `SVDFactorization` in the real type of the iterate,
    because `GeometricSolvers.init` builds it: a `rtol = 1e-3` on a `Float32` problem is held as
    `1.0f-3`.
  - `FreeKnotSpline` holds the solver `nothing`, its default. `GeometricIntegratorsBase` 0.8
    refuses `solver = nothing` for any other method whose cache has an `nlsolution`, so
    `FreeKnotSpline` has its own `initsolver` for it.
- **The cache of `DenseNet` has no field `X`.** `components!` copied a part of the unknowns into it
  on every call, in an order other than theirs, and nothing read it. The results of `DenseNet` do
  not change. This fixes K89.
- **The constructor of each network integrator warns when the parameters of the ansatz outnumber
  the conditions of the quadrature rule.** Per degree of freedom, `ShallowNet` and
  `ShallowNetAutodiff` have `3S` parameters, the two reversible methods `2S`, and `DenseNet` those
  of its network. A rule of `R` nodes gives `2R + 2` conditions, and `2R` for `ShallowNetAutodiff`
  and `ShallowNetAutodiffReversible`, whose network does not move the ends. The warning names the
  method and both counts, and each docstring gives its count. A count within the bound does not
  imply that the solve converges. This fixes K81.
- **`box_init_plain` draws its random numbers untyped and rounds the weights to the element type.**
  One seed gives the same network at every precision, up to that rounding, so a `DenseNet` with the
  seed `LSGD()` gives other numbers at an element type other than `Float64`. The `Float64` numbers
  do not change. This fixes K88.
- **The package allows GeometricSolutions 0.8**: `GeometricSolutions = "0.7.4"` becomes
  `"0.7.4, 0.8"`. The one breaking change of 0.8 is that `TimeSeries` loses the type parameter `N`,
  its number of steps. No code of this package names a parameter of `TimeSeries`, so nothing else
  changes.

### Fixed

- **Negative-step action sign in `FreeKnotSpline`.** Stage 3 knot descent now minimises
  `sign(h) * A`, so backward steps (`h < 0`) minimise the positive-definite action `|h| ∫ L dt`
  and preserve time-reversibility.
- **`ShallowNetReversible` and `ShallowNetAutodiffReversible` include the mirror-neuron chain-rule
  terms in `residual!`.** Both integrators enforce `W[2i] = -W[2i-1]` and
  `b[2i] = W[2i-1] + b[2i-1]` in `components!`, so differentiating the discrete action with respect
  to `W[2i-1]` and `b[2i-1]` adds `-∂/∂W[2i] + ∂/∂b[2i]` and `+∂/∂b[2i]` across the quadrature
  nodes (and the boundary terms of `ShallowNetReversible`, including `-dqdbr₀[2i] * p̄`). The
  residual now matches the `ForwardDiff` gradient of the discrete action to machine precision, for
  every activation; `test/nvi/reversible_variational_gradient.jl` checks it with `tanh` and `silu`,
  in one and two dimensions.
- **A `FreeKnotSpline` step whose knot reaches an end of the step drops it, in place of raising
  "the knots merged or left the step".** On a flat reduced action the descent drives a knot
  towards an end of the step: with `S = 2`, the Morse oscillator at `h = 0.5` ends at
  `τ = (0.302, 0.99929)`, and the perturbed pendulum at `h = 1` from `t = 9` at
  `τ = (4e-4, 0.701)`. Stage 4 converges there, and the step raised its error on the fixed gap
  `1e-3`. A knot is now dropped when two conditions hold together at the solution of stage 4:
  - the Jacobian of the full system is singular to working precision, smallest singular value at
    most `n ε σ₁`, so the step does not determine some knot;
  - a knot is degenerate: it lies within `2⁻⁸` (about `3.9e-3`) of an end of the step or of its
    neighbour, or outside the step, or its truncated cubic, whose largest value on the step is
    `|c| (1 - τ)³`, is at most `ε max|a|` in every degree of freedom, below the rounding of `q`.

  The internal functions `degenerate` and `undetermined` state the two; the Jacobian is formed
  only when a knot is degenerate.

  Singularity alone is not the test, because for a short step the Jacobian is singular to working
  precision with live knots too: its smallest singular value falls like `h⁸`. On
  `HarmonicOscillator` with its default parameters and `S = 2`, `σ_min/σ₁` is `3.3e-11`, `1.4e-13`,
  `5.3e-16` and `2.1e-18` at `h = 0.5`, `0.25`, `0.125` and `0.0625`. A test on singularity alone
  dropped live knots at `h ≤ 0.25`, up to every knot at `h = 0.0625`, which raised the error to
  that of the cubic step (`4.5e-13` against `6.1e-15` on `q̈ = -q` from `(0.5, 0)` over `[0, 4]`
  with `S = 4`) and doubled the cost per step. With both conditions, the errors on that fixture
  match those of `main` exactly for `S = 2` and `4` at `h = 0.25`, `0.125` and `0.0625`, with no
  warning, and the cost per step matches that of `main` within load noise.

  The gap `2⁻⁸` separates the two cases in the measured steps (`S = 2`, `4`, `6`; harmonic
  oscillator, pendulum, perturbed pendulum and Morse; `h` from 1 down to 0.0625): a knot at an end
  of the step or merged with its neighbour had a gap of at most `7.6e-4` (Morse at `h = 0.5`
  `7.1e-4`, perturbed pendulum at `t = 9` `6.9e-4`, Morse at `h = 0.25` with `S = 4` `7.6e-4`), a
  live knot a gap of at least `4e-2`. A step that the cubic solves exactly, such as that of a free
  particle, has `c = 0` and is caught by the contribution test.

  A step that drops a knot warns, solves stages 2 to 4 again with one knot fewer, down to the
  cubic step of stage 1, and stores each dropped knot in `nlsolution` as `τ = 1` with `c = 0`, the
  same spline. The two steps above are the one-knot steps, whose endpoint errors against RK4 are
  `4.3e-8` and `6.7e-12` in `q`, the errors that the two-knot point with the knot at the end had
  too. A step that keeps its knots gives the same result as before. A step that the cubic solves
  exactly drops every knot and is the cubic step.
- **The docstring of `FreeKnotSpline` states that a step too long for the problem lies outside
  the method's range and raises "the reduced action has no minimum in z".** Where the potential
  grows without bound, the action with fixed endpoints is unbounded below, and a long step finds
  no minimum within reach of its start: the Morse oscillator with `S = 2` at `h = 2`. No
  globalisation of the inner solve converges there, which `KNOWN_ISSUES.md` K62 records with the
  measurements; a new test checks the error.
- **The sub-step predictor of `IntegratorExtrapolation` and `VISE` integrates each step at its own
  time.** It integrates the step from `t₀ = t − h` to `t`, with each sub-step at its absolute time.
  In 0.6.1 it integrates every step on `[0, h]`, whatever the time of the step. For a
  time-dependent Lagrangian this corrects the initial trajectory, the OGA labels and the momentum
  seed of `IntegratorExtrapolation` (`ShallowNet`, `ShallowNetReversible`, `ShallowNetAutodiff`,
  `ShallowNetAutodiffReversible` and `DenseNet`) and the initial guess of `VISE`, so their
  starting points, and a solve that depends on them, differ from 0.6.1. An autonomous problem is
  unchanged. `test/nvi/network_integrator_core.jl` checks it.
- **The default SVD cut of the network integrators and `VISE` is `eps(T)^(2/3)`, 3.7e-11 in
  `Float64`, in place of `√eps(T)`.** The cut `√eps` dropped directions that the root needs.
  `ShallowNet` with ReLU³, `S = 6` and Gauss–Legendre of 6 nodes on the oscillator (`h = 0.25`, 40
  steps, no shift) ended 6 steps `LINESEARCH_FAILED` at a residual norm of 1.6e-7 to 1.9e-6, at
  rank 7 to 8 of 19; `VISE` with the single cosine on the perturbed pendulum (`h = 0.5`, 50 steps)
  ended steps 32, 33, 45 and 46 `STALLED` at 1e-9 to 5.5e-9, at rank 3 of 4. With the new cut
  both runs converge on every step, and `S = 4` keeps its rank 5 of 13. A caller's cut wins. The
  cut also changes runs that do not converge either way: on the perturbed pendulum
  `ShallowNetAutodiffReversible` with `silu` now converges, and `ShallowNetReversible` with `silu`
  stops at a higher residual (`KNOWN_ISSUES.md` K54, K55). With a shift
  (`regularization_factor = 1e-5`) the `S = 6` run still ends steps `MAXITERS`: at
  `max_iterations = 120`, the cap of the benchmark harness (#163), steps 1 and 36, at 5.0e-5 and
  1.2e-6; at the default 1000, step 36, at 1.2e-7. With the cut `√eps` and the shift, 6 steps end
  `LINESEARCH_FAILED` at either cap (`KNOWN_ISSUES.md` K64). No cut converges every measured
  solve: the `tanh` fixture of the symplecticity test of `ShallowNetAutodiffReversible` converges
  at the cuts `√eps` and 1e-8 and at none from 5e-9 down, so that test passes `√eps` as its
  solver's cut (`KNOWN_ISSUES.md` K63).
- **`VISE` sets a default `f_abstol` of 1e-13 in `Float64`.** It kept
  `GeometricIntegratorsBase`'s `8 eps(T)`, below its residual floor of 2e-15 to 1e-14, so a
  converged step could end `STALLED`: step 48 of the perturbed-pendulum run above, at 2.2e-15. The
  new value is ten times the largest measured floor. No floor is measured at another element
  type, which keeps `GeometricIntegratorsBase`'s value. A caller's `f_abstol` wins.
- **`VISE` starts step 1 from `init_w` at a large initial time, for either sign of the timestep.**
  The first-step test of `initial_guess!` is `abs(sol.t - t₁) ≤ 4 * eps(max(abs(t₀), abs(h)))`,
  with `t₀` the initial time of the problem and `t₁ = t₀ + h`. The test of the first-step
  detection under `### Changed` used a tolerance of `|h| √eps(T)`, relative to `h` alone, and
  missed step 1 once `|t₀|` is large against `|h|`: at `t₀ = 1e9` and `h = ±0.1` in `Float64`,
  `sol.t - t₀ - h` is 2.4e-8, above the tolerance 1.5e-9. Step 1 then started Newton from the
  zero-initialised previous-step parameters of a fresh cache in place of `init_w`, and with the
  default `reset_threshold = Inf` nothing else resets them. Only that unreleased detection is
  affected: 0.6.1 recognised step 1 at a large `t₀` for positive `h`. The new tolerance follows
  the error of the two times. The time grid of the solution is a Julia `range`, which adds the
  decimal values that `t₀` and `h` round from and rounds once, while `t₀ + h` rounds the binary
  sum once; the two differ by at most 3 ulp of the larger operand (2 ulp at most in 4·10⁶ random
  `Float64` and `Float32` cases), and the bound adds one ulp for the twice-precision sum of the
  range. Step 2 lies `|h|` away, far outside it. The testset `first step at t₀ = 1e9, h = $h`, for
  `h` in `(0.1, -0.1)`, in `the restart rule` of `test/vise/vise_unit.jl` checks the start of
  the step solve; it fails 4 assertions without the fix, with a start vector of zeros.

### Documentation

- **The API reference is on four pages of its own**: the network integrators, the other integrators,
  the greedy algorithm and plotting. Before, all docstrings were on the home page, which reached
  Documenter's size limit of 200 KiB. A link from outside to a docstring on the home page, such as
  `/dev/#NonlinearIntegrators.OGA`, no longer reaches its target; the docstring is at
  `/dev/api/greedy_algorithm/#NonlinearIntegrators.OGA`. This fixes K22.
- The docstring of `ShallowNetAutodiffReversible` states that the ReLU³ activation needs a
  quadrature of at least 8 Gauss–Legendre nodes. With 4 nodes the step solve stops at a residual
  that falls with the step, the error of the quadrature, above the default `f_abstol` of 1.2e-14,
  which was measured with 8 nodes.
- **The example under "Getting started" of the documentation runs as written, and every step ends
  `Success`.** It loads `GeometricIntegrators`, which exports `integrate`, and uses ReLU³ with 4
  neurons on 5 Gauss–Legendre nodes, 12 parameters against 12 conditions, with the default solver
  options. Before, `integrate` was not in scope, and with it in scope the `tanh` steps with 8
  neurons did not converge. The page states that a smooth activation can stop above the tolerance
  and that `sol.retcode` shows it. This fixes K80.
- The docstring of `TemporalELM` states that with `:chebykan` and `r` features, all kept by the rank
  cut, the trial space is the polynomials of degree `r + 1`, so the step is that of the continuous
  Galerkin variational integrator of that degree, 7 for the default `r = 6`. This fixes K82.
- The docstring of `ShallowNetAutodiff` gives its ansatz `(1 - t) q̄ + t q + t (1 - t) N(t)`, which
  differs from the `N(t)` of `ShallowNet`. Before, it called the ansatz identical to that of
  `ShallowNet`. This fixes K87.
- The docstrings of `ShallowNetAutodiff` and `ShallowNetAutodiffReversible` say what `Success`
  states: a stopping test of the solver held in each step. It states nothing on the accuracy of the
  step, and does not identify which of several solutions the solve reached. For
  `ShallowNetAutodiffReversible` with `regularization_factor = 0`, the second solution is a flat one,
  where all inner weights are zero and the two amplitudes of each mirrored pair are equal, so the
  step is that of the quadratic Galerkin method; a step whose neurons are all switched off is a
  further solution, with the error of the linear step. This fixes K74.
- The docstring of `ShallowNetAutodiffReversible` and the message of its constructor for an odd
  number of neurons no longer say that a mirrored pair shares one output weight. Each neuron has its
  own (K56, which stays open for the OGA pages).
- The examples in the docstrings of `ShallowNet` and `DenseNet` have fewer parameters than
  conditions: 4 neurons on 8 nodes, and a 3×3 network on 10 nodes.
- The docstring of `OGA1d` and the OGA pages on the algorithms and the studies say that normalising
  before selection steers the Newton solve into a different basin. They no longer call that basin
  worse.
- In `scripts/`, the docstring of `reference_solution` states order 16 for `Gauss(8)`, where it
  stated order 8 (K90), and the description of `:perturbed_pendulum` states that the term `A q q̇`
  is a total derivative, so only `A² q²/2` changes the equation of motion, and that `A q q̇` sets the
  initial velocity `p0 - A q0` (K91).
- `KNOWN_ISSUES.md` gives each ID to one entry: the two entries on `VISE` and the coupled oscillator
  that shared K52 and K53 with other entries are K71 and K72. K6, K10, K12, K15, K18, K19 and K20
  leave the file, because the code that they describe is fixed or removed. K7 and K21 keep only
  their open half: the unused penalty `λ` of `mae_loss`, and the two spellings in
  `update_solution!`. K73 to K96 are new: K73 to K91 from an audit of the seeds, the solver
  outcomes, the documentation and the benchmark scripts, K92 on the sign of the bias that
  `box_init_plain` returns, K93 and K94 on two false comments, K95 on a loose accuracy bound of a
  test, and K96 on a stale anchor in K48.

### Tests

- **Allocation assertions read through `min_allocated` in `test/helpers/allocations.jl`.** The
  helper warms `f(args...; kw...)` once behind a function barrier and returns the minimum of `n`
  (default 5, positional so it never collides with a keyword of `f`) subsequent `@allocated`
  readings, rejecting `n < 1` with an `ArgumentError` before warm-up. All nine allocation
  assertions in `test/quality/inference_and_allocations.jl` (replacing the six averaged-loop
  readings and the `oga_fit` sample comprehension) and `test/nvi/dispatch_variants_unit.jl`
  (replacing the two single readings) now measure through `min_allocated`, leaving zero bare
  `@allocated` or `@allocations` calls inside `@test` or `@test_broken`. Single-call
  `min_allocated` readings pass every existing residual (`0 B` against the `32 B` ceiling) and
  initial-guess (`0 B`–`15 552 B` against each budgeted method's ceiling) assertion on Julia
  1.13.5 under `--check-bounds=auto`, and `test/quality/inference_and_allocations.jl` adds unit
  tests for `min_allocated` covering positive and zero controls, `n < 1` rejection before
  calling `f`, warm-up exclusion, spike rejection (including a spike on the final reading),
  explicit `n`, and keyword forwarding (including a keyword named `n`). Removing the
  `(@allocated for _ in 1:n ... end) ÷ n` syntax makes `KNOWN_ISSUES.md` K33 obsolete, so K33
  leaves the file (`fatou lint` 1.0.1 reports zero findings on all three changed test files).
- **The order control of `TemporalELM` with an inconsistent basis is basis-covariant and negates
  the order criterion.** In `test/elm/temporal_elm_unit.jl`, the control perturbs `inconsistent.Φτ`
  by `0.1 .* (m.basis.Φ' * w)'` instead of the constant offset `0.1`, breaking the consistency
  condition `Σⱼ wⱼ Φτ[j, m] = 0` covariantly under orthogonal rotations of the basis so the
  test no longer depends on the singular vectors returned by the SVD. It also asserts
  `all(isfinite, orders_inc)` and `any(p -> abs(p - 2) ≥ 0.1, orders_inc)` in place of
  `all(p -> abs(p - 2) ≥ 0.1, ...)`, negating the second-order criterion without requiring both
  step-size ratios to leave `[1.9, 2.1]` at once and failing on non-finite results.
- **The symplecticity of the ReLU³ steps is tested with a control that fails.** The testset
  `ReLU³ symplecticity with a control` in `test/nvi/reversible_variational_gradient.jl` runs one
  step of `PerturbedPendulum` at `h = 0.4` with 4 neurons, for `ShallowNet` and
  `ShallowNetReversible` on 4 Gauss–Legendre nodes and `ShallowNetAutodiffReversible` on 8. Every
  solve ends `Success`, and `|det J − 1|` is within the bound of the `silu` and `tanh` cases, about
  1.9e-9; the same map with `0.999 p` in place of `p` has a defect of 1e-3 and exceeds it. Before,
  `ShallowNet` and `ShallowNetReversible` had no such test, and that of
  `ShallowNetAutodiffReversible` had no control. This fixes K86.
- **The documented example and the polynomial space of `TemporalELM` are tested.** The new file
  `test/integration/documentation_example.jl`, in the group `core`, reads the code block from
  `docs/src/index.md`, runs it, and compares `q` with `cos(√½ t)`. It fails on the old page. A
  testset of `test/elm/temporal_elm_unit.jl` compares one step with `:chebykan` and 3, 5 and 6
  features with one step of `CGVI` of degree 4, 6 and 7 on the same 8 nodes: they agree to
  `32 eps(T)` in `Float64` and `Float32` (at most `4 eps(T)` measured), and `CGVI` of degree 7
  differs from the steps with 3 and 5 features in `Float64`. No test covers the removal of the
  unread field of K89, because it changes no result.
- **Standardised `ExplicitImports` quality tests for the package and its `NonlinearIntegratorsPlots`
  extension.** Added `test/quality/explicit_imports.jl` in the `core` group (with `ExplicitImports`
  `1.15` in `test/Project.toml`), running `test_explicit_imports` on `NonlinearIntegrators` and on
  `NonlinearIntegratorsPlots` with owner-annotated ignore lists for non-public symbols. Removed 16
  stale explicit imports from `src/NonlinearIntegrators.jl`, switched `import` of `problem` to
  `GeometricEquations`, and switched qualified accesses to `problem` and `compute_vectorfields!` in
  `src/nvi/network_integrator_core.jl` to their owning module `GeometricEquations`.
- **Minimal-width `ReLU³` shallow-network integrators are tested for collapse to cubic Galerkin
  (`CGVINodal`).** The new file `test/integration/relu3_cgvi_collapse.jl`, in the group `core`,
  verifies on a 20-step `HarmonicOscillator` (`m = 1.7`, `k = 0.85`, `q₀ = [0.6]`, `p₀ = [0.35]`,
  `h = 0.8`) that `ShallowNet` (`S = 4`, `ReLU³`, `R = 4` and `8`) and `ShallowNetReversible`
  (`S = 4`, `ReLU³`, `R = 8`) end `ReturnCode.Success` at `Float64` and match
  `CGVINodal(Lagrange(nodes(LobattoLegendreQuadrature(Float64, 4))),
  GaussLegendreQuadrature(Float64, 4))` within `tol = 20 * 6e-13 = 1.2e-11` (from `ShallowNet`'s
  default `f_abstol`), with measured maxima of `1.67e-15`–`2.89e-15` in `q` and
  `1.80e-15`–`2.89e-15` in `p` (Julia 1.13.5, `GeometricIntegrators` 0.21.2,
  `GeometricIntegratorsBase` 0.8.4). `CGVI` on four Gauss–Legendre nodes completes all 20
  accepted steps (`stats.naccept == nsteps`, with `retcode` unasserted because its default
  `f_abstol = 8 eps(Float64)` can end `ReturnCode.Stalled` just above that floor) and agrees with
  `CGVINodal` within `2.75e-15` in `q` and `3.94e-15` in `p`, while `CGVINodal`'s discretisation
  error against the exact flow (`1.25e-6` in `q`, `1.34e-6` in `p`) sits far above `tol`, so the
  bound isolates ansatz-space equivalence on `ℙ₃` rather than proximity to the analytic solution. As
  a negative control, widening to `S = 5` (`ReLU³`, `R = 8`) still ends `ReturnCode.Success` on
  every step yet fails the same bound in both `q` (`3.05e-8`) and `p` (`3.83e-8`).
  `test/Project.toml` adds `GeometricIntegrators` as a test-only dependency.
- **The solver defaults are tested on runs that converge only with them.** In
  `test/nvi/network_integrators_unit.jl`, one step of the `S = 6` `ShallowNet` run above ends
  `SUCCESS` below its `f_abstol` of 6e-13 (with `√eps`: `LINESEARCH_FAILED` at 6.7e-7), and 10
  steps of `ShallowNetAutodiffReversible` with ReLU³ and 8 nodes on the perturbed pendulum end
  `SUCCESS`. In `test/vise/vise_unit.jl`, the 50-step `VISE` run above ends `SUCCESS` on every
  step; it fails with the old cut and with the old `f_abstol`. The tests of the held cut and of
  `VISE`'s default `f_abstol`, and that a caller's `f_abstol` wins, assert the new values. The
  test "each coordinate of the coupled oscillator follows the flow on each step" of
  `test/vise/nested_symbolic_basis.jl` compares each coordinate with the flow, within half of the
  exact displacement of `q₂` on step 1, in place of checking only that it changes: a `q₂` that
  moves away from the flow passed the old check while the defect of `KNOWN_ISSUES.md` K72 stays.
- **`ShallowNetAutodiffReversible` is tested for symplecticity at fixtures where every Newton
  solve converges.** The testset `ShallowNetAutodiffReversible symplecticity` in
  `test/nvi/reversible_variational_gradient.jl` runs one step of `PerturbedPendulum` with `S = 4`
  and Gauss 2 (`silu` at `h = 0.4`, `tanh` at `h = 0.2`), asserts that every Newton solve ends
  `Success`, and checks `|det J − 1|` of the one-step map, its symplecticity defect in one
  degree of freedom. `J` is a central difference with step `ε = 1e-4`. The bound is
  `e Σ|Jᵢⱼ| + 6e²`, where `e` is the largest entry of the difference to the central difference
  with step `2ε`, an estimate of the error of `J` that includes the solver tolerance and the
  round-off of the solves. The measured defect is 1.5e-10 against a bound of 1.9e-9 for `silu`, and
  5.0e-11 against 9.3e-10 for `tanh` (Julia 1.13.5, `GeometricIntegratorsBase` 0.8.2). The map is
  symplectic only for a converged step, so the `Success` assertion is part of the property. With a
  `residual!` that omits the mirrored chain-rule terms, the same fixtures end `MaxIters`, so the
  assertion on the outcome fails; the bound on the defect alone does not tell the two residuals
  apart, because unconverged solves enlarge `e` as well. The gradient testset in the same file
  checks the residual against the `ForwardDiff` gradient of the discrete action.
- **`NestedSymbolicBasis` and `VISE` on one `θ` are tested.** The new file
  `test/vise/nested_symbolic_basis.jl`, in the group `core`, runs in `Float64` and `Float32`. A
  shared chain and two chains per degree of freedom reproduce `CoupledHarmonicOscillator` with
  `k = 0` over 1 and 5 steps, below `1e-12` and `1e-5`, with the element type kept and every step
  `SUCCESS`, and the two forms agree to `1e-12` in `Float64`. The residual `b[1:S]` equals the
  `ForwardDiff` gradient of the discrete action on the coupled problem, `θ` follows `flatten(ps)`
  with a readout block that enters `q` linearly, the per-DOF Jacobians are zero outside each
  chain's block, and each wrong shape throws its own error. On the coupled problem with its
  default `k = 1`, two steps of the one chain per degree of freedom, from the exact weights of the
  decoupled problem, move `q₁` on each step; that `q₂` moves too is a `@test_broken`, because
  `VISE` reports `SUCCESS` while `q₂` stops (`KNOWN_ISSUES.md` K72, which predates this release).
  `test/vise/vise_unit.jl` runs its
  accuracy testset in `Float32` too, and its new testset `the restart rule` checks the start of
  the step solve: `init_w` on the first step and after a drift of more than 1 from it, else the
  previous step's `θ`.
- **The testset `dense_newton` covers the new stop rules.** In
  `test/free_knot/free_knot_spline_unit.jl`, it gains tests of the best iterate under the floor,
  the inclusive edge of the floor, the max norm of the floor in two dimensions, the max-norm stop,
  the absolute stop, a rank-deficient consistent system (the root is the minimum-norm one), a
  non-finite residual, a NaN, negative, zero or infinite `tol`, a negative `iterations` from the
  root and off it, and that the start is not mutated.
- **The knot-drop rule of `FreeKnotSpline` is tested at its boundaries and at small `h`.** In
  `test/free_knot/free_knot_spline_unit.jl`, unit tests of `degenerate` put each clause at its
  exact boundary, and tests of `undetermined` check both conditions and each alone. The testset
  "live knots at small h are kept: oscillator, h = 0.0625" asserts that the step logs no warning,
  that its knots are live, and that its errors against the closed form are below
  `64 · 8 eps(0.5) = 5.7e-14`, and that the cubic step exceeds that bound, so the test fails for a
  rule that drops live knots. The file re-enables all log levels at its top:
  `test/helpers/testsetup.jl` disables the levels up to `Warn` process-wide, and the earlier files
  of the slow group include it, which made the `@test_logs` of this file capture nothing in CI.
- **Each method type of the package keeps the contract of `AbstractMethod`.** The new file
  `test/quality/interface.jl`, in the group `core`, checks
  `isempty(GeometricBase.interface_violations(m))` on one instance of each of the seven method
  types: `ShallowNet`, `ShallowNetAutodiff`, `ShallowNetReversible`,
  `ShallowNetAutodiffReversible`, `DenseNet`, `VISE` and `FreeKnotSpline`, built at `Float64` as
  `integration/methods_smoke.jl` and `free_knot/free_knot_spline_unit.jl` build them, with no
  integration. A type with a constructor of no
  argument is checked on that instance too; no type has one now. A second testset walks the
  subtypes of `AbstractMethod` and fails for each method type of the package without an instance,
  so a new method type needs one. `test/Project.toml` gets `InteractiveUtils`, for `subtypes`.
- **The tests of a caller's SimpleSolvers solver are gone with the method they tested.**
  `test/nvi/network_integrators_unit.jl` no longer builds an integrator with a SimpleSolvers
  solver; it reads the options of the default solver as
  `GeometricIntegratorsBase.solver(int).options`, and `test/vise/vise_unit.jl` reads `VISE`'s cap
  the same way.
- **The outcome of a run on `GeometricIntegratorsBase` 0.8 has its own file.** The new file
  `test/integration/step_outcome.jl`, in the group `slow`, checks the `retcode` and the `stats`
  of a converging `VISE` run and of `ShallowNet` runs in `Float64` and `Float32`, the status type
  of each step, a capped `VISE` run under `on_failure = :warn` and `:error`, that `record`,
  `on_failure` and a caller's `callback` reach the run, that the callback sees the entry of its
  step recorded, that each entry holds the values of its own step, and a `FreeKnotSpline` run
  without a solver; `test/free_knot/free_knot_spline_unit.jl` checks the outcome of
  `FreeKnotSpline`: the status that `worst_status` selects, a converged and a capped step, and a
  step that drops a knot. Its testset of a collapsed step without the descent starts the harmonic
  oscillator from `q = 0.5`, `p = -0.3` with `h = 1` and three knots, in place of `p = 0` with
  `h = 0.5` and four: round-off decided whether the old start dropped a knot, and the testset
  failed on Linux aarch64. The `Float16` end-to-end test of
  `test/nvi/network_integrators_unit.jl` asserts that its run throws nothing and writes a
  `retcode`, in place of accepting a `SingularException` or an exception of the solver, and
  `SOLVER_GAVE_UP` leaves the test helpers. The assertions on a caller's cut read it in the real
  type of the iterate.
- **The default `f_abstol` of each network integrator and of `VISE` is tested.** The new testset
  `the default f_abstol` of `test/nvi/network_integrators_unit.jl` checks the `f_abstol`,
  `f_reltol`, `min_iterations` and `max_iterations` of `default_options` and of the solver of a
  `GeometricIntegrator` for the five network integrators and `VISE` in `Float64` and `Float32`
  and for `ShallowNet` in `Float16`, and that a caller's `f_abstol` reaches the solver of each
  ShallowNet family. In
  `test/integration/step_outcome.jl`, the `ShallowNet` runs that assert `Success` pass no
  `f_abstol`, a new testset runs each ShallowNet family with the default options in `Float64` and
  `Float32` and asserts `Success` on both steps, and the capped `ShallowNet` runs pass
  `f_abstol = 0.0` beside `max_iterations = 1`, because the first Newton iterate of each step
  meets the new default. The new testset also asserts that the error of q at the end of the
  2-step run against the exact solution lies below
  `10 · n · A · ((3!)²/(6!·7!)·(ωh)⁷ + eps(T))`: the step error of the Galerkin variational
  integrator of degree 3, whose step map is the [3/3] Padé approximant of exp(iωh), plus a
  rounding error of `eps(T)` per step.
- **The refused Hermite option, the parameter count and the draws of `box_init_plain` are tested.**
  `test/nvi/network_integrator_core.jl` asserts the `ArgumentError` for the five network integrators
  with the default guess and with four guesses that give no trajectory, through
  `GeometricIntegrator`, `integrate` and an ensemble, and the warning on each side of the bound and
  at equality. `test/nvi/densenet.jl` asserts that the `Float32` and `Float16` draws are the rounded
  `Float64` ones for 20 seeds. The accuracy guard of `ShallowNetAutodiff` in `Float64` takes the
  bound 1e-8 in place of 1e-4.

## [0.6.1] — 2026-11-15

### Changed

- **`GeometricSolutions` 0.7 is admitted.** In `Project.toml`, the `GeometricSolutions` bound goes
  from `0.6.7` to `0.6.7, 0.7`. The one breaking change of 0.7, a fifth type parameter `tsType`
  of `EnsembleSolution`, does not reach the package: nothing here uses `EnsembleSolution`, and the
  package does not re-export `GeometricSolutions`. No other project file changes: the bounds of
  `test/Project.toml` (`GeometricProblems` `0.10`), `scripts/Project.toml`
  (`GeometricIntegrators` `0.19`) and the root `GeometricIntegratorsBase` `0.7` already admit the
  releases that accept `GeometricSolutions` 0.7.

## [0.6.0] — 2026-11-14

### Breaking

- **The dependency set moves to the KernelAbstractions 0.10 releases.** A compat-only change: no
  source, test, script or documentation file changes. In `Project.toml`, `AbstractNeuralNetworks`
  goes from `0.9.1` to `0.10`, `GeometricOptimizers` from `0.9` to `0.10`,
  `SymbolicNeuralNetworks` from `0.9` to `0.10` and `GeometricIntegratorsBase` from `0.6.9` to
  `0.7`. Two floors follow from these releases: `NeuralNetworkParameters` goes from `0.5` to
  `0.5.3`, which `GeometricOptimizers` 0.10 requires, and `Symbolics` from `7` to `7.0.2`, which
  `SymbolicNeuralNetworks` 0.10 requires. In `test/Project.toml`, `GeometricProblems` goes from
  `0.9.1` to `0.10`, and in `scripts/Project.toml`, `GeometricIntegrators` goes from `0.18.6` to
  `0.19`, the first release on `GeometricIntegratorsBase` 0.7. It is breaking
  because the public API takes and returns types of these packages: an environment that holds
  `AbstractNeuralNetworks` 0.9, `GeometricIntegratorsBase` 0.6 or `KernelAbstractions` 0.9 cannot
  install this release. The breaking changes of these releases do not reach the package:
  - `AbstractNeuralNetworks` 0.10 no longer exports `GPU`, which nothing here uses. `CPU()`, the
    default `backend` of `ShallowNetBasis` and `DenseNetBasis`, is now the POCL backend of
    KernelAbstractions 0.10, so the backend type parameter of a basis changes; the basis only
    stores it. `NeuralNetwork(NN)` still draws `Float64` parameters on `CPU()`.
  - `GeometricOptimizers` 0.10 refuses a non-`isbits` element type in its kernel-backed
    structured-matrix operations. The seeding fits optimise a flat parameter vector, and every
    element type the package supports is `isbits`.
  - `GeometricIntegratorsBase` 0.7 exchanges `SymplecticEulerA` and `SymplecticEulerB`, which
    nothing here uses.
  - `GeometricProblems` 0.10 changes `LinearWave`, which nothing here uses.

  The `SimpleSolvers` floor stays at `0.14.2`, which `GeometricOptimizers` 0.10 also requires; the
  comment above it in `Project.toml` now names 0.10.

### Tests

- **The test-only dependencies have lower bounds that the suite passes at on Julia 1.12.** The
  Downgrade job resolves `Project.toml` and `test/Project.toml` together at their lower bounds and
  runs the suite there, and a test dependency without a `[compat]` entry resolves to its oldest
  release. In `test/Project.toml`:
  - `JLD2` gets `0.4.55, 0.5.12 - 0.6`. Without an entry it resolves to 0.4.28, which fails to
    precompile on Julia 1.12. The releases excluded below 0.4.55 and 0.5.12 that were tried fail
    to precompile or deadlock in `load`, so `scripts/archives.jl` cannot write and read an archive.
  - `SafeTestsets` gets `0.1`, the release the suite runs with.
  - `Aqua` goes from `0.8` to `0.8.18`. 0.8.17 is the first release whose persistent-tasks check
    gives its precompilation subprocess the versions that the test process has loaded. Earlier
    releases resolve the subprocess's environment anew: at the lower bounds it then gets newer
    versions, such as `ForwardDiff` 1.4.7 against the loaded 1.0.0, and in the Downgrade job it
    failed to load them ("done.log was not created, but precompilation exited"). With 0.8.0 that
    subprocess also cannot load `Pkg` under `Pkg.test`, because `@stdlib` is not on its load path.
    0.8.17 in turn errors in the Downgrade job, whose manifest lists `ChangesOfVariables`, a weak
    dependency of `LogExpFunctions` 0.3.29, in its `[deps]`: "Unable to locate
    `ChangesOfVariables`". 0.8.18 is the first release that passes there.
  - `JET` goes from `0.10` to `0.10.1`. 0.10.0 throws "unhandled LimitedAccuracy" in its
    captured-variable pass on the `ShallowNetAutodiff` cases of `test/quality/jet.jl`.
  - `BFloat16s` goes from `0.6` to `0.6.1`. 0.6.0 uses the native `bfloat` type on aarch64 with
    LLVM 18, and LLVM aborts on `-(::BFloat16)` in the `network_inputs` testset.

## [0.5.1] — 2026-11-02

### Fixed

- **`DenseNet`'s seeding fits train at the precision of the integrator** (K37 of
  `KNOWN_ISSUES.md`, relates to #135). `densenet_training_fit` and `densenet_lsgd_fit` built their
  network with `NeuralNetwork(NN)`, which draws `Float64` parameters, so at `Float32` the fit ran
  in `Float64` and only its result was converted. They now build it at the element type of the
  network inputs, which is the integrator's. The element-type assertion of
  `test/nvi/densenet.jl` passes at `Float32`, where it was `@test_broken`.
- **The network integrators can be built at `BFloat16`.** The shared constructor built the
  `extrapolation_substep + 1` warm-start nodes as the step range
  `zero(T):(one(T) / n):one(T)`, whose length depends on the round-off of its step. At `BFloat16`
  that range raises `rem not defined for BFloat16` with BFloat16s alone, and where the type has a
  `rem` and an `Integer` conversion it has the wrong length at many `n`, so every `ShallowNet`,
  `ShallowNetAutodiff`, their reversible variants and `DenseNet` failed in the constructor. The
  nodes are now `range(zero(T), one(T); length = n + 1)`, which has `n + 1` nodes from 0 to 1 at
  every element type; at `Float16`, `Float32` and `Float64` they are bit-identical to before.
  `extrapolation_substep = 0` now raises an `ArgumentError` in the constructor (one node cannot
  span 0 to 1), where it built a single `NaN` node.
  `test/integration/methods_smoke.jl` checks the nodes at those three types and at `BFloat16`,
  where the old constructor fails; `BFloat16s` is a new test-only dependency for it.

### Tests

- **A test counts the `ParameterLayout`s that `DenseNet`'s `components!` builds, and asserts none**
  (K38). Building a layout per evaluation gives the same values as reading the cached one, so no
  coefficient test could tell them apart. The test adds a counting method of `parameterlayout` for
  the type of the cached parameters for one testset, and deletes it after.
- **A test reaches the early exit of the `Adam` seeding fit** (K39). A network of the basis' layer
  shapes with `zero` activations has zero output and zero gradient, so with labels of `1e-9` the
  loss stays below the threshold of `5e-8` and the fit stops after one pass.

## [0.5.0] — 2026-11-01

The package can plot its own integrators, and the experiment suite that drives them lives in this
repository. It had no `ext/` directory and no `[weakdeps]` at all until now, so every figure ever
made from a `VISE` or `ShallowNet` run was made by a script carrying its own Makie code — and those
scripts sat in a talk directory, all carrying much the same code.

### Breaking

- **Julia 1.12 is the floor**, from 1.11 (see *Changed*). A caller on Julia 1.11 can no longer
  install this version.
- **The dependency set moves to `GeometricBase` 0.15 and the releases built on it** (see *Changed*
  for the table): `GeometricOptimizers` 0.9, `NeuralNetworkParameters` 0.5, `AbstractNeuralNetworks`
  0.9.1, `SymbolicNeuralNetworks` 0.9, `SimpleSolvers` 0.14.2, `GeometricSolutions` 0.6.7. An
  environment that holds an older release of any of them does not resolve this version.
- **The internal helpers `flatten_params` and `flatten_params!` are gone**; a caller that reached
  them qualified uses `NeuralNetworkParameters.flatten` and `flatten!` (see *Changed*). No exported
  name is removed or renamed; `FreeKnotSpline` is new.

### Added

- **`FreeKnotSpline(S)`, a variational integrator on a cubic spline with `S` free knots per
  step.** The ansatz is an explicit cubic plus `S` truncated cubics `cᵢ(t − τᵢ)₊³` with shared
  knots, and the action is integrated with Gauss 4 on each piece between knots. This is the
  shallow ReLU³ network without its three rank deficiencies (the scaling gauge, the collapse onto
  a cubic, and quadrature on the whole step). Plain Newton reaches its accurate stationary point
  only from uniform knots, so each step solves the cubic step, minimises the action with fixed
  endpoints over the knots, and finishes with Newton on the full system. After that solve the
  step raises an error if a knot ends closer than `1e-3` to a neighbour or to an end of the
  step, since the knots have then merged or left it. The descent accepts a step on Armijo or,
  where the reduced Hessian is positive definite, when the reduced gradient halves: near a zero of
  `q` the gain of the knots is below the round-off of the action, and with Armijo alone a step
  collapsed onto the cubic.

  On the harmonic oscillator at `h = 0.5`, `S = 4`, the endpoint error is `9.6e-14` after one
  step, against `5.9e-10` for the cubic step, and the energy error is at most `3.2e-13` over 200
  steps. On the pendulum the first step's error is `9.2e-14`. In the prototype, the descent
  reached the same point from the uniform knots and from the raw, normalised and orthogonal
  greedy seeds in 48 of 48 cases, and plain Newton in 8. Each step allocates and runs nested
  ForwardDiff (12 ms per step in the 200-step oscillator run), and the step does not use the
  framework's nonlinear solver. New manual page "Free-Knot Spline
  Integrator"; scripts `free_knot_descent.jl` and `free_knot_spline_study.jl`.

- **`ext/NonlinearIntegratorsPlots.jl`, this package's first extension**, on a `Makie` weakdep.
  **Two** plot functions and a theme, in a `NonlinearIntegrators.Diagnostics` submodule:

  | | |
  |:--|:--|
  | `plot_solution` | *several* integrators of one problem in one figure — `q(t)`, `p(t)` and the relative Hamiltonian error, with the **continuous** solution between the discrete steps drawn through them |
  | `plot_convergence` | *several* error series against the time step, with a reference slope per order |
  | `plot_theme()` | the shared Makie theme, for the caller to `set_theme!` |

  Two and not more, because two is what `GeometricProblems` is missing. A phase portrait, a
  trajectory or a set of traces are the per-problem recipes there; one method's error against its
  expected order is that package's own `plot_convergence`. Reimplementing either here would be a
  second thing to keep right. What is left is the pair those cannot express — no `GeometricProblems`
  recipe takes more than one solution, none knows about `integrate`'s second return value, and its
  `plot_convergence` draws one series against one slope, which cannot show a neural family against a
  polynomial one.

  `plot_solution` computes the relative invariant error from `q` and `p` itself, and
  `relative_invariant_error` is exported for callers who want the number. A single solution's
  invariant error over time is `GeometricProblems.Diagnostics.plot_energy_error`, which works on
  the solution of a `LODEProblem` from GeometricSolutions 0.6.7 on: before that release no solution
  matched `SolutionPODE`, so `plot_energy_error` called a Hamiltonian expecting `(t, q, p, params)`
  without `p` ([#117](https://github.com/JuliaGNI/NonlinearIntegrators.jl/issues/117)). A
  `lodeproblem` built by `EulerLagrange` carries `NullInvariants`, so there is no `:h` key and the
  Hamiltonian has to be passed as `energy = <function>`.

  Each function returns a Makie `Figure` and none saves one, as everywhere else in this ecosystem.
  `Makie` and not `CairoMakie` is the weakdep, so the backend stays the caller's choice. The
  extension sets **no** font size, colour or line width of its own: sizes come from the ambient
  theme, series colours from `Makie.wong_colors()`.

  **A submodule rather than more exports**, which is the one place this departs from the shape of
  `GeometricProblems`' per-problem plot functions. `plot_solution` is a name *every*
  `GeometricProblems` problem submodule exports and `plot_convergence` one that its `Diagnostics`
  does, so exporting them from this package's top level makes both ambiguous in any scope that also
  wrote `using GeometricProblems.HarmonicOscillator` — which is what a script integrating a problem
  naturally writes, and what this package's own `test/helpers/testsetup.jl` does. So they sit behind
  `NonlinearIntegrators.Diagnostics`, exactly as `GeometricProblems.Diagnostics` does, and the top
  level stays clear. The submodule gets its own `@autodocs` block in the manual, because
  `@autodocs` does not descend into a submodule while Documenter's `checkdocs` does — without it
  the docs build fails with `:missing_docs`, and a `@ref` to `plot_solution` with
  `:cross_references`.

- **`plot_theme()`**, the shared Makie theme of this ecosystem — larger fonts and thicker lines than
  the Makie defaults. Kept identical to the copy in `GeometricExamples/src/common.jl` and the
  publication companion packages, and asserted field by field in the tests, because a theme that
  has quietly drifted is the kind of difference nobody notices until two figures sit side by side.
  A function and not a `const`, because a `Theme` is a Makie type and `src/plots.jl` is loaded
  whether or not Makie is.

- **`continuous_solution(internal_values, timestep; dof, t₀)`**, exported. The continuous solution
  *between* the discrete steps, as a `(t, q)` pair.

  This is the post-processing every integrator here needs and none provided, and it had been
  written out by hand at least six times — three copies in one talk's figure scripts, two in
  `scripts/`, one in the docs — each as `vcat(hcat(internal_sol...)[2:end, :]...)` against a
  hand-written `h/40:h/40:TT`. Both halves of that are traps. Row 1 of every step is the step's
  *left* endpoint, so concatenating the records whole duplicates each interior step boundary; and
  the `40` is `record_grid_points - 1`, a method keyword, so every one of those copies was silently
  wrong for any method not built with the default 41.

- **`Trajectory`**, exported, and `relative_invariant_error`. What a figure needs about one run and
  nothing else, as plain vectors — so a result archived for later plotting does not pin the version
  of `GeometricSolutions` that wrote it into the archive, and so a comparison curve that never was
  a solution (a closed-form expression, a digitised reference) is expressible without pretending to
  be one. `Trajectory(label, sol; internal_values, hamiltonian, parameters)` builds one from a
  solution; the plot functions accept solutions and `"label" => solution` pairs wherever they
  accept a `Trajectory`, and convert.

- `test/plots_tests.jl`, with `CairoMakie` in `test/Project.toml`. The `plot_*` tests are smoke
  tests, as in `GeometricProblems`; `continuous_solution` and `Diagnostics.figures` get real
  assertions instead — the first including `record_grid_points = 21`, the case a re-hardcoded 41
  fails, and the second driven by archive dictionaries built in the test, so the renderer's whole
  contract is covered without a solve.

- **The experiment suite lives in `scripts/`.** The registry, five drivers that solve and archive,
  and one renderer — `experiments.jl`, `archives.jl`, `basis_fits.jl`, `run_vise.jl`, `run_nvi.jl`,
  `run_fourier.jl`, `run_convergence.jl`, `run_oga_seeds.jl`, `figures.jl`. It was written against
  this package but kept in a talk directory, where nothing else could reach it and where its
  `Project.toml` pointed back here through a `[sources]` path. **It arrived without adding a single
  dependency**; `scripts/README.md` is the description.

- **`Diagnostics.figures(data)`** — the composition layer above `plot_solution` and
  `plot_convergence`. Given one run's archive as a plain dictionary, it returns every figure that
  run earns as `stem => Figure` pairs, dispatching on the archive's `"kind"`. That is what lets a
  renderer be a loop over a directory rather than a second registry of which experiment produces
  which picture, kept in step with the first by hand. It returns figures and does not write them.

- **Figure naming is part of the package**: `figure_stem`, `window_stem`, `study_stem`,
  `galerkin_label`, `network_label` in `src/plots.jl`. Callers who archive a run and then plot it
  need the extension and the script to agree on its name, and these were previously two definitions
  that could drift — `network_label`'s format alone existed in four inline copies. `Q = 2R` always,
  which is asserted, because a published figure was once legended `S6R10Q16tanh` at `R = 10`.

- **`coarse_grid_error(sol, ref_sol, substeps)`** — the relative maximum error against a reference
  on a finer grid, compared at the macro steps the two share. Use it instead of
  `GeometricSolutions.relative_maximum_error` for an oscillator: that one normalises **per step**,
  and the divisor vanishes at every zero crossing, so a bounded absolute error is reported as an
  arbitrarily large relative one. Measured on the harmonic oscillator at `h = 1` over `t ∈ [0, 200]`,
  implicit midpoint came out at `1.05e+02` — a phase error sampled next to a zero crossing, not a
  diverged solution.

- **`relative_invariant_error(sol, invariant, parameters)`** — the three-argument form, gathering the
  series from a solution before reducing it. The composition four scripts wrote out by hand.

- **`scripts/compare_runs.jl`** — compares two directories of archives numerically and exits
  non-zero on a difference above solver tolerance. The check for any change that is supposed to be a
  refactoring. It reports keys present on only one side separately, because a run that silently
  stopped writing a series is the one failure an archive comparison exists to catch and the one it
  cannot express as a number.

- **An archive directory stays readable across revisions of the writer.** `figures.jl` renders a
  directory it did not write, and that directory accumulates: `archive_kind` infers the shape of
  figure from which series an archive carries when it has no `"kind"`, `load_runs` fills in a
  `"stem"` from the filename, and `normalise_schema!` maps the older `figure_window` onto
  `windows`. Without this, redrawing a figure from an archive that already holds every number the
  figure needs would have meant re-running the solves — which is the exact cost the split between
  `runs/` and `results/` exists to avoid. An archive that is genuinely unreadable is named and
  skipped rather than aborting the run: one stale file must not cost the other sixty-one figures.

- **The shared layer under `scripts/` is tested** — `test/scripts_archives_tests.jl`, a `scripts`
  testset. It covers `parse_arguments` (the split, the rejection of an unknown option, and of an
  option with no value), `option_steps`, `option_final_time`, `archive_kind` (explicit `"kind"`
  beating inference, both inferred shapes, and a partial shape inferring nothing),
  `normalise_schema!` and `failure_message`. These are the functions a driver only exercises
  *after* its solves have been paid for, and the parser's strictness is the one gate between a
  mistyped flag and a twenty-minute sweep that runs the wrong thing. `test/Project.toml` gains
  JLD2, which is what `scripts/archives.jl` loads.

### Changed

- **Julia 1.12 is the floor** (`[compat] julia = "1.12"`, from 1.11). A compat-only change for
  callers on 1.12 and later; nothing in the package's code changes. The reason is the test
  dependency JET: from 0.10 it requires Julia 1.12, so on a Dependabot pull request, where CI
  resolves the newest compatible versions, the `Julia min` jobs on 1.11 could not install the
  test environment at all, and every bump went red on a required check. JET 0.9, the last for
  1.11, also reported runtime dispatch in `residual!` that 0.12 does not
  ([#121](https://github.com/JuliaGNI/NonlinearIntegrators.jl/issues/121)), so the JET gate is
  gone. The Aqua version gate, which had no reason of its own, is gone too
  ([#119](https://github.com/JuliaGNI/NonlinearIntegrators.jl/issues/119)).

- **`[compat]` for `GeometricSolutions` is `0.6.7`**, from `0.6`. A compat-only change: 0.6.7 is
  the release in which the solution of a `LODEProblem` is a `SolutionPODE`, so
  `GeometricProblems.Diagnostics.plot_energy_error` passes `p` to the invariant for every solution
  this package produces. `test/plots.jl` asserts both
  ([#117](https://github.com/JuliaGNI/NonlinearIntegrators.jl/issues/117)).

- **The package moves to `GeometricBase` 0.15 and the releases built on it**, in one step,
  because the registry admits no smaller one: `GeometricSolutions` 0.6.7 needs `GeometricBase`
  0.15, `GeometricOptimizers` 0.7 and 0.8 cap it at 0.14, and `GeometricOptimizers` 0.9 needs
  `NeuralNetworkParameters` 0.5, which `SymbolicNeuralNetworks` 0.8 and `AbstractNeuralNetworks`
  0.8 exclude. The `[compat]` entries:

  | package | from | to |
  |:--|:--|:--|
  | `AbstractNeuralNetworks` | `0.8` | `0.9.1` |
  | `CompactBasisFunctions` | `0.3, 0.4` | `0.4.2` |
  | `GeometricBase` | `0.14.9` | `0.15` |
  | `GeometricEquations` | `0.21` | `0.21.5` |
  | `GeometricIntegratorsBase` | `0.6.3` | `0.6.9` |
  | `GeometricOptimizers` | `0.7` | `0.9` |
  | `NeuralNetworkParameters` | `0.3` | `0.5` |
  | `QuadratureRules` | `0.2` | `0.2.2` |
  | `SimpleSolvers` | `0.13.3` | `0.14.2` |
  | `StaticArrays` | `1` | `1.9.13` |
  | `SymbolicNeuralNetworks` | `0.8` | `0.9` |
  | `GeometricProblems` (test only) | `0.8` | `0.9.1` |
  | `GeometricIntegrators` (`scripts/` only) | `0.18.4` | `0.18.6` |

  `CompactBasisFunctions`, `GeometricEquations`, `GeometricIntegratorsBase` and `QuadratureRules`
  move only to their first release that admits `GeometricBase` 0.15, so that each floor can be
  installed. `StaticArrays` moves to 1.9.13, the lowest release that the rest of the dependency
  set admits, which is what the `Downgrade` job resolves.

  Two call sites change with them, and neither changes a result. `GeometricOptimizers.Adam` and
  `DecayingStatic` take no element type any more, because the `Optimizer` converts them to the
  element type of the parameters; the `ShallowNet` and `DenseNet` `TrainingMethod` seeding loops
  now build `Adam()` and `DecayingStatic(; η₁, η₂, n)`. A `NetworkParameters` has one element type
  from `NeuralNetworkParameters` 0.5 on, so the `DenseNet` `LSGD` loss converts the fixed `L3`
  layer to the element type of the `ForwardDiff` iterate before it builds the set.

- **Four test files moved off the top level of `test/`**, because the test convention keeps a test
  file there only where it mirrors `src/<name>.jl`. `test/plots_tests.jl` tests `src/plots.jl` and
  is now `test/plots.jl`. The other three reach source files in more than one directory, or none
  under `src/`, so they are now under `test/integration/`: `test/bases_smoke.jl` and
  `test/methods_smoke.jl` (`src/methods.jl`, `src/nvi/`, `src/oga/`, `src/vise/`) are
  `test/integration/bases_smoke.jl` and `test/integration/methods_smoke.jl`, and
  `test/scripts_archives_tests.jl` (`scripts/archives.jl`) is
  `test/integration/scripts_archives_tests.jl`.

- **CI uploads coverage from the `Julia 1 - ubuntu-latest` job instead of `Julia min`**, and a test
  job saves the Julia cache only when it succeeds.

- **The Newton solve of every network integrator now uses a rank-revealing linear solver**, so a
  rank-deficient Jacobian is solved rather than reported —
  [#98](https://github.com/JuliaGNI/NonlinearIntegrators.jl/issues/98).

  What a caller sees: nothing, unless they were seeing `SingularException`. The Newton and
  DogLeg solver methods get `linear_solver_method = SimpleSolvers.PivotedQR()` as a default
  linear solve, which returns the **minimum-norm** Newton step — of all the steps that satisfy
  the linearised system, the shortest — instead of raising on a singular factorisation. On these
  systems that is not an approximation: the residual lies in the range of the Jacobian, so the
  step solves the system exactly and simply carries no component along the null space. It is what
  Newton was already computing whenever the LU happened not to hit a zero pivot, which is why
  convergence and accuracy are unchanged.

  Why this is a *default* and not an option a caller must find: the deficiency is a property of
  the ansatz, not of a bad configuration. `relu_k(k)` is positively homogeneous, so rescaling one
  neuron `(wᵢ, bᵢ, cᵢ) ↦ (λwᵢ, λbᵢ, λ⁻ᵏcᵢ)` leaves the trajectory pointwise unchanged and the
  Jacobian annihilates all `S` of those directions; and where every pre-activation keeps one sign
  across the element the ansatz collapses onto a polynomial, mapping `3S + 1` parameters onto a
  handful of coefficients. `scripts/newton_jacobian_rank.jl` measures both, and reports rank 5 of
  13 at `S = 4` with a gap of fourteen orders in the spectrum.

  It remains a default rather than a decision: the default is set in `initsolver` and is merged
  *under* the options passed to `GeometricIntegrator`, so `linear_solver_method = SimpleSolvers.LapackLU()`
  restores the previous behaviour for anyone who wants a singular Jacobian reported rather than
  solved. Solver methods that do not solve a linear system — `Picard` among them — are built with
  the caller's options unchanged and receive no `linear_solver_method`.

  **`Float16` gets the same default.** `SimpleSolvers.PivotedQR` is the pure-Julia
  Businger–Golub QR from SimpleSolvers 0.14 on, which accepts any `AbstractFloat`, so the
  half-precision Newton solve no longer falls back to an LU and is no longer exposed to the
  `SingularException` of #98. Whether the Newton solve converges at half precision is still not a
  contract; the dictionary regression test records that.

  ⚠️ **Two different `PivotedQR`s.** This package exports one of its own — the `OGAFit` that
  truncates the Gram solve of a greedy dictionary fit. Under `using NonlinearIntegrators` the
  unqualified name is that one, so the linear solver is always written
  `SimpleSolvers.PivotedQR` here, and a caller overriding the option has to write it out too.

- **`[compat]` for `SimpleSolvers` moves to `0.14.2`**, a bound about what *runs* rather than
  what is measured. 0.14 is the release in which `PivotedQR` is the pure-Julia rank-revealing QR
  that accepts `Float16`; in 0.13.3 the same name is LAPACK-backed and refuses it, and on 0.13.2
  and earlier it does not exist. The name sits in a function body, so on an older release this
  package still loads, and the difference surfaces only when a network integrator is constructed
  — which is why this is a bound and not a fallback. The patch floor, 0.14.2, is the one that
  `GeometricOptimizers` 0.9 requires.

- **Output goes to `runs/` (data) and `results/` (figures), at the repository root**, and every
  driver takes `--runs-dir` and `--results-dir`. Previously each script derived its output path from
  `@__DIR__` as a `const`, which is what forced a caller who wanted the figures elsewhere to copy
  the script. `scripts/results/` is gone; the OGA sweeps' CSVs are data and now sit in `runs/` with
  their reports and figures in `results/`. This is the tree-wide convention in `Packages/CLAUDE.md`.

- **One argument parser for every driver, and it rejects what it does not know.** The six parsers it
  replaces disagreed about an unrecognised argument: three threw a bare `MethodError` from indexing
  a `findfirst` that had returned `nothing`, `run_convergence` pushed the flag onto its list of
  problem names and then, matching nothing, fell back to running the entire twenty-minute sweep, and
  `figures` rendered nothing, printed `done` and exited 0. A mistyped flag now names the valid
  arguments.

- **A driver that skipped something exits non-zero, and says why.** `run_nvi.jl` and `figures.jl`
  guard each run and each archive so that one failure does not cost the other forty-eight — but
  they used to report only the exception's *type* and exit 0 regardless. `KeyError` alone does not
  name the key, and a renderer that drew nothing while exiting 0 is the failure of the bullet above
  one layer down. Both now print the exception's own message and exit 1 if
  anything was skipped; `figures.jl` also treats a stem that matches no archive as the mistyped
  argument it is.

- The VISE driver is **`scripts/run_vise.jl`**, which archives the runs *and* prints the summary
  table. `Infiltrator`, `Distributed` and `Test` leave `scripts/Project.toml` with the files that
  used them.

- `scripts/results/` is retired; its contents moved to `runs/` (the CSVs) and `results/` (the
  reports and figures), which is where the studies now write.

- **`Plots` is gone from `scripts/Project.toml`; CairoMakie is the only plotting backend in the
  repository.** Its last user was `scripts/vise_plot.jl`, which loaded Plots *alongside* the
  CairoMakie the rest of that file already used — so a bare `plot` was ambiguous between the two
  and could not resolve at all, which is part of why the file did not run. Its handful of Plots
  calls, all in the symbolic-regression section, are now `lines` and a small `compare_discovered`
  helper that draws a discovered expression against the component it was fitted to.

- `docs/src/vise/vise.md`: the Plots.jl example, and its link to a `../figures/HHh2ref.svg` that
  does not exist, replaced by the extension.

- **A time in a name or a title is formatted, not converted.** `number_label` replaces the `Int(x)`
  that six call sites used — `window_stem`, the figure title, and the three drivers that name a
  final time. `Int` does not truncate a non-integral argument, it raises `InexactError`, so
  `--final-time 12.5` took `run_convergence.jl` down *after* its sweep had run. A window or a final
  time that is not a whole number of time units now names its figure as `…-t2.5`.

  `number_label` is **total over the reals**: a value above `typemax(Int64)` keeps its float
  spelling rather than raising the very exception the function exists to remove. Unreachable from
  any registry value, but a naming helper that can throw is not one.

- **A driver that achieved nothing now says so in its exit status.** `run_convergence.jl` and
  `run_oga_seeds.jl` print a failed cell's exception *message* rather than only its type, and exit
  non-zero when a study produced no finite result at all. Individual cells that break are still
  archived as `NaN` and drawn as holes — that is deliberate, and a diverging seed is what the OGA
  seed study is *for* — but a sweep in which every cell threw used to write an all-`NaN` archive
  and exit 0, which is indistinguishable from one that worked. `figures.jl` and `run_nvi.jl`
  already did both of these; this is the same treatment for the two drivers that did not.

- **`docs/make.jl` instantiates the `benchmark/` environment before running it.** The
  `Documentation` job resolves `docs/` only, so the benchmark figure regeneration died with
  `Package NonlinearIntegrators … does not seem to be installed` before the manual was ever built —
  which is why nothing in CI has checked this package's documentation since `976c084`. `[sources]`
  in `benchmark/Project.toml` points at this repository, so the instantiation resolves the working
  tree rather than a registered version.

- **Every tracked source file is Unicode NFC-normalised.** `src/nvi/densenet.jl`,
  `src/vise/vise.jl` and `scripts/test_vise.jl` stored `ṗ`, `ṽ` and `é` as a base letter plus a
  combining mark, inherited from macOS rather than chosen. Nothing about the compiled code changes —
  Julia's parser normalises identifiers to NFC, so the `q̇` and `ṗ` NamedTuple keys in `densenet.jl`
  resolve to the same symbols as before — but a `grep` pattern or an editor search typed in NFC now
  matches, where before it silently matched nothing. Each file is byte-equal to the NFC
  normalisation of its predecessor, and no string literal was affected.

  The seven files under `obsolete/` are converted too, in a separate commit, so the invariant holds
  for the whole repository rather than for the compiled part of it. They stored `ṽ`, twenty-three
  times.

- **`DenseNet` flattens its parameter gradients with `NeuralNetworkParameters.flatten!` and a
  `ParameterLayout` that its cache keeps**, and the package's own walk — `flatten_params!`,
  `flatten_params` and `_param_arrays` — is gone. `DenseNetCache` builds the layout once, beside
  the parameters `ps`, and `components!` hands it to each of its `2 + 2R` flattenings per dimension,
  so no residual or Jacobian evaluation builds one. The gradients that `dqdθ` and `dvdθ` return are
  `NetworkParameters` of the type of the parameters, so the one layout serves both, and its order is
  the order in which `densenet_pack!` lays out the Newton unknowns. One flattening allocates 0 bytes,
  against 96 bytes on `c709105`, in `Float64` and `Float32` (cold process, Julia 1.13.3). This
  closes K13 of `KNOWN_ISSUES.md`.

  The two seeding fits of `DenseNet` are functions of their own, `densenet_training_fit` (`Adam`)
  and `densenet_lsgd_fit` (`GradientMethod`), which return the optimizer state and the number of
  passes run beside the trained parameters. The bodies of their loops are unchanged; the loop
  counter is declared before each loop so that it holds the number of passes after it. The new
  `test/nvi/densenet.jl` asserts that the iteration number of the state equals the passes after
  each loop, and `test/nvi/dispatch_variants_unit.jl` checks the coefficients that `components!`
  writes against `ForwardDiff`.

### Measured

**The OGA fit study's numbers have moved slightly since the archived CSV was written**, and this is
recorded rather than quietly overwritten. Re-running it against the current dependency set,
**197 of 6049 rows differ — every one of them `Float16` with the `normaleq` fit, and only in
`fit_err`.** Condition numbers and smallest singular values are identical throughout, as is every
other precision and fit.

That is the squared-condition-number path at half precision: κ(Φ)² ≈ 4.7e17 on those rows, which is
the regime the OGA documentation already describes as unreliable, so last-digit movement there is
the expected behaviour rather than a regression. **The one number the documentation quotes from
this cell still holds**: the median `Float16` / angular / normalised / `normaleq` fit error is
`2.1036e-01` archived against `2.1032e-01` fresh, both `2.10e-01` to the three significant figures
`docs/src/oga/studies.md` states. Nothing in `src/` changed here — the studies' own edits were to
their output directory and argument parsing — so the most likely cause is a dependency bump between
the two runs.

`docs/src/oga/studies.md` now carries this as a note beside the number it quotes. The CHANGELOG is
the record of what moved, but a reader who consults `2.10e-01` reads the manual, not this file, and
the archived CSV the comparison was made against is untracked (`*.csv` in `.gitignore`) and so
exists on one machine only.

### Removed

- **Five network drivers that had not run in a long time**: `run_shallownet.jl`,
  `test_shallownet_autodiff.jl`, `test_shallownet_reversible.jl`,
  `test_shallownet_autodiff_reversible.jl`, `test_densenet.jl`. Not "superseded" — *broken*, and
  verified so before deletion: `run_shallownet.jl` used a `k_relu` whose loop was commented out, so
  every one of its nine iterations threw `UndefVarError` into a bare `catch`;
  `test_shallownet_autodiff.jl` commented out `R_list`, `S_list` and `k_list` and then used all
  three at top level; two more wrote into directories that do not exist.

  **Nothing replaces them, because nothing needs to.** The four shallow-net variants are compared
  by `benchmark/compare_derivative_backends.jl`, which sweeps exactly those four; `DenseNet` at
  three time steps is `run_nvi.jl`, whose archives were checked against the old ones and are
  identical; and the `S`/`R`/`k`/λ sweep on the harmonic oscillator is `oga_sweep.jl`. Writing a
  sixth driver would have been a third tool for a job already done twice.

- `scripts/find_optimal_results.jl`, which scanned a `parallel_results/` directory that does not
  exist; `scripts/runtests.jl`, an empty stub distinct from the real `test/runtests.jl`; and
  `scripts/parallel_run.sh`, a mostly-commented driver for the scripts above.

- `benchmark/Manifest.toml`. It dev-pathed this package to
  `/Users/mkraus/Datashare/Julia/NonlinearIntegrators`, which does not exist, and pinned version
  0.4.0 against a repository at 0.4.3, so `Pkg.instantiate` there could only fail.
  `benchmark/Project.toml` beside it is correct (`[sources] path = ".."`), so deleting the manifest
  is the whole fix.

- Unused locals in the network integrators (`DenseNet` and the four `ShallowNet` variants) and in
  `VISE`, which fatou reported as `unused-binding`. No change in behaviour.

### Layout

Every figure is **2:1** — `FIGURE_WIDTH / FIGURE_ASPECT`, 1200×600 — whatever its panel count, so
figures with different panel counts sit on a slide the same way and can be included at one width.
For one degree of freedom the panels are **stacked** in a single full-width column sharing one time
axis; for `D > 1` they are a `D`×2 grid of equal-width columns with the error panel spanning
underneath.

`plot_solution` takes `timespan`, the interval **every** panel spans, and it is set explicitly on
all of them rather than left to Makie: without it each axis autoscales to its own data and the
traces and the error panel disagree, most visibly where the error panel's first point is dropped
from a logarithmic axis and its axis therefore starts one step in. Sharing one axis is also what lets a
single time label at the bottom serve the whole column. Narrowing the traces alone was tried and
abandoned — it needed a second time axis to say what it had done.

### Notes

**`scripts/test_vise.jl` and `scripts/vise_plot.jl` were *not* deleted**, though they were queued
for it on the strength of a claim that what they held was in the new driver. That claim was wrong.
Both were re-read before the deletion:

- `vise_plot.jl` carries the `SRRegressor` symbolic-regression pipeline that **discovered** the VISE
  ansätze. It is the provenance of every ansatz in `experiments.jl` and there is no other record. It
  cannot run — it needs `MLJ` and `SymbolicRegression`, which are deliberately not in
  `scripts/Project.toml`, and it loads archives from an absolute path on another machine — but that
  makes it a document, not a dead file.
- `test_vise.jl` is mostly commented, but its last sixty lines are a live **six-degree-of-freedom
  Toda lattice** VISE run with six discovered ansätze and their initial weight vectors, an
  experiment that is in no registry.

Both are listed under "Retained files" in `scripts/README.md` with what each records.

The reversal had been recorded here and in `scripts/README.md` but not everywhere it was asserted:
`scripts/experiments.jl`'s provenance note still called `test_vise.jl` deleted and claimed to be
the only surviving record of the ansätze and initial weights. It now names where each of the three
sources is, and only `tem_file.jl` — which was never in a repository — is one this file is the sole
record of.

Several other things found while writing this, recorded because they are the kind of thing that
gets rediscovered:

- **A logarithmic error axis needs its unplottable points dropped from *both* vectors.** Every
  invariant-error series starts with an exact `0` — `(H(t₀) - H₀)/H₀` is zero by construction — and
  one `log10(0)` drags the axis limits to `-Inf`, whereupon Makie falls back to a default decade
  range and the panel renders **empty**, with nothing to say why. The first render of these figures
  did exactly that: three series with real values near `1e-8`, on an axis running `1e0` to `1e3`.

  Masking with `NaN` fixes the limits and breaks the curve instead, because `NaN` cuts the polyline
  at every masked point. That is invisible while only `t₀` is zero and wrong as soon as the
  invariant is conserved to machine precision: measured on the global Fourier fit of the perturbed
  pendulum, 22 of 101 samples are exactly zero, and the panel came out as disconnected fragments
  and five isolated dots. So `log_points` drops the point from the **time** vector as well, which
  bridges the gap while every surviving point keeps its own time, and a series with no plottable
  point at all is left out entirely — as `plot_convergence` already leaves out a configuration that
  failed at every step. Every archived series here is finite, so this only ever bridges an exact
  zero; a run whose invariant blew up mid-way would be bridged rather than broken, and there is no
  such archive to say what that should look like.

- **`Legend` and `Label` report their width to the layout.** In a single-column figure the column is
  then sized to whichever of them is widest, and the axes shrink to match: measured on a
  three-panel figure, a 50-character title held the axes to **386 pt of a 900 pt page** — 43%,
  centred, the rest white. `tellwidth = false` on both is what makes the panels full width. Worth
  knowing because the symptom looks like a figure-size problem and is not.

- **A dense comparison must be a line, not markers.** `plot_solution` draws a comparison as scatter
  markers, which is right for one computed at the same step as the primary — and wrong for one on a
  much finer grid: a midpoint solve at `h/20` over 40 time units is 1600 markers, which buries the
  panel. The rule is "more than twice as many points as the primary has steps", which separates the
  two cases without a keyword nobody would remember to set.

- **The NVI stagnation is measured through the Hamiltonian error alone.** `run_nvi.jl` silences the
  per-step stall warnings — at 1000 steps they bury the output — and the solver's residual goes
  with them: it is not archived, because that would mean reading the solver status back out of
  `integrate`. `max |ΔH/H₀|` is what the runs record, and it is what the figures are about.

- `scripts/oga_report.jl` and `benchmark/shallownet_report.jl` still carry their own palettes and
  their own font sizes, and neither uses `plot_theme()`. They plot a different subject — labelled
  heatmaps and benchmark sweeps, where the palette is doing work the theme cannot — so converging
  them is real work rather than a side effect of this one, and **it has not been done**.

- `plot_theme()` is a fifth hand-kept copy of that theme (`GeometricExamples` and three publication
  companion packages hold the others). Somewhere to put it once would be better; there is no
  package in the dependency graph of all five that it could go in.

### Tests

- **`test/methods_smoke.jl` asserts `isexplicit` and `issymmetric` directly**, not `== false` and
  `== true`, so a non-`Bool` result fails the test.

- **Every cell of the network-integrator cross product asserts again**, and any exception in it
  fails the run — [#98](https://github.com/JuliaGNI/NonlinearIntegrators.jl/issues/98). The
  `SingularException` that #98 raised on some BLAS builds came from an LU of the Newton
  Jacobian; the rank-revealing solver under *Changed* has no throwing path, so that exception
  cannot occur, and a `SingularException` in this loop now means a real failure elsewhere, such
  as an OGA Gram solve. This closes K17 of `KNOWN_ISSUES.md`, and K32, which was about K17's
  form. The Jacobian itself is still rank deficient; K35 records why that is structural and what
  removing it would take.

- **`scripts/free_knot_rank.jl`** tests whether the deficiency can be designed out of the
  ansatz: the scaling gauge fixed (`w = +1`), an explicit cubic part, and the kinks as free knots
  inside the element, on the harmonic oscillator at `S = 4, 5, 6` with uniform and OGA-like
  greedy knot seeds. With ShallowNet's Gauss 8 the knots go dead (`cᵢ ≤ 1e-12`) or fit the
  quadrature error, and the step is the cubic Galerkin step or worse. With a Gauss rule on each
  piece between knots there is an accurate stationary point — `S = 4`, endpoint error 1e-13
  against 6e-10 for the cubic, no gap in the spectrum — but Newton reaches it only from uniform
  knots. From the greedy seeds the knots merge, sit at 0 or 1, or leave the element; at best one
  interior knot survives, with error 1.6e-11 and the rank still lost.

- **`scripts/newton_jacobian_rank.jl`** measures the rank of the Newton Jacobian at a converged
  point, at `S = 4, 5, 6` and three OGA seeds, and prints the residual each row was measured at
  so that a rank taken where Newton did not converge cannot be mistaken for evidence. It uses the
  solver's own ForwardDiff Jacobian: the null directions are annihilated to `σ_{r+1}/σ₁ ≈ 5e-18`,
  below `eps(Float64)` relative to the largest singular value, and a central-difference Jacobian
  of a function whose argument has `‖x‖ ≈ 1.6e4` cannot resolve anything of that size. That is
  what makes an exact null space look merely "suppressed", and it is how #98 came to be read as
  ill-conditioning twice.

- **The suite follows the shared test layout.** Every file runs in its own module through
  `@safetestset`, and `runtests.jl` holds only the groups: `core`, and `slow` for
  `nvi/network_integrators_unit.jl` and `nvi/dispatch_variants_unit.jl`, which each take more than
  60 s after compilation. `julia --project -e 'using Pkg; Pkg.test(test_args = ["core"])'` runs
  the fast group alone. `SafeTestsets` is a new test dependency.
  - The shared setup is `test/helpers/testsetup.jl`, and each test file includes it. The unit
    tests moved from `test/unit/` and `test/smoke/` to the directory of the source they test:
    `test/nvi/`, `test/oga/` and `test/vise/`, and the two smoke files to `test/`.
  - `test/quality/aqua_jet.jl` is now `test/quality/aqua.jl`. The `NI_STATIC_ANALYSIS`
    environment variable is gone, and so is the version gate: Aqua runs on every Julia, closing
    [#119](https://github.com/JuliaGNI/NonlinearIntegrators.jl/issues/119).
  - `test/quality/jet_residual.jl` was never run by the suite; it is a script, and it is now
    `scripts/jet_residual.jl`.

- **JET checks the Newton hot path in the suite.** `test/quality/jet.jl` runs in `core`, directly
  after Aqua, and asserts that `JET.report_opt` finds no runtime dispatch in `residual!` for
  `ShallowNet`, `ShallowNetReversible`, `ShallowNetAutodiff` and `ShallowNetAutodiffReversible`,
  at the argument types of `scripts/jet_residual.jl`. The four lines assert on every supported
  Julia; JET 0.9 on Julia 1.11 reported runtime dispatch in each of them, which the 1.12 floor
  removes —
  [#121](https://github.com/JuliaGNI/NonlinearIntegrators.jl/issues/121). It records one
  `@test_skip` where JET does not work on the running Julia. The skipped `JET` testset and
  `using JET` leave `test/quality/aqua.jl`. The test bound on JET is 0.10, 0.11 and 0.12.

- **Two unused destructured locals in the test suite are now `_`**, as fatou 0.21.0 reports
  them: `layout` in `test/nvi/parameter_flattening_unit.jl` and `V` in `test/oga/oga_kernels.jl`.
  Behaviour does not change.

## [0.4.3] - 2026-08-30

The de-piracy wave, taken as a set of compat bounds. Nothing in this package's exported surface
changes, and neither does any of its code.

### Changed

- **`NeuralNetworkParameters` 0.2.2 → 0.3, `AbstractNeuralNetworks` 0.7.1 → 0.8,
  `SymbolicNeuralNetworks` 0.7 → 0.8, `GeometricOptimizers` 0.6 → 0.7, `SimpleSolvers`
  "0.12.1, 0.13" → 0.13.2, `GeometricBase` 0.14.8 → 0.14.9.** One constraint again, not six.

  `NeuralNetworkParameters` 0.3.0 removes `ParameterSet`, the `Union{NetworkParameters, NamedTuple}`
  the rest of this ecosystem dispatched on, because a method written on it was a method on
  `Base.NamedTuple`. Every other bound follows: 0.8.0, 0.8.0 and 0.7.0 are the first releases of the
  three packages above that permit the 0.3 container, `GeometricOptimizers` 0.7.0 requires
  `SimpleSolvers` 0.13.2, and 0.3.0 takes `GeometricBase` as a hard dependency at 0.14.9. Any one of
  them alone is unsatisfiable.

  **None of it reaches code here.** This package names only `NetworkParameters`, `params`, `flatten`,
  `unflatten` and `unflatten!` from the container package, and none of those changed; it names neither
  `ParameterSet` nor `EquationSet` nor `ArrayNamedTuple`. `GeometricOptimizers` 0.7.0 turning a bare
  `NamedTuple` away at `Optimizer` costs nothing for the reason 0.4.2 already gave: the `ShallowNet`
  initialisation flattens to a plain `Vector` before `Optimizer` sees it (`src/nvi/shallownet.jl`), so
  no parameter set is ever handed over whole.

- **The `residual!` budgets are re-measured, and two of the four rows moved — downwards.**

  | | 0.4.2 | 0.4.3 |
  |---|---|---|
  | `ShallowNet` | 11 424 | 11 424 |
  | `ShallowNetReversible` | 11 424 | 11 424 |
  | `ShallowNetAutodiff` | 54 656 | **52 096** |
  | `ShallowNetAutodiffReversible` | 54 656 | **52 096** |

  Worth stating rather than quietly re-recording, and worth noting which way: 0.4.2 moved these same
  two rows *up* by 3 072 bytes and left the symbolic pair alone. This release moves them back down by
  2 560 and again leaves the symbolic pair alone — so the autodiff path, which reaches its derivatives
  through `ForwardDiff` rather than a generated kernel, is the one that feels these releases, and the
  generated one is not. The ceilings (17 000 and 78 000) hold with room, so none of them moves.

## [0.4.2] - 2026-08-26

Julia 1.11 becomes the floor and `GeometricOptimizers` moves to 0.6. Nothing in this package's
exported surface changes.

> [!NOTE]
> This entry was written after the fact. 0.4.2 was released without one; its content is taken from
> the commit that made the change and from the figures recorded there.

### Changed

- **`GeometricOptimizers` 0.5 → 0.6.** 0.6.0 takes a whole `NetworkParameters` through the optimizer
  and is breaking: it deletes four `outer!`/`_mul!` methods, one `update!(::BFGSState, …)`, `add!` on
  a parameter set, and two `l2norm` methods that moved upstream to `GeometricBase`. Nothing here hands
  it a container, so the bump is a compat entry and no code.

- **`NeuralNetworkParameters` 0.2.1 → 0.2.2**, which is what `SymbolicNeuralNetworks` 0.7.1 requires
  anyway.

- **Julia 1.11 is the floor**, in step with `NeuralNetworkParameters`, `SimpleSolvers`,
  `GeometricOptimizers`, `AbstractNeuralNetworks`, `SymbolicNeuralNetworks` and
  `GeometricMachineLearning`. `GeometricBase` deliberately stays on 1.10.

- **The `residual!` budgets were re-measured on 1.11.9 rather than carried over**, and two of the four
  rows moved: `ShallowNetAutodiff` and `ShallowNetAutodiffReversible` from 51 584 to 54 656, while
  `ShallowNet` and `ShallowNetReversible` stayed at 11 424. The prediction had been the other way
  round — `NeuralNetworkParameters` 0.2.2 took `SymbolicNeuralNetworks`' single-sample split from 768
  bytes to 560, and the symbolic `residual!` here calls `DQDθ` on a length-one `Vector`, so that is
  the path it takes — and it moved this figure by nothing.

## [0.4.1] - 2026-08-25

Three compat bounds move together, and the two things the releases behind them bring make code
here shorter. Nothing in this package's exported surface changes.

### Changed

- **`GeometricOptimizers` 0.4 → 0.5, `NeuralNetworkParameters` 0.1 → 0.2.1,
  `SymbolicNeuralNetworks` 0.6 → 0.7.** One constraint, not three. `GeometricOptimizers` 0.5.0
  drops the `ParameterHandling` shim and lets `NeuralNetworkParameters` do the flattening, which
  makes the 0.2 container a requirement rather than a choice — 0.4 and earlier want the 0.1
  container — and `SymbolicNeuralNetworks` 0.7.0 is the first release that permits 0.2, where
  0.6.0 allows only 0.1. Any one of the three alone is unsatisfiable.

  Nothing here called what `GeometricOptimizers` 0.5.0 *removed*: `apply_toNT`, the pirated
  `ParameterHandling` methods on Base types, or `NeuralNetworkParametersExt`, whose contents are
  `src/parameter_protocol.jl` there now.

- **`AbstractNeuralNetworks` is bounded at `0.7.1`, not `0.7`.** 0.7.0 pins
  `NeuralNetworkParameters = "0.1"`, so it can never coexist with the 0.2 container this package
  now requires: the wider bound admitted a version that is not satisfiable here, which the
  resolver works out on its own but which makes the bound a false statement about what this
  package supports. `SymbolicNeuralNetworks` 0.7 names 0.7.1 for the same reason.

- **`NeuralNetworkParameters` is bounded at `0.2.1`, not `0.2`.** Not a bound about what loads —
  every name used here is in 0.2.0 — but about what `test/quality/inference_and_allocations.jl`
  measures; see the entry below.

- **The training loops hand `GeometricOptimizers` a flat `Vector`, and
  `optimizer_params`/`network_params` are gone.** Both were `@generated` helpers that flattened
  the layer nesting into `L1_W`-style keys and back, because `Optimizer` takes a *flat*
  `NamedTuple` where network parameters are one level deeper. That shape was never what the
  optimizer works in: handed a `NamedTuple`, `GeometricOptimizers` flattens it itself inside the
  `Gradient` it builds, so the flat `NamedTuple` bought a second, nested unflattening on every
  function and gradient evaluation of every epoch.

  `NeuralNetworkParameters` 0.2's `flatten`/`unflatten`/`unflatten!` replace both. What makes
  that possible now and not before is that a `ParameterLayout` is a *value*: the
  `ParameterHandling.flatten` this package could have called instead returned a chain of nested
  closures, one per level of the tree, which is not type stable — and that instability is exactly
  why the two helpers were `@generated` in the first place. `unflatten` keeps the element type of
  the vector it is given, which is what lets the same closure be called on `ForwardDiff.Dual`s.

  The three call sites — `ShallowNet`'s `TrainingMethod` seed and `DenseNet`'s `TrainingMethod`
  and `LSGD` seeds — lose the aliasing the old flat view gave them, so each gained an explicit
  `unflatten!` where the network's arrays are read back: once after `solve!` for `ShallowNet`, and
  once per epoch for the two hand-rolled `DenseNet` loops, which read the loss off `PNN.params`
  inside the loop. `test/unit/optimizer_params_unit.jl` becomes
  `test/unit/parameter_flattening_unit.jl` and pins the contract this package depends on —
  including that `unflatten` preserves a `Dual` element type, without which every gradient in
  those loops would come out zero.

  `flatten_params!` and `_param_arrays` stay. `NeuralNetworkParameters.flatten!` does the same
  walk, but is allocation-free only when handed a stored `ParameterLayout`, and the four call
  sites in `DenseNet`'s `components!` flatten a freshly built gradient set with nowhere on the
  cache to keep a layout for it. A `@generated` walk needs none.

  Not available yet, and checked: handing a `NetworkParameters` straight to `Optimizer`.
  `GeometricOptimizers` 0.5 makes `NetworkParameters{T}` a member of `OptimizerSolution{T}`, but
  its changelog's *Known issues* records that the swap itself is not in the release — every
  elementwise primitive in its `named_tuple_wrapper.jl` still dispatches on `ArrayNamedTuple`,
  and `default_gradient` has no container method — so a container "gets further in before failing
  rather than being turned away at the door".

- **`benchmark/Project.toml`'s `[sources]` entry takes a relative path.** It carried an absolute
  one, `/Users/mkraus/Datashare/Julia/NonlinearIntegrators`, since [0.2.0], so the benchmark
  environment resolved on exactly one machine. `docs/Project.toml` has always used `".."`.

### Fixed

- **The allocation gate has one ceiling per row again, on every Julia version.** The 1.10-only
  ceiling of 42 000 that [0.4.0] shipped for `ShallowNet` and `ShallowNetReversible` is removed:
  `SymbolicNeuralNetworks` 0.7.0 and `NeuralNetworkParameters` 0.2.1 close
  [SymbolicNeuralNetworks#55](https://github.com/JuliaGNI/SymbolicNeuralNetworks.jl/issues/55),
  which this repository reported from
  [#86](https://github.com/JuliaGNI/NonlinearIntegrators.jl/pull/86), and the two symbolic rows
  are back under the tight 17 000 on 1.10 — 15 168 bytes per `residual!` call, measured on
  1.10.11 against 28 096 for the same probe under SNN 0.6.0 / NNP 0.1.1, with nothing but those
  two versions changed. The cause was a `map` over a closure that 1.10 does not always elide, on
  the walk that splits a generated function's flat result back into the nesting of the
  parameters; the fix has two independent halves, and both bounds above are what make them
  reachable. See *Open Issues* → *Upstream*, where the entry is now closed.

## [0.4.0] - 2026-08-24

The parameter container moved out from under this package. `AbstractNeuralNetworks` 0.7 gave the
type its own package, and `SymbolicNeuralNetworks` 0.6 followed; this release follows both. Nothing
in this package's own exported surface changes — no integrator, method, basis or constructor is
renamed, and the numerics are untouched.

### Breaking

- **`NeuralNetworkParameters` is `NeuralNetworkParameters.NetworkParameters`.**
  [`AbstractNeuralNetworks` 0.7](https://github.com/JuliaGNI/AbstractNeuralNetworks.jl/pull/33)
  moved the parameter container — the struct, the leaf protocol, the tree walks, the flat form, the
  HDF5 path and the Zygote rule — out to
  [`NeuralNetworkParameters`](https://github.com/JuliaGNI/NeuralNetworkParameters.jl), where the
  type is called `NetworkParameters`, and removed the old name outright rather than leaving an
  alias, so that one type has one name across the ecosystem. It is the same type object, so code
  that only *uses* a parameter set is unaffected; code that *names* the type has to be edited:

  ```julia
  using AbstractNeuralNetworks: NeuralNetworkParameters   # before
  using NeuralNetworkParameters: NetworkParameters        # after
  ```

  Every call site here names it where it now lives — three method signatures and the wrapper
  construction in `src/nvi/utilities.jl`, the per-dimension parameter set in `shallownet.jl`,
  `shallownet_reversible.jl` and `densenet.jl`, and the `L3` merge in `DenseNet`'s LSGD loss. The
  import is selective rather than a bare `using`, because `NeuralNetworkParameters` also exports
  `flatten`/`unflatten` and the flat-vector conversions in `nvi/utilities.jl` —
  `optimizer_params` and `network_params` — are this package's own, over a layout one level
  shallower than a network's. The `params` accessor is taken from the same module, qualified;
  `AbstractNeuralNetworks` re-exports it, so both spellings resolve to one binding, but the type
  and its accessor now read as coming from the same place.

  `NeuralNetworkParameters` enters the tree as a dependency of both `AbstractNeuralNetworks` 0.7
  and `SymbolicNeuralNetworks` 0.6. It is listed here directly, with a `[compat]` entry, because
  this package names the type itself rather than only passing parameter sets through. The test
  environment lists it too, since the unit tests construct parameter sets by hand.

- **`SymbolicNeuralNetworks` moves to 0.6** (was 0.5) and **`AbstractNeuralNetworks` to 0.7** (was
  0.6.4). These are one constraint, not two: SNN 0.6 is the release that tracks ANN 0.7, and SNN
  0.5 pins ANN `0.6.4 - 0.6`, so the pair has to move together or the environment does not resolve.
  Nothing else SNN 0.6 changes reaches here — it renames nothing in its exported surface, and the
  one name it drops, `QPTOAT`, was never used in this package. Its rewrite of `SymbolicPullback`
  into a per-layer composition (an `O(width^depth)` expression becomes a sum over layers) is a
  path this package does not take, since both bases go through `symbolic_parameter_gradient`.

  Unlike the 0.6.4 floor this replaces — recorded under *Open Issues* → *Reviewing the 0.5 update*
  as a bound stating something other than this package's own requirement — `0.7` is this package's
  requirement: `NetworkParameters` is named directly in `src/`.

- **`benchmark/` takes `NeuralNetworkParameters` in place of `AbstractNeuralNetworks`.**
  `compare_derivative_backends.jl` was the only file under `benchmark/` that used
  `AbstractNeuralNetworks` at all, and only for the parameter container, so the dependency is
  replaced rather than added to. The docs CI job instantiates this environment.

### Known issues

- **On Julia 1.10, `residual!` allocates 1.85x what it did** for `ShallowNet` and
  `ShallowNetReversible` — 28 096 bytes per call against 15 168 before. Julia 1.11 and later are
  unaffected, at an unchanged 11 424. The cause is upstream of this package; it is recorded in full
  under *Open Issues* → *Upstream*, and the allocation gate carries a 1.10-only ceiling so that a
  further regression there is still caught.

## [0.3.0] - 2026-08-17

### Breaking

- **`CGVINodal` is removed. It now lives in GeometricIntegrators**, next to `CGVI`, which is
  where a linear variational integrator belongs — this package is for the nonlinear ones, and
  `CGVINodal` was only ever here as the linear reference the network integrators are compared
  against. It arrived there in
  [JuliaGNI/GeometricIntegrators.jl#219](https://github.com/JuliaGNI/GeometricIntegrators.jl/pull/219),
  which also removes the duplication between the two CGVI variants by putting everything they
  share behind one `CGVIMethod` supertype.

  Replace `using NonlinearIntegrators: CGVINodal` with `using GeometricIntegrators: CGVINodal`,
  and require **GeometricIntegrators v0.18.3** or later — that is the release the name resolves
  in. The constructor, the coefficients and the numerics are unchanged, so results are
  identical; upstream additionally rejects a basis whose nodes do not include the interval
  endpoints, which was previously only documented as a requirement.

  Everything `test/unit/cgvi_unit.jl` asserted moved with it — the per-precision accuracy runs,
  the `D = 2` `CoupledHarmonicOscillator` layout regression and the trait sweep are now in
  `test/integrators/galerkin_integrators_tests.jl` upstream, run against both `CGVI` and
  `CGVINodal`, so the coverage is wider there than it was here. This package gains no
  dependency on GeometricIntegrators.

- **`show_status` now defaults to `false`** on all five network integrators. It defaulted to
  `true`, and in `ShallowNetReversible` and `ShallowNetAutodiffReversible` it gated a `println`
  of the full residual vector *inside* `residual!` — which runs once per Newton iteration and
  once per ForwardDiff Jacobian column, with `b` a vector of `Dual`s. The default configuration
  therefore printed O(iterations × unknowns) residual vectors per time step. The two
  non-reversible siblings had already had those lines removed; the reversible copies were
  missed. All such output is now `@debug`.

- **`Zygote` is no longer a dependency.** Its single call site is described under *Fixed* below.

- **`mse_loss` is renamed `mae_loss`.** The name said squared error, the docstring said absolute
  error, and the body computed absolute error. The body is authoritative, so renaming leaves the
  numerics of every `TrainingMethod` seed exactly as they were; switching to a squared error
  would have changed them silently. A dead `μ` keyword was dropped and `λ` made type-generic (it
  defaulted to a `Float64` literal, which promoted a `Float32`/`Float16` loss to `Float64`).

- **`box_init_plain` requires an element type and takes an `rng`.** See *Fixed*.

### Fixed

- **`VISE.integrate!` corrupted its output on any restart.** It sized `internal_values` and
  `each_step_solution` as `n₂-n₁+1` but indexed them by `n`, so every `n₁ > 1` left the first
  `n₁-1` slots `#undef` and ran off the end. This is the same bug that had already been found
  and fixed in the network integrators' `integrate!`, comment and all; the VISE copy of the loop
  was never updated. Both containers also had abstract element types (`Vector{Matrix}`,
  `Vector{Vector}`), now concrete.

- **The Documenter build failed on two unresolvable cross-references.** The new `VISEBasis`
  docstring links `[`VISE`](@ref)` and the new `VNN_ansatz` one links `[`NN_ansatz`](@ref)`,
  and neither target had a docstring for `@autodocs` to pick up — so `makedocs` terminated with
  `encountered an error [:cross_references]` before rendering. Both now have one: `VISE` gains
  the constructor documentation it never had (including the three-element `integrate` return,
  which no page stated), and `NN_ansatz` states the ansatz and why it needs no boundary-point
  parameter gradients.

- **`VISE.record_finer_solution!` replaced its cache buffer instead of filling it.**
  `tem_W[d] = x[start_idx:start_idx+W_size-1]` rebinds the slot to a freshly allocated copy of
  the slice, so the cache ended each step holding different arrays than the ones it was
  constructed with, at one allocation per degree of freedom per step. `copyto!` into the
  existing buffer, as everywhere else.

- **`box_init_plain` reseeded Julia's global RNG as a side effect of a default argument.** The
  keyword defaulted to the *expression* `Random.seed!(1)`, which is evaluated on every call that
  omits it: `DenseNet`'s LSGD seed calls it three times in a row, so it reseeded the global RNG
  three times and drew all three layers from the same freshly-seeded stream — correlated, not
  independent — discarding the `Random.seed!(42)` the caller had just done. It also defaulted to
  `Float32` while every call site omitted the type, so a `Float64` DenseNet drew its weights at
  single precision and converted on assignment, in contradiction of the package's "no silent
  upcast" invariant and invisible to a test that checks the `eltype` of the result.

- **`VISE` and `CGVINodal` trait functions did not reach the framework.** `isexplicit`,
  `isimplicit`, `issymmetric` and `issymplectic` were defined *unqualified*. None of the four is
  imported into this module, so each definition created a new, shadowing
  `NonlinearIntegrators.isexplicit` rather than extending `GeometricIntegratorsBase`'s generic —
  and the framework kept answering `missing` for all of them. It mattered most for
  `CGVINodal`, where `issymplectic = true` is a real claim about the continuous-Galerkin
  construction and was the one property downstream code could have selected the integrator on.
  The network integrators had always qualified theirs.

- **`VISEBasis` no longer builds its compiled functions with `eval`.**
  `Symbolics.eval(Symbolics.build_function(…))` added methods in a newer world age than the
  caller's, so constructing a basis and evaluating it within one function body raised
  `MethodError: … The applicable method may be too new`. It only appeared to work because the
  sole test built the basis at top level, where world age advances between statements.
  `build_function(…; expression = Val(false))` returns a `RuntimeGeneratedFunction` instead —
  no `eval`, no world-age barrier, and a concrete type.

- The OGA *Precision* page said `[compat]` pins GeometricIntegratorsBase 0.5; it has required
  0.6.3 since the SimpleSolvers 0.12 upgrade. The argument for the bound — an `f_abstol` that
  scales with `datatype(problem)`, and defaults that merge with the caller's options rather than
  being substituted away — is unchanged.

- **The documentation deploys again on a tag.** `deploydocs` was called with `devurl = "stable"`,
  publishing `main` at `/stable/`. Its default `versions` is `["stable" => "v^", "v#.#", devurl =>
  devurl]`, so that put two entries under the one name — the symlink to the newest release, and the
  devurl directory — and the `v0.2.0` tag build died with *``link `"stable" => "v0.2.0"` cannot
  overwrite `devurl = stable` with the same name``* after building and cloning `gh-pages`, before
  pushing. Nothing was published.

  The misconfiguration is as old as the `deploydocs` call and could not have shown up earlier: the
  Documenter workflow only deploys a *release* build on a tag push, and the repository had no
  version tags at all until 0.2.0, so `v^` matched nothing and the link was never attempted.
  Making the first release is what exposed it.

  `devurl` is now absent, i.e. Documenter's default of `"dev"`: `main` goes to `/dev/`, each tag to
  `/vX.Y.Z/`, and `/stable/` is the symlink to the newest release. **This moves published URLs** —
  `/stable/` served `main` before and now means the release. `/v0.2.0/` itself will not appear
  retroactively, the tag carrying the `make.jl` it was built with; it lands from the next tagged
  release onwards. The `/stable/` tree currently on `gh-pages` was built from the `main` commit the
  tag points at, so it holds the 0.2.0 documentation already.

### Changed

- **The OGA section gains an at-a-glance comparison and documents the adapter layer.** Three
  tables at the top of *Algorithms* compare the dictionaries, the selection rules and the fits
  on what they add, what they cost and how they behave on a dependent atom — the design-level
  view, next to the measured ranking in *Studies* and the prescriptive list in *Usage*. Two
  implementation decisions that previously reached the manual only through docstrings are now
  on the page: the `rtol` default of `PivotedQR`/`TruncatedSVD` (`eps(T)·max(4, k)`, and why
  not `sqrt(eps(T))` — that is the scale of the rank-gain floor, so truncating there would
  discard the directions selection just admitted), and the power-of-two dictionary rescaling
  that opens the greedy loop.

  *Usage* gains the glue between `oga_fit` and the integrators, which `src/oga/adapters.jl`
  had but no page stated: the seed runs **one independent greedy fit per degree of freedom**,
  its target is the `initial_trajectory_method` estimate rather than the solution, and the node
  count and Simpson weights both come from `extrapolation_substep` — which is where the `M = 11`
  assumed throughout *Algorithms* comes from. Also that `TrainingMethod` is an alternative seed
  for `ShallowNet`, and that `show_status` is what prints the per-component neuron count,
  residual and rejection count — off by default, see *Breaking* above.

- **The Newton hot path no longer allocates gratuitously.** Measured bytes per `residual!` call
  (Float64, S = 4, R = 8, D = 1), before → after:

  | integrator | before | after | |
  |---|---|---|---|
  | `ShallowNet` | 21 344 | 11 424 | 1.9× |
  | `ShallowNetReversible` | 26 176 | 11 424 | 2.3× |
  | `ShallowNetAutodiff` | 211 968 | 51 584 | 4.1× |
  | `ShallowNetAutodiffReversible` | 216 800 | 51 584 | 4.2× |

  The substantive items: six cache arrays in the autodiff integrators were written on every
  residual evaluation and **never read anywhere**, along with the two `ForwardDiff.gradient`
  calls that existed only to fill them; `DVDθ` was evaluated *twice* per quadrature node in the
  symbolic pair, once for `a` and again for `dvdWc`/`dvdbc`, although one call returns both;
  `apply_NN` materialised three slices of its parameter vector plus three broadcast temporaries
  per call, inside a `ForwardDiff.gradient` and again inside a nested gradient-of-a-derivative;
  `ps_vec` was allocated up to `2D+1` times per `components!` call across three loops that each
  recomputed the same gather; the one-element network inputs `[quad_nodes[j]]`, `[zero(ST)]`,
  `[one(ST)]` allocated per node per dimension; and `s̃` was allocated in all seven caches and
  never read or written.

- **`cache(int, ST)` is now inferable.** `CacheType` built its return type from *runtime* fields
  (`method.basis.S`, `method.common.extrapolation_substep`), so it returned
  `ShallowNetCache{Float64, _A, 8, _B} where {_A, _B}` — not concrete. That is the type the
  framework's `CacheDict` lookup asserts against, so every value read out of the cache was `Any`.
  Those parameters were phantom: no field type mentioned them and nothing dispatched on them.
  They are ordinary constructor arguments now. For the autodiff integrators this was the root of
  thirteen runtime dispatches, `ps_vec::Any` poisoning every gradient call downstream.

- **`ForwardDiff.gradient` replaced by `gradient!` on the ansatz derivatives.** `gradient(f, x)`
  chooses its chunk size from `length(x)`, a runtime value here, so its return type is not
  inferable and came back `Any`. The in-place form returns the buffer it was given.

- **The four shallow-net caches are two.** Within each pair they were byte-identical apart from
  the struct name and one line — the length of the unknown vector — which is now a constructor
  argument. `SymbolicShallowNetCache` and `AutodiffShallowNetCache` live in
  `network_integrator_core.jl`. Likewise `DenseNet`'s parameter packing, which appeared verbatim
  in four places as a loop in which four of the five assignments did not depend on the loop
  variable, is now `densenet_pack!`/`densenet_unpack!`.

- **`update!`'s package-local second form is now `update_solution!`.** Splitting the update into
  "run `components!`, then write the cache into `sol`" is this package's own convention — the
  framework has no such form — and defining it as a fourth `update!` method gave it a signature
  ambiguous against the framework's own. Five of the eight ambiguities Aqua reported were this;
  the three that remain come from following the framework's documented extension signature and
  are not reachable.

- **VISE is typed.** `VISE.quadrature` and eight `VISECache` fields were `::Any`, and their
  contents `Vector{Any}` because the builders started from `mat = []`.

- **`VISE` gains `record_grid_points`,** matching the five network integrators. The recording
  grid was a hard-coded 41 in two places that had to agree by hand — the `stage_values` buffer
  in `VISECache` and the loop in `record_finer_solution!` — and the latter built its nodes with
  `collect(0:1/40:1)`, i.e. in `Float64` whatever precision the run was started at. The grid is
  built at the working element type now, the way the network integrators build theirs.

- **Dead code removed:** `default_iparams` (three definitions, no call sites),
  `GaussQuadrature64`/`GaussQuadrature128`, four unused ansatz partial derivatives, the `X`
  field of the autodiff shallow-net cache (allocated per cache, indexed nowhere — `s̃`'s
  counterpart, and only the *symbolic* pair reads its `X`), a duplicate
  `update!` override in `ShallowNetReversible`, and a commented-out second copy of the ansatz in
  `shallownet_autodiff_reversible.jl` that made the file look self-contained when it in fact
  depends on its sibling being included first. `Int(S/2)`-style float arithmetic in index
  expressions became `S ÷ 2`.

### Tests

- **The five per-integrator unit files are one table-driven file.** They were structurally
  identical — each declared its own copy of the same three-element extrapolation list, then
  repeated the same accuracy block and cross-product loop, varying only the constructor and one
  tolerance. Two of them differed in 27 of 44 lines, every one a type-name substitution plus a
  single number. `testsetup.jl` gains the shared `EXTRAPOLATIONS`, `ho_accuracy_problem`,
  `accuracy_guard`, `dispatch_case` and `assert_finite_endpoint`.

- **Bases are memoised.** The suite performed ~72 SymbolicNeuralNetworks code-generation runs to
  obtain about two distinct objects per element type, and `.githooks/pre-push` pays that on
  every push.

- **New gates:** per-integrator `@allocated` budgets on `residual!` and `@inferred`; Aqua's full
  suite; and a `D = 2` layout guard for the network integrators — every layout mistake between
  `components!`, `residual!` and `update!` collapses to the identity at `D = 1`, which is why
  the linear reference integrator's unit file already carried the equivalent guard before both
  moved upstream with `CGVINodal` (see *Breaking*). VISE's test went from one Float64 step
  asserting only finiteness to a five-step accuracy assertion (its ansatz is exact for the
  harmonic oscillator), a restart guard, and trait checks.

- **Test dependencies moved to `test/Project.toml`**, so Aqua and JET stay out of the package's
  own dependency graph. JET's analysis is a developer script,
  `test/quality/jet_residual.jl`, rather than a suite assertion — see the note in
  `test/quality/aqua_jet.jl` for why.

## [0.2.0] - 2026-08-16

### Breaking

- **`integrate` returns `(sol, internal_values)` for every network integrator.**
  `NonLinear_OneLayer_GML` used to return a named tuple carrying per-step instrumentation
  (`sol`, `mse_err_list`, `abs_err_list`, `training_time_list`, `solving_time_list`, …)
  while the other four returned the two-element tuple, so nothing could be written
  generically across them. The instrumentation cache fields are gone with it; the benchmark
  harness therefore reports only `total_secs`, the wall clock around `integrate`, and its
  CSV drops the `solve_secs` column (17 → 16 fields). Callers reading `res.sol` must
  destructure: `sol, internal_values = integrate(...)`.
- **Constructor keywords renamed.** `nstages` → `extrapolation_substep` (it counts
  sub-steps of the warm-start extrapolation, not quadrature stages) and
  `initial_trajectory` → `initial_trajectory_method` (to match `initial_guess_method`).
  Applies to all five network integrators and to `PR_Integrator`. New keyword
  `record_grid_points = 41` replaces the hard-coded 41-point recording grid.
- **`stages_compute!` is renamed `record_finer_solution!`.** It never computed quadrature
  stages; it samples the converged ansatz on a finer grid for plotting.
- Removed the unused `use_hamiltonian_loss` keyword from all one-layer integrators and
  `problem_initial_hamitltonian` from `NonLinear_OneLayer_GML`.
- `issymplectic` now genuinely returns `missing` for every `NetworkIntegratorMethod`.
  The previous per-integrator definitions were *bare*, so — `GeometricIntegratorsBase`
  exporting the name and the module only doing `using` — they defined a shadowing
  `NonlinearIntegrators.issymplectic` that nothing ever called; the trait fell through to
  the framework's `missing`. The definitions are now qualified and therefore live, and the
  value is stated as `missing` rather than the `true` that a refactor would otherwise have
  introduced by accident: symplecticity is not established for an ansatz whose parameters
  are refitted every step.
- **`OGA1d_Legacy` is renamed `OGA1dNormalEquations`.** The new name says what the
  variant *is* — the reference implementation from the original paper, solving the fit
  through the normal equations in a `Float64` island — rather than merely that it came
  first. Callers passing `initial_guess_method = OGA1d_Legacy()` must update; there is no
  deprecation shim: the type only ever existed on `main`, never in a tagged release. The
  argument for a version bump that this entry used to carry — that a downstream `[compat]`
  bound on `0.2` should fail at resolve time rather than at run time with an `UndefVarError`
  — no longer applies: 0.2.0 *is* this release, so there is no earlier tag for such a bound
  to name. Known downstream: SolverBenchmark's `nonlinear_onelayer_method` defaults to this
  seed, and takes it from `main` rather than from a registered version.
- **`Time_reversible_OneLayer` and `Time_Reversible_Hardcode` now reject a basis with an
  odd number of neurons.** Both represent the step with neurons in mirrored pairs and store
  only the `S/2` independent hidden parameters, so an odd `S` was never usable: it
  previously failed at the first time step with an `InexactError` out of `Int(S/2)` in
  `components!`, several call levels from the cause. It is now an `ArgumentError` at
  construction. `oga_fit` enforces the same condition for any caller of the shared greedy
  loop — an odd `nneurons` under a mirrored symmetry would place one neuron fewer than
  asked and leave the last at `(0, 0)`, which is the duplicated-neuron state `fill_unused`
  exists to prevent.
- `initial_params!` is unified on the three-argument form `initial_params!(int, method,
  sol)`. The two boundary-ansatz integrators already needed `sol`; the two `OneLayer` ones
  and `NonLinear_DenseNet_GML` took two arguments, so the seed could not be written
  generically across all of them. Only relevant to code defining its own
  `InitialParametersMethod`.

### Added

- **`ShallowNetBasis{T}(σ, S; symbolic = false)`** builds the network without compiling the
  symbolic derivatives. `ShallowNetAutodiff` and `ShallowNetAutodiffReversible` differentiate
  their ansatz with `ForwardDiff` at run time and never read `dqdθ`, `V_func` or `dvdθ`, so
  for them the build was pure overhead — 15 ms against 29 ns for `tanh` at `S = 8`, Float64,
  once the code generation itself has been compiled. The three integrators that *do* read those
  fields (`ShallowNet`, `ShallowNetReversible`, `DenseNet`) now reject such a basis in their
  constructor instead of failing on a `nothing` call inside `components!`. The new predicate
  `has_symbolic_derivatives(basis)` is exported.

- **`cse` and `inplace` keywords on `ShallowNetBasis` and `DenseNetBasis`**, forwarded to
  `SymbolicNeuralNetworks.build_nn_function`. Both default to `true`, which is also what that
  package uses — pinned here rather than left implicit, so an upstream change cannot silently
  change the code generation — and they exist to be turned *off*:
  `cse = false, inplace = false` re-emits the forward pass shared by the gradient blocks once
  per block and evaluates a batch out of place, which is what the new benchmark measures the
  two settings against each other for. `inplace = false` is also what a caller who wants to
  differentiate the kernels with `Zygote` would need, since the in-place form mutates its
  output.

- **A `ForwardDiff` cross-check of the compiled derivatives**, in
  `test/unit/dispatch_variants_unit.jl`, over both bases and both `TEST_TYPES`. `dqdθ`, `dvdθ`
  and `V_func` are compared against `ForwardDiff` over a flattened parameter vector, which
  reaches the network through `basis.NN` and so shares no code with the symbolic path beyond
  the network itself — and, unlike `NI.∂NN_ansatz_∂params`, does not require the hand-written
  ansatz to match. The flattened lengths are asserted too (`3S`, and `NP` for `DenseNetBasis`),
  which pins the layout `components!` slices out of.

  Until this, the only kernel-level assertion was `cse+inplace` against `plain` — one symbolic
  expression under two code-generation settings, which catches a wrong code path but not a
  wrong expression. That is what made the `symbolic_pullback` → `symbolic_parameter_gradient`
  move riskier than it reads: the scalar return shape changed with the name, and indexing the
  new return value with `[1]` yields the first parameter *leaf* rather than an error, so a
  version of the update that kept the index would have compiled a silently truncated gradient.
  The check that caught that by hand now runs in CI.

- **`benchmark/compare_derivative_backends.jl`**, comparing `ShallowNet` /
  `ShallowNetReversible` (symbolic derivatives) against `ShallowNetAutodiff` /
  `ShallowNetAutodiffReversible` (`ForwardDiff`), with the symbolic pair run under both
  code-generation settings. Three measurements: the one-off basis build, the end-to-end solve
  split into a cold and a warm run, and the derivative kernels timed in isolation. Measured at
  Float64, `tanh`, median time and bytes per call:

  | S | kernel | `cse+inplace` | `plain` | `ForwardDiff` |
  |---|---|---|---|---|
  | 4 | `dqdθ` | 0.042 µs / 528 B | 0.083 µs / 528 B | 1.375 µs / 6448 B |
  | 4 | `dvdθ` | 0.083 µs / 528 B | 0.125 µs / 528 B | 1.500 µs / 8128 B |
  | 8 | `dqdθ` | 0.083 µs / 720 B | 0.125 µs / 720 B | 2.792 µs / 16784 B |
  | 8 | `dvdθ` | 0.083 µs / 720 B | 0.250 µs / 720 B | 3.416 µs / 22928 B |
  | 16 | `dqdθ` | 0.125 µs / 1136 B | 0.792 µs / 2304 B | 7.791 µs / 54096 B |
  | 16 | `dvdθ` | 0.167 µs / 1136 B | 1.042 µs / 2304 B | 9.291 µs / 77136 B |

  The compiled kernels run 18–62× faster than `ForwardDiff` and allocate 12–68× less; within
  the symbolic backend, `cse+inplace` pulls ahead of `plain` as the network widens (1.5–2.0×
  at `S = 4`, 6.2–6.3× at `S = 16`). Timer resolution is ~0.042 µs, so the narrow rows are one
  tick apart and should be read as such.

  Note what the file does *not* claim. The two backends use different ansätze (raw network
  vs. boundary-interpolating) and different default OGA seeds, so accuracy and iteration
  counts compare methods, not backends. And while the two codegen settings agree to machine
  epsilon at the kernel level (≤ 8e-17 at Float64), they do *not* agree end to end: the residual
  stalls near the round-off floor, so a last-bit difference decides which iterate Newton
  accepts. The report measures that amplification rather than asserting it away. See
  `benchmark/README.md`.

- **New dictionaries.** `WeightBiasGrid2d` is a genuine 2-D grid over `(w, b)`, with
  log₂-spaced weight magnitudes crossed with the bias grid. For a positively homogeneous
  activation the weight magnitude is redundant — `σ(wx+b) = |w|ᵏσ(sign(w)x + b/|w|)`, so
  only the sign carries shape information, which is why the `{±1} × (bias grid)` set is
  complete for `ReLUᵏ` — but ELU and GELU are not homogeneous, and for them `|w|` is a real
  length-scale parameter. Restricting the weight axis to `{±1}` recovers the 1-D
  dictionary exactly, so this is a strict generalisation. `AngularGrid` places atoms on
  rays through the origin of `(w, b)` space, which is the dictionary the underlying
  approximation theory is stated for, and samples uniformly in atom space rather than
  uniformly in bias. `Refined` wraps any dictionary and polishes the selected atom off the
  grid by a derivative-free local search, decoupling accuracy from dictionary size.
- **New selection rules.** `NormalizedProjection` scores by
  `|⟨r,g⟩_w| / ‖g‖_w`, the textbook greedy criterion, which is scale-invariant and so
  mandatory for a 2-D dictionary. `OrthogonalProjection` scores against the part of the
  atom orthogonal to those already selected — the actual orthogonal-greedy criterion rather
  than matching pursuit — and refuses any atom whose orthogonal part has collapsed. That
  is the direct fix for the observed reduced-precision failure: an atom adding no new
  direction can no longer be selected, which is the condition that used to surface as
  `SingularException: zero pivot found at index 3` out of four neurons.
- **New fits.** `IncrementalQR` maintains the factorisation across greedy steps
  (`O(k·n)` per step instead of `O(k²·n)`, and its `Q` powers the orthogonal selection
  score for free). `PivotedQR` and `TruncatedSVD` are rank-revealing; both are hand-rolled
  because `qr(A, ColumnNorm())` and `svd` are LAPACK-only and therefore do not exist at
  `Float16`, the precision that needs them. `NormalEquationsFit` exposes the Gram solve
  with the ridge and the `Float64` island as independent switches, so "island vs working
  precision" and "ridge vs no ridge" are ablations on one code path.
- `oga_check_precision`, called once per fit: throws if the activation does not evaluate at
  the working precision. The `max(0.0, x)^k`-instead-of-`max(zero(x), x)^k` trap promotes
  the whole seed to `Float64` and is otherwise visible only as suspiciously good
  half-precision accuracy.
- `test/unit/oga_kernels.jl`: direct coverage of the OGA numerics at `Float16`, `Float32`
  and `Float64` — previously they were exercised only through full integrations. Includes
  the `eltype === T` / `@inferred` no-upcast gate over every dictionary × selection × fit
  combination, the `OGA1d` atom-selection pin, verification of the hand-rolled
  factorisations against LAPACK, and a check that the normalised and orthogonal selection
  rules find the brute-force optimal first atom (which raw projection, by design, does
  not).
- **The Orthogonal Greedy Algorithm documentation is now a six-page section** — Overview,
  Theory, Algorithms, Usage, Precision, Studies — replacing the single page. *Theory* derives
  the selection criterion from the one-step residual reduction (which is also where the
  rank-gain floor comes from), gives the dictionary-completeness argument for positively
  homogeneous activations and shows where it fails for smooth ones, and sets out the
  conditioning analysis. *Algorithms* documents each of the four dictionaries, three selection
  rules, five fits and four guard rails with its mechanism, implementation, cost and when to
  choose it. *Usage* covers presets, composing configurations, per-integrator behaviour,
  reading `OGAResult`'s diagnostics, and extending with a new component. *Precision* states the
  no-implicit-conversion invariant and how it is enforced. *Studies* reports the measurements
  with their methodology and caveats.
- New studies in `scripts/` (not `benchmark/`, which holds the integrator-suite benchmarks and
  is driven by the docs build), replacing `benchmark/oga_comparison.jl`: `oga_fit_study.jl` measures seed
  quality with no integrator and no Newton solve (the two are otherwise confounded),
  `oga_sweep.jl` runs the end-to-end harmonic-oscillator sweep over variant × precision ×
  regularization factor × activation in a `ReLUᵏ` stage and a smooth-activation stage, and
  `oga_double_pendulum.jl` repeats a reduced grid at a single λ on the problem the seed
  fails hardest on. `regularization_factor` is swept as `2^k √eps(T)` rather than as
  absolute values, so the shift is scaled to the precision it protects — and `f_abstol` is
  scaled the same way, at `256·eps(T)`. The latter is not cosmetic: the solver's default
  `f_abstol` is `1.78e-15`, an absolute `Float64`-scaled value that `Float32` and `Float16`
  cannot reach, so a reduced-precision run sits at its residual floor and burns the whole
  iteration budget while parked on the right answer. Measured before the fix, `ReLU³` at
  `Float32` reported 1000 iterations at every regularization factor with an accuracy of
  `1.8e-7` — read as
  non-convergence, that made the entire `Float32` column an artefact of the tolerance rather
  than a fact about the seed. Runs that do exhaust the budget are recorded as `maxiter`
  rather than `ok`, and runs whose final state leaves the working precision as `upcast`.
- Shared OGA numerical helpers, now in `src/oga/numerics.jl`:
  - `weighted_lstsq(Φ, w, y)` — quadrature-weighted least squares via QR on the
    `√w`-scaled design matrix, with a Tikhonov-ridged fallback that only engages
    when the plain solve returns a non-finite result (the genuinely
    rank-deficient `Float16` case).
  - `oga_norm_floor(T, ref) = sqrt(eps(T)) · ref` — precision-scaled floor for
    the dictionary-normalization guard.
  - `oga_tikhonov(G; C = 100) = C · eps(T) · tr(G) / n` — precision-scaled
    Tikhonov floor (used as the ridge in the `weighted_lstsq` fallback).
  - `bias_grid(lo, hi, n, T)` — index-based construction of the bias grid.
- A coherence guard in the greedy selection that blocks atoms whose
  quadrature-weighted L² coherence with an already-selected atom exceeds
  `1 - sqrt(eps(T))`. It is inert at `Float64`/`Float32` and only bites at
  `Float16`, where it keeps the selected neurons linearly independent.
- Documentation section describing the findings, the reformulated algorithm and
  its references, with a self-contained didactic `Float16` example.

### Changed

- **`SimpleSolvers` 0.11 → 0.12.1, and `GeometricOptimizers` comes from the registry.** The
  `[sources]` git pin is **gone**: GeometricOptimizers 0.2.0 is now in General, and its registered
  copy requires SimpleSolvers 0.12, which is what forces the SimpleSolvers bump here. Two of the
  three entries under *Known issues* below close with it — this package can be tagged again, and
  **Julia 1.10 can install it again**, `[sources]` having been the Pkg 1.11 feature that made the
  three 1.10 CI jobs unsatisfiable. The `[sources]` explanations in `benchmark/Project.toml` and
  `scripts/Project.toml`, which existed only to say why the pin was *not* repeated there, go with
  it.

  SimpleSolvers 0.12 is breaking in one way that reaches this package: a `NonlinearSolver` no
  longer emits line-search warnings from inside its iteration, so a rejected line search reports to
  its caller through the returned status and to nobody at all if the caller drops it. See the next
  entry. Its other two breaks do not apply — nothing here constructs a `NonlinearSolverStatus`, and
  the one third-party `LinesearchMethod` in the dependency graph is GeometricOptimizers'
  `DecayingStatic`, which implements `solve_with_status` — the side of the rewritten contract that
  is now the one to implement — and has `solve` derived from it, so it was unaffected.

- **The nonlinear solves use `solve_with_status!`**, and hand the status to
  `check_solver_status`, which GeometricIntegratorsBase 0.6.3 adds as the single place a step's
  solve outcome is acted on. All three sites: the network integrators' shared `integrate_step!`,
  `CGVINodal`'s and `VISE`'s. `check_solver_status` is silent by default — SimpleSolvers remains
  the one voice that reports a failed solve — so nothing changes in what a run prints. It replaces
  the commented-out `print_solver_status` / `check_solver_status` stubs, which named this exact
  function and had never been able to call it.

  `CGVINodal` and `VISE` also move to the **state-taking** form. Both are `GeometricIntegrator`s
  and so carry a persistent `solverstate`, which the three-argument call they used ignored,
  allocating a fresh `NonlinearSolverState` on every time step. The network integrators already
  passed theirs. That form of `solve_with_status!` is new in SimpleSolvers 0.12.1.

- **`ShallowNet`'s `TrainingMethod` seeding runs through `GeometricOptimizers.solve!`** instead of
  a hand-rolled epoch loop, and reads the `OptimizerResult` it returns. The epoch budget moves from
  a `for` range to `max_iterations`, because `solve!` runs its own loop against
  `meets_stopping_criteria`; `warn_iterations = 0` goes with it, since reaching a 50 000-epoch
  budget is the normal outcome here rather than a diagnosis, and at the default of 1000 `solve!`
  would print its warning once per dimension per time step.

  **The trained seed can differ.** The loop makes the same `solver_step!` calls in the same order,
  so a run that uses its whole budget is unchanged; but `solve!` may also stop *early*, on the
  convergence criteria or on a non-finite iterate, where the old loop always burned all `nepochs`.
  Since this only produces the initial guess for the Newton solve that follows, an earlier stop
  costs iterations in that solve rather than accuracy in the result. The debug line now reports the
  epochs actually spent and whether the optimizer converged, instead of asserting the budget.

  In practice it does *not* stop early at these settings, and that is by construction rather than
  by luck: `allow_f_increases` defaults to `true`, so `Adam` overshooting on one step does not end
  the solve, and `DecayingStatic` is still taking steps of `η₂ = 5e-5` at the horizon — eleven
  orders of magnitude above the `x_abstol` of `2eps`, which is the gate that would have to fire.
  What the assessment costs is one extra objective evaluation per epoch: `solve!` builds an
  `OptimizerStatus` after every `solver_step!`, which the hand-rolled loop did not.

  There is no `solve_with_status!` for a GeometricOptimizers optimizer — see *Open Issues*.

- **The two `DenseNet` seeding loops stay hand-rolled**, deliberately. `TrainingMethod`'s breaks
  early on the loss, and `LSGD`'s re-solves the `L3` layer by least squares *inside* every epoch;
  `solve!` has a hook for neither. They therefore still check no optimizer status — recorded under
  *Open Issues*.

- **The hardcoded-ansatz helpers of `ShallowNetAutodiff` / `ShallowNetAutodiffReversible`
  spell "ansatz" correctly.** `NN_anstaz`, `VNN_anstaz`, `VNN_anstaz_zygote`,
  `∂NN_anstaz_∂params`, `∂VNN_anstaz_∂params`, `∂NN_anstaz_∂q̄`, `∂NN_anstaz_∂q`,
  `∂VNN_anstaz_∂q̄` and `∂VNN_anstaz_∂q` became `*_ansatz_*`. Names only; no behaviour
  changed. None of them is exported, and the only call site outside `src/` was
  `benchmark/compare_derivative_backends.jl`, which reaches them through the `NI.` prefix
  and was updated with them.

- **`SymbolicNeuralNetworks` 0.4 → 0.5**, and with it `AbstractNeuralNetworks` ≥ 0.6.4, which
  is where 0.5 takes `input_dimension`/`output_dimension` from. 0.5 is a refactor of the whole
  package below its exported surface, with no deprecation shims, but only one of its breaking
  changes reaches this package: `symbolic_pullback` is now `symbolic_parameter_gradient`, and
  for a *scalar* expression it returns the parameter-shaped gradient directly instead of a
  one-element array holding it. Both bases were differentiating a scalar somewhere and
  unwrapping the array afterwards, so the unwrapping went away with it.

  Everything else the release changes is invisible here. `nn.input` became a `Vector{Num}`
  rather than a `Symbolics.Arr` — this package only ever passes it through, and
  `build_nn_function` accepts either. `build_nn_function` now returns an
  `InPlaceBatchedFunction`/`OutOfPlaceBatchedFunction` instead of a closure, which makes
  `NetworkBasisCore`'s `QWFT`/`VT`/`VWFT` type parameters concrete and inferable at no source
  cost. `Jacobian` flattens a non-vector argument with `vec`, which our one-element case never
  notices. Verified kernel by kernel against `ForwardDiff`: `dqdθ`, `dvdθ` and `V_func` agree
  to round-off for both bases (≤ 5.6e-17 at Float64).

  `DenseNetBasis` now builds `dvdθ` the way `ShallowNetBasis` does, by differentiating the
  scalar entry of the 1×1 Jacobian rather than the whole array. The two bases had drifted
  apart, and under 0.5 the array form wraps a one-element array of equation-set functions in
  an extra indirection for nothing. `DVDθ` in `DenseNet.components!` consequently returns a
  parameter set like `DQDθ` does, and the `[1,1]` that used to unwrap it is gone.

  That left the two constructors' derivative blocks identical up to which network they are
  handed, so they are now one function: `build_shallownet_derivatives` became
  `build_network_derivatives` and moved beside `NetworkBasisCore`, whose four symbolic slots
  it fills. Both bases call it. Unexported, and the only reference outside `src/` was a
  comment in `benchmark/compare_derivative_backends.jl`.

  `benchmark/compare_derivative_backends.jl` was re-run against 0.5 and the tables above are
  its output; the two codegen settings still agree to round-off (≤ 8e-17 at Float64, ≤ 8e-8 at
  Float32) and `cse` still buys about 4× on the `DenseNetBasis` build. The absolute build
  times quoted in the docstrings moved with the release and were re-measured with it.

- **`SymbolicNeuralNetworks` 0.3 → 0.4.** A performance release with a source-compatible API:
  code generation now performs common-subexpression elimination, batches are evaluated by an
  in-place kernel writing into a single preallocated array, and an equation *set* (which is
  what a symbolic parameter gradient is) is generated as one function rather than one per leaf.
  Measured here: `ShallowNetBasis` construction 1.6–2.0× faster, `DenseNetBasis` 4.1×
  (3.22 s → 0.79 s — the deeper network is where re-emitting the shared forward pass hurt
  most). No call site changed; the new `cse` and `inplace` keywords are set to the fast path,
  which is also what they default to upstream, and are now exposed on the bases (see *Added*).

  The build-time and run-time wins come from different halves. For a *shallow* net `cse`
  costs nothing to build and buys nothing at `S = 4`, while generating the in-place kernel is
  the expensive half of the build (0.24 s against 0.017 s for `tanh` at `S = 8`) and is what
  pays it back at evaluation time. For `DenseNetBasis` it is the other way round: `cse` is the
  whole 4.1×.

  Two things to know. The in-place result cannot be differentiated with `Zygote`, which is
  fine here — the only `Zygote.gradient` in the package (`VNN_ansatz_zygote`) differentiates
  a hand-written ansatz, and the generated kernels only ever see `ForwardDiff.Dual`. And the
  output element type is now promoted over the *inputs* rather than inferred from the
  expression, so a `Float32`/`Float16` network whose generated code contains a `Float64`
  constant is rounded rather than widened — what the no-silent-upcast invariant wants, but it
  can shift reduced-precision results. The `ShallowNet` Float64 accuracy guard moved by 2 ulp
  (`0.38012229853795865` → `0.38012229853795837`).

- **BREAKING: every exported type and every source file has been renamed** to line up with
  GeometricIntegrators. The old names are gone; there are no deprecation shims. Nothing about
  the numerics changed — this is purely nomenclature.

  Source files now sit in one lowercase directory per method family. `src/network_basis/` and
  `src/network_integrators/` merge into `src/nvi/` (network variational integrators),
  `src/CGVI_standard/` becomes `src/cgvi/`, and `src/SINDy_methods/` becomes `src/vise/`,
  joining the existing `src/oga/`. Test, script, benchmark and documentation files follow the
  same scheme. Within a directory each file is named after what it defines — `shallownet.jl`,
  `shallownet_basis.jl`, `densenet.jl`, `densenet_basis.jl`, `vise.jl`, `vise_basis.jl`,
  `cgvi.jl` — so the `Linear`/`NonLinear` and `_Int` markers disappear along with the type
  names that carried them.

  Integrators keep the bare family name and carry the variant as a suffix:

  | old | new |
  | --- | --- |
  | `NonLinear_OneLayer_GML` | `ShallowNet` |
  | `Hardcode_int` | `ShallowNetAutodiff` |
  | `Time_reversible_OneLayer` | `ShallowNetReversible` |
  | `Time_Reversible_Hardcode` | `ShallowNetAutodiffReversible` |
  | `NonLinear_DenseNet_GML` | `DenseNet` |
  | `CGVI_standard` | `CGVINodal` |
  | `PR_Integrator` | `VISE` |

  Bases take the `...Basis` names, so each matches the file that defines it, and the per-family
  abstract supertypes gain an `Abstract` prefix to make room:

  | old | new |
  | --- | --- |
  | `OneLayerNetwork_GML` | `ShallowNetBasis` |
  | `DenseNet_GML` | `DenseNetBasis` |
  | `OneLayerNetBasis` (abstract) | `AbstractShallowNetBasis` |
  | `DenseNetBasis` (abstract) | `AbstractDenseNetBasis` |
  | `PR_Basis` | `VISEBasis` |

  `OneLayerMethod` becomes `ShallowNetMethod`, and every `*Cache` follows its method. A call
  site now reads `ShallowNet(ShallowNetBasis{T}(tanh, 8), quad)`.

  Three of the new names say something the old ones did not:

  - `Autodiff` replaces `Hardcode`. The distinction is the derivative backend: these two
    integrators differentiate a hand-written ansatz with `ForwardDiff`, where `ShallowNet` and
    `ShallowNetReversible` use derivatives compiled ahead of time by `SymbolicNeuralNetworks`.
  - `CGVINodal` replaces `CGVI_standard`. It is not a copy of `GeometricIntegrators.CGVI`:
    upstream solves for all `S` basis coefficients plus the endpoint momentum (`D*(S+1)`
    unknowns), whereas this one pins `X[1] = q̄`, reads `q` back off the last coefficient and
    computes `p` explicitly, leaving `D*(S-1)`. That reduction requires an interpolatory basis
    with nodes at both endpoints — the coefficients *are* nodal values. The name also avoids a
    binding clash for anyone loading both packages, as `benchmark/` and `scripts/` do.
  - `VISE` replaces `PR_Integrator`, matching what the documentation has always called it.

  The `_GML` suffixes are dropped throughout: GeometricMachineLearning stopped being a
  dependency earlier in this same release cycle, so they pointed at nothing.

  In `benchmark/`, the environment variables `GML_BENCH_PRESET` and `SKIP_GML_BENCH` become
  `SHALLOWNET_BENCH_PRESET` and `SKIP_SHALLOWNET_BENCH`, and the combined-report figure prefix
  changes from `onelayer_gml_benchmark` to `shallownet_benchmark`. Result CSVs written before
  this change still parse, but the combined figures are written under the new prefix.

  In `scripts/`, the JLD2 result keys are renamed with everything else: `HO_PR_sol_q` becomes
  `HO_vise_sol_q`, and so on for the Pendulum, PerturbedPendulum and HenonHeiles families.
  The writer (`test_vise.jl`) and both readers (`vise_plot.jl`, `find_optimal_results.jl`) were
  changed together, so they remain consistent — but **`.jld2` files produced before this change
  can no longer be read by the plotting scripts**, since the keys they contain no longer exist.
  Re-run the sweep, or rename the keys in place. `scripts/results/` is git-ignored, so nothing
  in the repository is affected.

- **Upgraded to QuadratureRules 0.2 and CompactBasisFunctions 0.3**, along with
  GeometricIntegratorsBase 0.6, GeometricEquations 0.21 and SimpleSolvers 0.11. The source side was
  already done — `basis` and `nnodes` come from `GeometricBase` and `nbasis` from
  `CompactBasisFunctions`, which is what the new versions require. RungeKutta 0.6 is satisfied
  vacuously: it is not a dependency of this package at all any more (see below).
- Zygote compat widened to `0.6, 0.7`; the graph resolves to 0.7.12. Zygote remains a direct
  dependency for `VNN_ansatz_zygote`, which supplies the velocity of the hardcoded ansatz in
  `ShallowNetAutodiff` and `ShallowNetAutodiffReversible`.
- **`ImplicitMidpoint` now comes from `GeometricIntegratorsBase`** for the
  `IntegratorExtrapolation` warm start and `VISE`, and requires 0.6: the warm start
  integrates a LODE sub-problem and reads `p` back out of it to seed the momentum degree of
  freedom, which needs that release's `IODEProblem`/`LODEProblem` methods rather than an ODE-only
  implicit midpoint.

- **The network training loops now use `GeometricOptimizers` instead of
  `GeometricMachineLearning`.** The optimizer functionality has been retired from
  GeometricMachineLearning into GeometricOptimizers, so `Optimizer` /
  `AdamOptimizerWithDecay` / `GradientOptimizer` / `optimization_step!` are replaced by
  `Optimizer(ps, loss; algorithm, linesearch)` plus `solver_step!`/`update!`, with `Adam` and
  `GradientMethod` supplying only a *direction* and the learning rate living in the line
  search. The learning-rate schedule is preserved:
  `DecayingStatic(T; η₁ = 1e-3, η₂ = 5e-5, n = nepochs)` matches
  `AdamOptimizerWithDecay(nepochs, 1e-3, 5e-5)`, both decaying the step size as `γ^t · η₁` with the
  same `γ = exp(log(η₂/η₁)/n)`. The optimizer method and line search are now built at the
  parameter element type, where the old call passed Float64 constants regardless. Trained weights
  are nevertheless not bit-identical to previous releases': the bias-correction algebra inside the
  Adam moment update differs, and gradients now come from the optimizer's own `GradientAutodiff`
  rather than from explicit `Zygote.gradient` calls in the loops.
- New internal helpers `optimizer_params` / `network_params`
  (`src/nvi/utilities.jl`) convert between the nested per-layer parameters of
  `AbstractNeuralNetworks` and the flat `NamedTuple` of arrays that GeometricOptimizers
  accepts. They alias rather than copy, so the optimizer's in-place updates remain visible
  through `PNN.params`. Both are `@generated`: written as ordinary code they build their key
  set with `Symbol(lname, :_, f)` at run time, which inference cannot fold, so
  `optimizer_params` returned an abstract `NamedTuple` and `network_params` — which runs inside
  the differentiated loss on every gradient evaluation — was inferred no better.

- **Shared code for the five network integrators is extracted into
  `NetworkIntegratorCore` and `NetworkBasisCore`.** Each method struct now holds a
  `common::NetworkIntegratorCore` (with `getproperty` forwarding, so `method.basis` and
  friends keep working) plus only the fields that are genuinely its own; the accessors,
  traits, `initial_guess!`, the three `initial_trajectory!` methods, `residual!`, both
  `update!`s, `integrate_step!` and `integrate!` exist once instead of five times. The five
  concrete caches subtype a shared `NetworkIntegratorCache`. This is the second axis of the
  same decomposition as `src/oga/`: that release factored out *which neurons the seed
  picks*, this one factors out *the step machinery around it*.
- `NoExtrapolation` is now available to all five integrators, not just
  `NonLinear_OneLayer_GML`.
- Docstrings added to every exported method, basis and option type; the landing page gains
  a type-hierarchy overview and a runnable example.
- The docs build now fails immediately, naming the files, when the Benchmarks page
  references a figure the sweep did not produce — previously a batch of Documenter
  cross-reference errors half an hour into the build.
- **All OGA code now lives in `src/oga/`, behind one composable seed type.** The three
  axes of the algorithm — which candidate neurons are on offer, how the greedy step ranks
  them, and how the output weights are refit — are independent, and are now fields of a
  single `OGA{Dictionary,Selection,Fit}` rather than a type per combination. The named
  presets `OGA1d`, `OGA1dStable`, `OGA2d` and `OGASphere` are corners of it; `OGA1d()`
  keeps its previous behaviour exactly, including which atoms it selects (pinned by
  `test/unit/oga_kernels.jl`, since normalising before selection steers the Newton solve
  into a different and empirically worse basin).
- **All four network integrators share one greedy implementation.** `oga_fit` is
  integrator-agnostic: it takes a dictionary spec, an activation, quadrature nodes and
  weights, and a target, and returns neuron parameters. Previously each integrator carried
  its own copy of the loop, and the four copies had drifted into four different guard-rail
  policies — `Hardcode_int` normalised for selection, the two `OneLayer` variants
  normalised only for coherence, and `Time_reversible_Hardcode_int` had neither a norm
  floor nor any deduplication. The per-integrator differences that remain are declared
  rather than reimplemented: the `t(1-t)` ansatz modulation, whether neurons come in
  mirrored pairs with shared or independent output weights, and — for `Hardcode_int` — that
  its greedy step ranks candidates by the *normalized* inner product where the other three
  use the raw one. Which of the two an integrator uses changes which neurons get selected
  and hence which basin the Newton solve lands in, so each keeps the rule it was tuned with
  (`OGA1dNormalized()` is `Hardcode_int`'s constructor default) rather than inheriting a
  single shared one.
- The greedy loop rescales the dictionary by a single **power of two** so the largest atom
  has norm ≈ 1. At `Float16` squared quantities overflow long before the values do — a
  `ReLU³` atom of norm 43 squares to 1874, and two of those multiply past the 65504
  ceiling. A power of two is exact in binary floating point, so `Float64`/`Float32` atom
  selection is bit-for-bit unchanged.
- Every fit is now guaranteed to return a finite result with one entry per selected atom,
  enforced once in `oga_solve` rather than per fit. This closed two real gaps: Julia's
  generic `\` *throws* `SingularException` on a rank-deficient matrix rather than returning
  garbage (so the default fit could put a `SingularException` back on the seed path at
  `Float16` — the exact failure the reformulation exists to remove), and the pivoted-QR
  fit could return `Inf`/`NaN` from a division by a pivot that survived truncation.
- **The Orthogonal Greedy Algorithm (OGA) initial guess is now precision-generic.**
  Previously the OGA seed that warm-starts the Newton solve in the network
  integrators was assembled in `Float64` regardless of the solver's working type,
  because the least-squares step used the normal equations `Φ diag(w) Φᵀ`, whose
  condition number is `κ(Φ)²` and which becomes rank-deficient in reduced
  precision. The seed is now built entirely at the working type
  `T = eltype(nlsolution(int))`, so the whole path (dictionary construction,
  greedy selection, least-squares fit) is GPU-portable and consistent with the
  rest of the solver. This affects `NonLinear_OneLayer_GML`, `Hardcode_int`,
  `Time_reversible_OneLayer`, and `Time_reversible_Hardcode_int`. See the
  "Orthogonal Greedy Algorithm initial guess" section of the documentation for
  the full analysis.
- The greedy least-squares fit now uses a **QR factorization of the `√w`-scaled
  design matrix** (conditioned on `κ(Φ)` instead of `κ(Φ)²`) instead of forming
  and solving the Gram matrix. This removes the need for the `Float64` island and
  lets the fit run at `Float32`/`Float16`.
- **`[compat]` now requires GeometricIntegratorsBase 0.5, GeometricIntegrators 0.17,
  SimpleSolvers 0.10 and GeometricProblems 0.8.** The lower bounds are raised deliberately,
  not routinely: under GeometricIntegratorsBase 0.4 the default `f_abstol` was the `Float64`
  constant `8eps() = 1.78e-15` regardless of the working precision — unreachable at `Float32`
  and `Float16` — *and* the whole default set was substituted away as soon as a caller passed
  any option, so `integrate(prob, method; max_iterations = ...)` actually ran with
  `f_abstol = 0` and lost `min_iterations = 1` with it. 0.5 scales the tolerance with
  `datatype(problem)` and merges the defaults with the caller's options, which is what makes
  a reduced-precision run able to converge at all rather than sit at its residual floor
  burning the iteration budget. The documentation now describes that behaviour, so the bound
  makes the description true.
- **The benchmark suite's network width is now measured per problem, and the Toda lattice is
  excluded from the documentation build.** `S` decides the accuracy the shallow-network ansatz
  can represent, and therefore whether the nonlinear solve has a reachable target at all: too
  narrow, and the residual floors above the tolerance while the solve iterates to its cap.
  Measured at `Float64`/`tanh`/`DogLeg`, `quick`'s previous `S = 4` reached `ref_err = 2.8e-06`
  on the harmonic oscillator in 1000 iterations, where `S = 10` reaches `3.2e-14` in about 100.
  The widths are now 10 (harmonic oscillator), 8 (pendulum) and 10 (double pendulum). The
  pendulum's is an optimum rather than a maximum — its degenerate `ϑ` leaves the parameter
  Jacobian singular, so a wider network enlarges the null space and `S = 12` diverges outright.
  The cost is at half precision, and is a deliberate trade rather than an oversight: on the
  harmonic oscillator's full quick grid, `Float16` convergence falls from 17/36 at `S = 4` to
  12/36 at `S = 8` and 9/36 at `S = 10`, while the best `Float64` `ref_err` improves from
  2.8e-06 to 3.4e-14. A wider network puts more nearly dependent columns in the parameter
  Jacobian, and 11 bits of mantissa cannot separate them. Accuracy is what the suite reports and
  half precision is studied on its own terms in the OGA section, so the widths favour `Float64`;
  `S` is the knob if that priority ever inverts. See "The half-precision trade-off" on the
  Benchmarks page. The Toda lattice has no measured width yet, which puts its quick grid at ~5 h against
  ~7 min for the other three, so it is out of the docs build until it has one;
  `benchmark/run_toda_lattice.jl` and the `full` preset still run it.
- `quick` no longer overrides `max_iterations`, using the solver default of 1000; the `maxiter`
  status reads the cap that actually applied off the solver configuration rather than assuming
  it. `SOLVERS_QUICK` gains `Newton`/`Backtracking` alongside `DogLeg`, so every precision has
  at least one strategy that converges.
- **The benchmark suite no longer records a stalled solve as converged.** `integrate`
  returns a finite state after exhausting `max_iterations`, and
  `benchmark/gml_benchmark_common.jl` classified on finiteness alone, so a run that burned
  its whole iteration budget was counted as `ok` — concentrated in exactly the
  reduced-precision rows the suite is read for. Those are now `maxiter`, its own status,
  matching the rule the OGA studies in `scripts/` already used. Accuracy and drift are
  still recorded for them, so a stall can be told apart from a divergence. The reported
  convergence counts on the Benchmarks page drop accordingly; they were measured, not
  estimated, and the earlier ones overstated convergence.

### Removed

- **`GeometricIntegrators` is no longer a dependency**; the package builds on
  `GeometricIntegratorsBase` alone. Every `GeometricIntegrators.Integrators.X` extension point was
  already a `GeometricIntegratorsBase` generic imported into that module, so those call sites are
  simply requalified. `GeometricEquations` replaces it in `[deps]` because GeometricIntegrators was
  re-exporting it — that is where `AbstractProblemIODE`, `StateVariable` and `initial_conditions`
  come from, and GeometricIntegratorsBase does not pass them on. `create_internal_stage_vector` was
  the only genuinely GeometricIntegrators-local name and is now defined in
  `src/nvi/utilities.jl`. Consequences: `RungeKutta` and `GenericLinearAlgebra`
  leave the dependency graph entirely. Runge-Kutta reference integrators such as `Gauss(8)` are
  only ever needed by the `benchmark/` and `scripts/` environments, which declare
  GeometricIntegrators themselves.
- **`GeometricMachineLearning` is no longer a dependency.** Once the optimizer calls moved to
  GeometricOptimizers, its only remaining use was `GeometricMachineLearning.NeuralNetwork`, which
  it `import`s straight from `AbstractNeuralNetworks` — the same object — so the call site now
  names `AbstractNeuralNetworks.NeuralNetwork` directly. The `_GML` suffixes on the basis and
  integrator types, which recorded that provenance, are dropped by the renaming above.
- `ContinuumArrays` is no longer a dependency; it had no use in `src/`. The quasi-array indexing
  and `grid` come from `CompactBasisFunctions`, which carries `ContinuumArrays` itself.
- `GeometricProblems` moved from `[deps]` to the test target — its only use in `src/` was the
  dead `SINDy_methods/PR_Pretraining.jl`, now retired to `obsolete/script/`. That file was
  never `include`d and called into `Flux`, which was never a dependency.
- Unused imports in `src/NonlinearIntegrators.jl`: `relative_maximum_error` (replaced by the
  `GeometricSolution` and `timesteps` the source actually names), `Options`, `NonlinearSolver`,
  `DogLeg`, and a no-op `using Base`.
- `Optimisers` is no longer a dependency. It was carried as a bare `using` with no call site
  anywhere in `src/`; the training loops it once served moved to GeometricMachineLearning long
  before this release and now to GeometricOptimizers.

### Fixed

- **The `residual!` of the autodiff pair no longer accumulates in `Float64` at reduced
  precision.** Three `Float64` literals sat in the `p̄` row of the residual — `(1.0 -
  quad_nodes[j])` and `(-1.0)` in `src/nvi/shallownet_autodiff.jl:390-391`, `(-1.0)` in
  `src/nvi/shallownet_autodiff_reversible.jl:401` — where they stand in for the analytic
  boundary derivatives `∂q_h/∂q̄ = 1-t` and `∂v_h/∂q̄ = -1`. The accumulator `z` starts as
  `zero(ST)`, and during the Newton solve `ST` is a `ForwardDiff.Dual`; multiplying by a
  `Float64` literal promotes it, so at `Float32` the residual was summed as
  `Dual{…,Float64}` and only rounded back on the write into `b::Vector{ST}`. That is a
  silent upcast the suite cannot see — `assert_no_upcast` checks the eltype of the final
  state, which is converted back — and it retypes `z` mid-loop on the Newton path. They are
  now integer literals, `(1 - quad_nodes[j])` and `(-1)`, which is the idiom
  `shallownet_autodiff_reversible.jl:400` already used and which takes the precision of the
  operand instead of imposing one. `Float64` results are bit-identical; `Float32` moves by
  round-off. Found while reviewing the `*_anstaz_*` → `*_ansatz_*` rename, which is what
  drew attention to these hand-written copies of the boundary derivatives.

- **`CGVINodal` (formerly `CGVI_standard`) can integrate problems with more than one degree of
  freedom.** Found while diffing it against `GeometricIntegrators.CGVI` for the rename above, and
  pre-existing rather than introduced by it: a `D = 2` run (Lagrange basis on 4 Lobatto nodes)
  died in the first step with `SingularException: Zero pivot found at index 6`, against
  `D*(S-1) = 6` unknowns.

  Four places index the flat vector of `S-1` free basis coefficients per degree of freedom, and
  two of them — `initial_guess!` (`x[D*(i-1)+k]`) and `residual!` (`b[D + D*(i-1)+k]`) — already
  agreed on *degree of freedom fastest, basis index slowest*. The other two did not:

  - `components!` unpacked the solution as `C.X[s+1][d] = x[D*(d-1)+s]`, which is neither
    convention. At `D = 2, S = 4` that read `x[3]` twice and never read `x[6]`, leaving column 6
    of the Jacobian identically zero — the zero pivot. It now reads `x[D*(s-1)+d]`.
  - `update!` assigned `sol.q .= nlsolution(int)[end]`, broadcasting one scalar across all `D`
    components of `q`. It now takes the last basis coefficient per degree of freedom from `C.X`,
    which the basis being interpolatory at the end of the interval makes the new position.

  Both corrections are the identity at `D = 1`, so the existing `D = 1` guards are unchanged to
  the last bit. `test/unit/cgvi_unit.jl` gains a `D = 2` regression test built on
  `CoupledHarmonicOscillator` with the coupling parameter set to zero, which decouples it into two
  independent oscillators with different frequencies and different initial conditions, so each
  degree of freedom is checked against its own closed-form solution and a layout mistake cannot
  hide behind a merely worse number. Only this reference integrator was affected; the network
  integrators and `VISE` already handled `D > 1`.
- The package loads on Julia 1.13 again. `GenericLinearAlgebra` overwrites a `LinearAlgebra`
  method, which 1.13 forbids during precompilation, and that took `RungeKutta` and hence
  `GeometricIntegrators` down with it. Both have left the dependency graph.

- **`nbasis` resolved to an empty local function.** `CompactBasisFunctions` exports
  `basis`/`nbasis`, and a bare top-level definition under `using` creates a *new* function
  rather than extending the imported one. With definitions split between bare and qualified
  forms, every internal `nbasis(method(int))` call raised `MethodError`. Both names are now
  imported explicitly, so a bare definition anywhere extends the right generic.
- **`HermiteExtrapolation` was unusable, in four separate ways.** Widening the test matrix to
  the full (seed × extrapolation) cross product surfaced all of them; none was reachable
  before, because no test or benchmark drove that combination through these integrators.
  - `default_iguess` returned this package's `IntegratorExtrapolation` for `Hardcode_int`,
    `Time_Reversible_Hardcode` and `Time_reversible_OneLayer`. `iguess` is the *framework's*
    vocabulary — the extrapolation `GeometricIntegratorsBase.solutionstep!` applies — and it
    has methods only for the framework's own types, so all three raised `MethodError` on the
    first step. The two knobs are now kept distinct: `initial_trajectory_method` selects our
    code path, `iguess` is left to the framework.
  - The `soltmp` named tuple passed to `solutionstep!` used the field names `v`/`f`, but the
    `AbstractProblemIODE` method reads `q̇`/`ṗ` — a `FieldError` once dispatch succeeded.
    (`NonLinear_DenseNet_GML`'s override already had the right names, which is why it was the
    only one that got as far as a solve.)
  - `Hardcode_int` and `Time_Reversible_Hardcode` wrote the extrapolated positions into the
    *output-weight* slots of `x` and never populated `network_labels` — which is what the OGA
    seed reads. The seed therefore fitted the boundary ansatz to an all-zero target and
    overwrote the slots the extrapolation had just filled. They now fill `network_labels`.
  - Both also stored `p̃` in `x[D*S+k]`, which for the boundary ansatz is the endpoint
    *position* unknown, not the momentum; they now store `q̃` there, matching their own
    `IntegratorExtrapolation` methods.

  Two failures that looked like independent numerical fragilities were symptoms of the
  third item above: `OGA1dNormalEquations` raising `SingularException` (its Gram matrix was
  rank-deficient because the fit target was all zeros, not because of its κ(Φ)²
  conditioning) and `NonLinear_DenseNet_GML` raising `NaN detected in direction vector!` for
  both of its seeds. Both converge now.

  Note that a real Hermite warm start needs `initialguess = HermiteExtrapolation()` on the
  integrator as well: with the framework default (`NoInitialGuess`) `solutionstep!` is a
  no-op, so `initial_trajectory_method` alone selects the code path but extrapolates nothing.
  This is what the benchmark harness has always done, and the tests now do it too.
- `internal_values` in the shared `integrate!` is indexed from `n₁`, not from 1: a restart
  with `n₁ > 1` previously left the leading slots `#undef` and indexed past the end.
- `Time_reversible_Hardcode`'s `HermiteExtrapolation` override was missing a local binding
  for `network_inputs` (a latent `UndefVarError`).
- **`PR_Integrator` could not take a step.** `integrate_step!` called
  `solve!(solver, x, args)`, which matches no `SimpleSolvers.solve!` method — the argument
  order is `(x, solver, args)`, as in `CGVI_standard` and the shared `integrate_step!`. It
  went unnoticed because `test/unit/pr_integrator_unit.jl` existed but was never `include`d
  by `runtests.jl`; it now is.
- Dropped the `BSplineKit` and `Infiltrator` dependencies; neither was used by `src/`.
- `Project.toml` gained the missing `[compat]` entries for `julia`, `Logging` and `Test`.

- Replaced the hard-coded regularization/guard constants that were silently
  ineffective in reduced precision:
  - the `1e-12` dictionary-norm guard (which sat below `eps(Float32)` and so
    never fired) is now `oga_norm_floor(T, …)`;
  - the `Gk + 1e-12·I` and `Gk + 1e-14·I` Tikhonov ridges (which round away
    entirely below `eps(Float32)`) are replaced by the precision-scaled ridge in
    `weighted_lstsq`.
- The bias grid is built from an integer-indexed range cast to `T`, avoiding the
  `Float16` "`range step cannot be zero`" trap that occurred when a large
  `dict_amount` overflowed `T(dict_amount)` to `Inf`.
- Removed a stray `global xk_low` from the OGA fit in
  `Time_reversible_Hardcode_int.jl`.

### Known issues

- ~~`GeometricOptimizers` 0.2.0 is taken from git via `[sources]`~~ — **closed.**
  GeometricOptimizers 0.2.0 is in General, the `[sources]` section is gone, and this package can
  be tagged again.
- ~~**Julia 1.10 cannot install this package while that `[sources]` pin is present.**~~ —
  **closed** with the entry above. `[sources]` is a Pkg 1.11 feature that 1.10 ignores, which left
  `GeometricOptimizers = "0.2"` with no candidate; resolving from the registry gives it one. The
  three Julia 1.10 CI jobs should go green. Not verified locally — no 1.10 was run for this
  change.
- **The test suite takes hours on Julia 1.12** — 287 minutes in CI against ~20 on 1.13 and ~10
  on `main` before this release. Measured locally, a two-step `ShallowNet` run with
  `initial_guess_method = TrainingMethod()` takes over 30 minutes on 1.12 and 28.8 seconds on
  1.13; the same integrator with `OGA1d()`, which never touches GeometricOptimizers, takes 28.0
  seconds on 1.12. `LSGD` is affected as well, so it is not specific to `Adam`. The process sits
  in `jl_type_infer`, and `--trace-compile` stops emitting — an inference blowup, not numerical
  work.

  Not the same bug as GeometricOptimizers
  [#35](https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/35), which is in the manifest
  and does not help here. Standalone reproductions of the optimizer usage — construction and
  `solver_step!` in one body, `Adam` + `DecayingStatic`, the loss evaluating an
  `AbstractNeuralNetworks.Chain` at `NeuralNetworkParameters` under the default ForwardDiff
  gradient — all run in about 2 seconds on 1.12. The blowup only appears once that call sits
  inside the `integrate` call graph. Unresolved; 1.13 and 1.10 are unaffected.

- ~~**The documentation build cannot resolve its benchmark environment.**~~ — **closed** by
  GeometricIntegrators 0.18.2. `benchmark/Project.toml` depends on `GeometricIntegrators`, and
  every release up to 0.18.1 pinned `SimpleSolvers = "0.11"` against the 0.12.1 this package now
  requires, so `Pkg` reported *"Unsatisfiable requirements detected for package SimpleSolvers"*
  and the *Install benchmark dependencies* step failed. Nothing in this package could close it —
  the step is not removable, `docs/make.jl` running the `quick` benchmark sweep in that
  environment to regenerate the figures the Benchmarks page embeds, and a git `[sources]` pin
  would not have helped either, GeometricIntegrators `main` having carried the same 0.11 bound.

  0.18.2 requires `GeometricIntegratorsBase = "0.6.3 - 0.6"` and `SimpleSolvers = "0.12.1 - 0.12"`,
  which is exactly this package's pair, and the benchmark environment resolves against it. The job
  had been red on `main` too, by way of the git-pinned GeometricOptimizers, so this was inherited
  rather than introduced by the SimpleSolvers bump.
