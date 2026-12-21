# Known issues

## Environment

### K1 · Julia 1.12 spends hours in type inference

- location: —
- evidence: on the GeometricOptimizers-driven initial-guess
  methods. Unlike the two above it does not clear itself, and it is the only one of that trio
  that is a genuine defect rather than a consequence of depending on an unregistered package.
- kind: defect
- found: 2026-08-14; described in full under [0.2.0] → *Known issues* in `CHANGELOG.md`

### K2 · The Julia 1.13 CI test phase roughly doubled

- location: —
- evidence: , from about 10 minutes for the whole job on
  `main` to 19m57s of tests here, and nothing found so far explains it. No local baseline is
  available to compare against: `main`'s environment no longer resolves, which is what this
  branch exists to fix, so the only local number is 8m19s for this branch — which matches what
  the branch reports and says nothing about the delta. Worth re-measuring once `main` carries
  these changes and a `main` baseline can be taken again.
- kind: defect
- found: 2026-08-14

## Upstream

### K3 · `GeometricOptimizers.GradientMethod` cannot be used with a searching line search

- location: `src/nvi/densenet.jl`
- evidence: on
  Euclidean parameters: `_trial_slope` calls `gradient(cache)` while the first-order caches
  expose `gradient_array`, so it throws `MethodError: no method matching
  gradient(::GradientCache)` — including via the `default_linesearch` that `Optimizer` picks
  when none is given. Recorded under *Not fixed here* in
  [GeometricOptimizers#35](https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/35). The
  LSGD loop in `src/nvi/densenet.jl` works only because it passes `Static` explicitly, and there
  is a comment at that call site saying so.

  **Not re-checked against SimpleSolvers 0.12**, which rewrote the very contract this entry lives
  in: a `LinesearchMethod` now implements `solve_with_status` and gets `solve` derived from it, and
  the generic `solve_with_status` raises rather than deriving itself from `solve`. That is a change
  to how a searching line search is *reached*, not to what `_trial_slope` asks a cache for, so the
  entry is expected to still hold — but nothing here exercises it, because `Static` is still passed
  explicitly. Treat as unverified rather than as confirmed.
- kind: upstream
- found: GeometricOptimizers#35

### K4 · A GeometricOptimizers optimizer has no solve that returns a status.

- location: —
- evidence: The step solve of the network integrators and of `VISE` returns a status, the
  `GeometricSolvers.SolverStatus` of GeometricIntegratorsBase's `solve_step!`; the optimizer side
  has no counterpart. `solve!(x, state, opt)` does return an `OptimizerResult` carrying the
  outcome, which is what the `ShallowNet` seeding loop now reads, so nothing is unreachable —
  but `OptimizerResult` and `OptimizerStatus`, and every accessor the
  seeding loop reads them through (`status`, `isconverged`, `iteration_number`), are none of them
  exported by GeometricOptimizers, so all four call sites reach past the exported surface
  (`GeometricOptimizers.status(result)` and friends). Either exported accessors or a solve that
  returns a status would close it.
- kind: upstream
- found: 2026-08-16

### K5 · The two `DenseNet` seeding loops check no optimizer status.

- location: —
- evidence: They drive the optimizer by hand
  (`increase_iteration_number!` / `solver_step!` / `update!`) because `solve!` has no hook for
  what each of them does inside its epoch — an early exit on the loss for `TrainingMethod`, a
  least-squares re-solve of the `L3` layer for `LSGD`. So the only thing either of them tests is
  its own loss threshold (`5e-8` and `5e-5`, which are also the un-scaled `Float64` literals
  recorded under *Training loops and losses*), and a non-finite iterate or a diverging optimizer
  is invisible to both. Closing this needs either those hooks upstream or a status assembled by
  hand from the state.
- kind: upstream
- found: 2026-08-16

### K33 · `fatou lint` reports false `parse-error` findings

- location: `test/quality/inference_and_allocations.jl:77-79`
- evidence: Measured with fatou 0.20.0: 6 `parse-error` findings, all in
  `test/quality/inference_and_allocations.jl`. fatou reads `(` followed by a macro call with a
  `for` body, e.g. `(@allocated for _ in 1:n … end) ÷ n`, as an unclosed generator, and one site
  then cascades into several findings ("unclosed comprehension", "trailing tokens after
  statement", "unexpected block keyword", "expected `end`"). Julia parses the file without error
  and the suite runs it. The finding has severity `error` and a `# fatou-ignore` comment does not
  suppress it, so the pre-commit hook shows it on each commit that stages this file. The code is
  correct; do not rewrite it to satisfy the linter.
- kind: upstream
- found: 2026-09-13

### K34 · Revise prints EMFILE errors in the test log

- location: `test/quality/jet.jl`
- evidence: JET 0.12 loads Revise, which stays loaded for the rest of the process, and its file
  watcher runs out of file handles. The full suite, `Pkg.test()` on Julia 1.13.1, logged 8
  `UNHANDLED TASK ERROR` blocks, all `FolderMonitor` EMFILE, with the `quality/jet.jl` testset
  added, and 0 on `origin/main` eb124b7, where JET 0.10 has Revise only as a weak dependency. The
  per-file totals are the same on both trees, except for the new `JET` testset (4 pass) and the
  `Aqua` testset, whose skipped JET test left it (10 pass, 1 broken on the base; 10 pass here).
- kind: upstream
- found: 2026-09-28

### K41 · `dense_newton` of `FreeKnotSpline` fails on a `BigFloat` iterate in GeometricSolvers 0.1.0.

- location: `src/free_knot/free_knot_spline.jl` `function dense_newton(`
- evidence: `dense_newton(x -> x .^ 2 .- 2, BigFloat[1], 1e-60, 50)` raises `UndefRefError` in
  `jacobian!!` of `GeometricSolvers.ChunkedForwardDiff` (`chunked.jl:115`), the forward-mode
  Jacobian that the solve computes. The hand-written Newton that `dense_newton` replaces returned
  `√2` in `BigFloat` there, with `|x² − 2| = 1.7e-77`. The three stages of a step build the
  iterate of `dense_newton` from the problem's state, so a problem with a `BigFloat` state passes
  it a `BigFloat` iterate. A `FreeKnotSpline` step on a `BigFloat` state fails without this
  defect too: with the hand-written Newton, stage 1 completes and stage 3 raises
  `MethodError: no method matching eigen!(::Symmetric{BigFloat, Matrix{BigFloat}}; alg::RobustRepresentations, …)`
  at `eigen` in `descend_knots`. The `UndefRefError` ends such a step in stage 1 instead. Only a
  direct call of `dense_newton` loses a result. No test of `FreeKnotSpline` runs a type other
  than `Float64`.
- kind: upstream
- found: 2026-11-30

### K43 · A `regularization_factor` below the range of the problem's type builds a `Float32` integrator with no shift.

- location: `src/nvi/network_integrator_core.jl` `function with_shift(`
- evidence: `with_shift` stores the shift in the `Newton` as `float(μ)`, a `Float64` for a
  `Float64` `μ`, and GeometricSolvers' constructor checks it there (finite and ≥ 0).
  GeometricSolvers' `init`, which builds the solver of the integrator, converts it to the
  problem's type. On a `Float32` `ShallowNet`, `regularization_factor = 1e-46` builds and the
  solver holds the shift `0f0`, so every step runs with no shift and no message. `1e-46` is below
  the smallest `Float32` subnormal, so no `Float32` shift is lost there.
  `regularization_factor = 1e300` converts to `Inf32` in `init`, and the build raises
  GeometricSolvers' `ArgumentError: Newton regularization must be finite and ≥ 0` (measured on
  GeometricIntegratorsBase 0.8.0 and GeometricSolvers 0.1.7). Reproducer, with the helpers of
  `test/helpers/testsetup.jl`:
  `GeometricIntegratorsBase.solver(GeometricIntegrator(ho_problem(Float32), NETWORK_INTEGRATORS[1].make(Float32); regularization_factor = 1e-46)).method.regularization`
  returns `0.0f0`. A check of the shift in the problem's type, at the build, closes it.
- kind: found late
- found: 2026-12-03; a limit of the port's decision W1, which leaves the check of the shift to
  GeometricSolvers' `Newton` constructor

### K45 · An `SVDFactorization` whose factor type is coarser than the iterate gets a cut below that factor's rounding noise.

- location: `src/nvi/network_integrator_core.jl` `function with_cut(::GeometricSolvers.SVDFactorization{TF, Nothing}`
- evidence: `with_cut` gives an `SVDFactorization{TF}` with no `rtol` the cut `eps(T)^(2/3)`,
  3.7e-11 in `Float64`, `T` the real type of the solver's iterate, also where `TF` is coarser than
  `T`. The measurement below was taken with the cut `√eps(T)`. With
  `solver = GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization(Float32))` on
  the `Float64` `ShallowNet` of `ho_problem(Float64)`, `with_cut` stores the cut in `Float32`,
  `rtol = 1.4901161f-8`, and the integrator holds it converted to the iterate's type, an
  `SVDFactorization{Float32, Float64}` with `rtol = 1.4901161193847656e-8` (GeometricIntegratorsBase
  0.8.0, GeometricSolvers 0.1.7). GeometricSolvers' own cut for
  that factor, `√m · eps(Float32)` with `m = 13` unknowns, is 4.3e-7, so the cut can keep singular
  values that lie in the rounding noise of the `Float32` factor. Measured in a cold process
  (Julia 1.13.4, GeometricSolvers 0.1.2, GeometricIntegratorsBase 0.7.4), two steps with
  `regularization_factor = 1e-5, max_iterations = 100` end within 5.6e-17 of the default in the
  maximum norm of `q`, so this case shows no loss; no other case was measured. The workaround is an
  explicit cut, which `with_cut` keeps:
  `GeometricSolvers.SVDFactorization(Float32; rtol = 4.3e-7)` gives the held
  `rtol = 4.3000000005122274e-7`, the `Float32` value `4.3f-7` in the iterate's type.
- kind: found late
- found: 2026-12-04, review of #146; a limit of the decided cut with `T` the real type of the
  iterate

### K48 · On the double pendulum, the midpoint extrapolation of a starting value overflows, and the benchmark records the class `DomainError`.

- location: `benchmark/shallownet_benchmark_common.jl` `function classify_error(`
- evidence: `classify_error` labels an exception that is not a `SingularException` by its type
  name, so a `DomainError` from `integrate` becomes the class `DomainError`, which is not a
  status of the benchmark. On the quick double pendulum (`S = 10`, `R = 16`, midpoint guess,
  `LAMBDAS_FULL`, cap 1000), 84 of the 360 cases end in it, at `Float64` and `Float32` and on
  all four strategies: `Newton/Static` 14 at `Float64` and 10 at `Float32`, and
  `Newton/Backtracking`, `Newton/StrongWolfe` and `DogLeg/-` 10 each at both types; none at
  `Float16`. By step and activation: `dt = 10` gelu 40, `dt = 10` tanh 40, `dt = 1` tanh 3,
  `dt = 0.1` tanh 1; the last four are `Newton/Static` at `Float64`.
  Each `dt = 10` case fails within 0.008 s, before any nonlinear solve: the `solutionstep` of the
  run of a network integrator fills the history with GeometricIntegratorsBase's `initialize!`
  (`src/solutionstep.jl:455`), whose
  `MidpointExtrapolation` (`src/extrapolation/midpoint.jl:318`, `:275`) evaluates the velocity of
  GeometricProblems' double pendulum at an overflowed state, and `θ̇₁`
  (`src/double_pendulum.jl:46`) throws `DomainError with Inf: cos(x) is only defined for finite
  x.` The `dt = 1` tanh `Newton/Static` case at `λ = 0` throws the same exception from the same
  frames, reached on a later step through the starting trajectory of `initial_trajectory!`
  (`src/nvi/network_integrator_core.jl` `tem_sol = integrate(tem_ode`). Measured with the
  steps of `run_case` outside its `try`, on Julia 1.13.4, GeometricSolvers 0.1.5,
  GeometricIntegratorsBase 0.7.5 and GeometricProblems 0.10.3, for `Float64` gelu `dt = 10`
  `Newton/Static`, `Float32` gelu `dt = 10` `DogLeg/-` and `Float64` tanh `dt = 1`
  `Newton/Static`, each at `λ = 0`. The class
  is older than the move to GeometricSolvers: with the SimpleSolvers strategies on `2e8864d`, the
  same sweep also has 84 `DomainError` cases, with the same 80 at `dt = 10` and 3 at `Float16`
  `dt = 10` gelu `Newton/Static`; between the two, 4 `Float64` tanh `Newton/Static` cases at
  `dt ≤ 1` go from `ok` to `DomainError`, 1 goes from `DomainError` to `stalled`, and the 3
  `Float16` cases go to `diverged`.
- kind: upstream
- found: 2026-12-06, the benchmark's move to GeometricSolvers

## Training loops and losses

All of these predate the move to GeometricOptimizers; none is a regression.

### K7 · No call site passes the boundary penalty `λ` of `mae_loss`.

- location: `src/nvi/utilities.jl` `function mae_loss(x, y::AbstractArray{T}, NN, ps; λ = 0) where {T}`
- evidence: `λ` defaults to `0`, which switches off the penalty `λ * |NN(x[1], ps) - y[1]|²`. The four
  calls in `src/nvi/shallownet.jl` and `src/nvi/densenet.jl` do not pass it, so the penalty is dead code.
- kind: dead code
- found: 2026-08-14

### K8 · The early-exit thresholds are Float64 literals

- location: `src/nvi/densenet.jl`
- evidence: : `err < 5e-8` for `TrainingMethod` and
  `err < 5e-5` for `LSGD` in `src/nvi/densenet.jl`. Neither is scaled to the working
  precision, so at `Float32` — where `eps` is 1.2e-7 — the `TrainingMethod` exit is below the
  accuracy a network fit can reach and the loop always runs the full epoch budget. They should
  derive from `eps(PT)` the way the OGA guards now do.
- kind: defect
- found: 2026-08-14

### K9 · `ShallowNet`'s `TrainingMethod` has no early exit at all

- location: —
- evidence: , where the `DenseNet` one does.
  That may well be deliberate, but the asymmetry is undocumented.
- kind: docs
- found: 2026-08-16

### K11 · `DenseNet`'s `TrainingMethod` passes the whole `NeuralNetwork` to `mae_loss`

- location: `src/nvi/densenet.jl` `loss(p) = mae_loss(network_inputs, labels, PNN,`
- evidence: `ShallowNet` passes the bare model, so the loss closure captures more than it needs. Both
  work; they should agree.
- kind: defect
- found: 2026-08-16

### K40 · `ShallowNet`'s `TrainingMethod` fit trains a `Float64` network at every precision.

- location: `src/nvi/shallownet.jl`
- evidence: `initial_params!` for `TrainingMethod` builds the network with
  `PNN = AbstractNeuralNetworks.NeuralNetwork(NN)`, which names no element type, so the fit runs
  in `Float64` at `Float32`. `DenseNet`'s two seeding fits build their network with
  `NeuralNetwork(NN, eltype(network_inputs))`, and the same call fixes this one. No test reads the
  element type of this fit, because it runs inside `initial_params!` and returns nothing.
- kind: defect
- found: 2026-11-01

## Derivative evaluation

Surfaced while updating to `SymbolicNeuralNetworks` 0.4 and writing
`benchmark/compare_derivative_backends.jl`; re-checked against 0.5.

### K14 · The compiled kernels are still called once per quadrature node.

- location: `src/nvi/shallownet.jl:274-293`
- evidence: `components!` evaluates
  `DQDθ`/`DVDθ` node by node — the loops at `src/nvi/shallownet.jl:274-293`,
  `src/nvi/shallownet_reversible.jl:223-242` and `src/nvi/densenet.jl:486-498` — which is
  `2R + 2` calls per dimension per Newton iteration, sixteen of them at the benchmark's
  `R = 8`. `SymbolicNeuralNetworks` evaluates a whole batch through one in-place kernel and a
  single allocation, so the same work is two calls if the nodes are passed as one batch. The
  kernel benchmark puts the per-call cost at 0.042–0.167 µs and the per-call allocation at
  528–1136 B (Float64, re-measured under 0.5), so the saving is a constant factor on the
  Newton path rather than an order of magnitude. Deliberately out of scope for both updates;
  it needs the derivative bookkeeping in `components!` reindexed, and `unflatten`'s batch
  layout (`m × (n·N)`, column-major) worked into the slicing.
- kind: defect
- found: 2026-08-14

## Nonlinear solve conditioning

### K16 · The residual floors above the convergence tolerance, so which iterate Newton accepts depends on last-bit differences.

- location: `benchmark/results/derivative_backends_codegen_agreement.csv`
- evidence: Measured by running the symbolic integrators under both
  code-generation settings, which compute the same derivative to machine epsilon (≤8e-17 at
  Float64, verified in `benchmark/results/derivative_backends_codegen_agreement.csv` and in
  `test/nvi/dispatch_variants_unit.jl`): end to end, 3 of 8 paired `ShallowNet` cases and 4
  of 8 `ShallowNetReversible` cases stop after a different number of iterations, and `ref_err`
  moves by up to 200×. On the harmonic oscillator at Float64, `dt = 1`, both autodiff
  integrators run the full 1000-iteration budget to a residual of 5e-12 / 1e-11 and are
  recorded as `maxiter`. This is the same phenomenon `SimpleSolvers` reports in its give-up
  warning — a floor of the discretisation that no eps-scaled tolerance can bound. Two
  consequences worth writing down: accuracy comparisons between configurations that differ
  only in round-off are not meaningful at this level, and a per-problem convergence tolerance
  above the floor would be more honest than burning the iteration budget.
- kind: defect
- found: 2026-08-14

### K35 · The Newton Jacobian of the ShallowNet integrators is exactly rank deficient at every converged point, by construction of the ansatz.

- location: `src/nvi/shallownet.jl`
- evidence: `julia --startup-file=no --project=scripts scripts/newton_jacobian_rank.jl` reports
  rank 5 of 13 unknowns at `S = 4`, with a gap of nine orders between the fifth and sixth
  singular values, and deficiencies of 8, 9 and 10 on the converged `OGA1d` rows at
  `S = 4, 5, 6`. The script prints the kinks `τᵢ = −bᵢ/wᵢ` and the weights `cᵢ` of each row,
  and they show three mechanisms.

  - **The scaling gauge.** `relu_k` is positively homogeneous, so `(wᵢ, bᵢ, cᵢ) ↦ (λwᵢ, λbᵢ,
    λ⁻ᵏcᵢ)` leaves the ansatz unchanged: `S` null directions.
  - **The polynomial collapse.** Where every pre-activation keeps one sign across the element,
    `max(0, z)ᵏ = zᵏ` and the neuron is a cubic. `OGA1d` at `S = 4` has its kinks at −3.14,
    3.14, −1.65 and 1.35, all outside `[0, 1]`: rank 5 is the cubic's 4 coefficients and `p̃`,
    and the step is the cubic Galerkin step.
  - **Dead neurons.** `OGA1d` at `S = 5, 6` keeps the same four outside kinks and adds neurons
    with kinks inside at 0.499 and 0.314 but `cᵢ` of 6e-8 at `S = 5` and of 4e-9 and 1e-9 at
    `S = 6`, against 0.01 to 0.026 for the four outside kinks, which leaves their `wᵢ` and `bᵢ`
    free.

  In this configuration neither `OGA1dNormalized` nor `OGA1dStable` converges at any `S`; those
  rows are not evidence.

  The solve is not affected: the default solver of every network integrator is GeometricSolvers'
  `Newton` with a truncated SVD, which returns the minimum-norm step. What the
  deficiency costs is that `3S + 1` unknowns carry far fewer degrees of freedom; on the `OGA1d`
  rows, the 5 of a cubic step.

  `scripts/free_knot_rank.jl` tests the design that would remove all three: `w = +1`, an explicit
  cubic part, and the kinks as free knots inside the element. With Gauss 8 on the element, which
  ShallowNet uses, the knots die (`cᵢ ≤ 1e-12`) or fit the quadrature error, and the step is the
  cubic's or worse. With a Gauss rule on each piece between knots there is an accurate,
  nondegenerate stationary point — `S = 4`, endpoint error 1e-13 against 6e-10 for the cubic, no
  gap in the spectrum — but Newton reaches it only from uniform knots. From the OGA-like greedy
  seeds the knots merge, sit at 0 or 1, or leave the element; at best one interior knot survives
  near τ ≈ 0.5, with error 1.6e-11 and the rank still lost. A fix needs that piecewise
  quadrature, the explicit cubic, the gauge, and a solve or a seed that reaches the accurate
  point — a globalised step, descent on the action for example.
- kind: defect
- found: 2026-10-16

### K49 · At `Float16`, the `OGA1dNormalEquations` seed raises `SingularException` in its normal-equations solve, before any Newton step.

- location: `src/oga/normal_equations.jl` `xk = Gk \ rhs`
- evidence: the first case of `oga_sweep.jl` (`Float16`, `relu1`, seed `reference`, λ = 0) and
  of `oga_double_pendulum.jl` (`Float16`, `relu3`, seed `reference`, λ = 16√eps), each run
  through the script's own `run_case`, record status `singular` with `iters = NaN`. The
  exception is a `SingularException` from LinearAlgebra's `checknonsingular`, under
  `initial_params!` in `src/oga/normal_equations.jl` `xk = Gk \ rhs`, and no frame between the
  throw and `run_case` is in the step solve or in GeometricSolvers: the seed throws before any
  solve, so no solver choice changes it. The same cases at `Float32` and `Float64` end `ok` or
  `stalled`. The scripts record the case as `singular` and go on to the next one.
- kind: defect
- found: 2026-12-06

### K52 · A `DenseNet` run with the default options does not converge.

- location: `scripts/default_tolerance_floor.jl`
- evidence: the measurement that `scripts/default_tolerance_floor.jl DenseNet default` repeats,
  on the oscillator over 2 and 10 steps and the coupled oscillator over 3 steps, at
  `regularization_factor` 0 and 1e-5, with `GeometricIntegratorsBase` 0.8.0 and GeometricSolvers
  0.1.8: none of the 12 runs ends
  `Success`. The 6 runs in `Float64` end `MaxIters`; of the 6 in `Float32`, 4 end
  `InternalLineSearchFailed` and 2 `Stalled`. The `floor` mode (`f_abstol = 0`, a cap of 2000)
  ends with the same return codes, so the solve has no round-off floor that a raised
  `f_abstol` could sit above: the report is of non-convergence, not of the tolerance, and
  `DenseNet` keeps `GeometricIntegratorsBase`'s default `f_abstol`. The run warns under
  `on_failure = :warn` and writes the failed `retcode`.
- kind: defect
- found: 2026-12-12, the measurement behind the default `f_abstol` of the ShallowNet families

### K53 · The Newton solve of `ShallowNetAutodiff` stops at a residual norm that does not scale with the precision, up to 1.2e-5 in `Float64` and 5.7e-5 in `Float32`.

- location: `scripts/default_tolerance_floor.jl`
- evidence: `scripts/default_tolerance_floor.jl ShallowNetAutodiff floor` (`f_abstol = 0`, a cap of
  2000), with `GeometricIntegratorsBase` 0.8.1 and GeometricSolvers 0.1.9: in `Float64` every
  step ends `LINESEARCH_FAILED` or `STALLED` after 4 to 23 iterations at a residual norm of
  9.8e-8 to 1.24e-5, and in `Float32` every step ends `STALLED` after one iteration at 8.4e-6 to
  5.7e-5. `ShallowNetAutodiffReversible` shares the ansatz and its parameter gradients
  (`src/nvi/shallownet_autodiff_reversible.jl` `The ansatz (`), and the same script gives it
  3.7e-17 to 1.2e-15 in `Float64` and 1.6e-7 to 1.8e-6 in `Float32`. The level of
  `ShallowNetAutodiff` is therefore not the round-off floor of K16, and its cause is not
  determined. On the oscillator over 10 steps in `Float32` the level grows from 8.4e-6 at step 1
  to 2.6e-5 at step 10. In `Float64` the method keeps `GeometricIntegratorsBase`'s default
  `f_abstol`, so a run reports the failed line search: a default above the level, such as
  1.2e-4, ends the run `Success` but stops each solve before the level that the line search
  reaches, and the error of a long run grows. On the oscillator (q0 = 0.5, step 0.1,
  `regularization_factor = 1e-5`), the error of q at the end with 1.2e-4 and with the default is
  1.42e-4 and 4.02e-5 after 100 steps, 8.65e-4 and 3.71e-5 after 200 steps, and 4.23e-3 and
  2.46e-4 after 1000 steps. In `Float32` the default 6e-4 lies above the level, a run ends
  `Success`, and its error is of the order of that of a run with `f_abstol = 0`: 1.24e-5 and
  1.20e-5 after 100 steps, 1.18e-6 and 2.73e-6 after 200, 4.61e-6 and 7.86e-6 after 1000 (Julia
  1.13.5, `GeometricIntegratorsBase` 0.8.1, GeometricSolvers 0.1.9). A run of 2 steps in
  `Float64` ends at an error of 3.8e-6 with either tolerance, above the bound of
  `test/integration/step_outcome.jl` `function step_error_bound(`.
- kind: defect
- found: 2026-12-12, the measurement behind the default `f_abstol` of the ShallowNet families

### K71 · On the coupled oscillator, `VISE` with the shared chain fails the step solve on every step.

- location: `src/vise/vise.jl`
- evidence: a review probe ran `VISE` with the shared chain
  `nested_symbolic_pr(1, (cos, cos); degree = 1, use_bias = true, out_dim = 2,
  readout_bias = false, channels = (1, 2))` on `CoupledHarmonicOscillator` with its default
  coupling `k = 1`, started at the exact weights of the decoupled problem, over 10 steps of
  `h = 0.1` with Gauss–Legendre of 4 nodes. Each of the 10 steps ends `LINESEARCH_FAILED`,
  `STALLED` or `MAXITERS`, in `Float64` and in `Float32`, and the energy error after 10 steps is
  0.017 in `Float64` against 1.4e-5 in `Float32`. Each step reports its status, so the failure
  of the shared chain is not silent.
  The tests run the shared chain on the decoupled problem (`k = 0`), whose solution it spans,
  and evaluate the residual on the coupled problem without a solve.
- kind: found late
- found: 2026-12-13, review of the `NestedSymbolicBasis` branch

### K72 · On the coupled oscillator, `VISE` with one chain or one expression per degree of freedom reports success while `q₂` stops moving.

- location: `src/vise/vise.jl`
- evidence: the probe of K71, with `NestedSymbolicBasis{T}(dof_chain(), dof_chain())` of
  `test/vise/nested_symbolic_basis.jl` and with the expression basis
  `W_d[1] cos(W_d[2] t + W_d[3])`, each started at the exact weights of the decoupled problem
  (`test/vise/nested_symbolic_basis.jl` `function dof_start(`). In `Float64` all 10 steps end
  `SUCCESS`, and `q₂ = 0.5` on every step, while `p₂` grows to 0.0214 after one step and 0.0421
  after two. The flow moves `q₂` to 0.50107 at `t = 0.1` and 0.50424 at `t = 0.2` (the implicit
  midpoint rule with the step 1e-3). The
  block of the second degree of freedom goes to frequency and phase 0 on the first step, where
  `∂q₂/∂a`, `∂q₂/∂b`, `∂v₂/∂a` and `∂v₂/∂b` vanish, so their equations hold whatever the
  coupling does. In `Float32`, with the SVD cut `√eps(Float32)` and `GeometricIntegratorsBase`'s
  `f_abstol`, 2 of the 10 steps end `SUCCESS`, and `q₂` stays at 0.50107 from the first step on.
  With the default cut `eps(T)^(2/3)`, all 10 steps end `SUCCESS` in `Float32` too, and `q₂ = 0.5`
  on every step, as in `Float64`; `Float64` is unchanged (Julia 1.13.5, GeometricIntegratorsBase
  0.8.2, GeometricSolvers 0.1.9). The base tree, with `VISEBasis` and the expression basis, gives the
  same trajectory in `Float64`, so the cause predates `NestedSymbolicBasis`. The test
  "each coordinate of the coupled oscillator follows the flow on each step" compares each
  coordinate with the flow and marks `q₂` `@test_broken`, with issue #157.
- kind: defect
- found: #155, review

### K54 · On the perturbed pendulum, the step solves of `ShallowNetReversible` stop at a residual norm of 3e-10 to 4e-5, most of them at `MAXITERS`, far above its default `f_abstol` of 5e-13.

- location: `src/nvi/shallownet_reversible.jl`
- evidence: `ShallowNetReversible(ShallowNetBasis{Float64}(act, 4), GaussLegendreQuadrature(Float64, 4); show_status = false, bias_interval = [-π, π], dict_amount = 400)`
  with `act` = `tanh` or `silu(x) = x / (1 + exp(-x))`, integrated on
  `PerturbedPendulum.lodeproblem(timespan = (0.0, 4.0), timestep = 0.4)` of GeometricProblems with
  `max_iterations = 200` and the other options at their defaults, the status of each step read by
  `integrate`'s `callback`. With `tanh`, all 10 steps end `MAXITERS` at a residual norm of 5.0e-6
  to 3.2e-5. With `silu`, steps 1 to 4 end `MAXITERS` at 3.8e-7 to 6.3e-7, step 5 ends
  `LINESEARCH_FAILED` after 49 iterations at 1.8e-9, and steps 6 to 10 end `STALLED` (step 6) or
  `LINESEARCH_FAILED`, after 4 to 7 iterations, at 3.1e-10 to 2.2e-9. Both runs end with
  `retcode = MaxIters`. The default `f_abstol` of the method in `Float64` is 5e-13, and the levels
  are 3 to 8 orders above it. Measured on `1f7cf7b`, which holds the residual fix of #159 (Julia
  1.13.5, GeometricIntegratorsBase 0.8.2, GeometricSolvers 0.1.9, GeometricProblems 0.10.4). The
  default `f_abstol` comes from runs on the oscillators only (`scripts/default_tolerance_floor.jl`).
  The default SVD cut `eps(T)^(2/3)` (`src/nvi/network_integrator_core.jl`
  `svd_cut(::Type{T}) where {T}`) does not close it: in the same run every step ends `MAXITERS`,
  with `tanh` at a median residual norm of 1.3e-5 (at most 3.8e-5), and with `silu` at a median of
  2.0e-6 (at most 3.4e-6), and with `max_iterations = 1000` at a median of 1.3e-6. The cuts
  1e-9 and 1e-10 give the same level for `silu`. The cut `√eps(Float64)`, passed as the
  caller's `SVDFactorization(; rtol)`, gives back the levels above for `silu`: 4 steps
  `MAXITERS`, 5 `LINESEARCH_FAILED` and 1 `STALLED`, at a median of 2.0e-9 (Julia 1.13.5,
  GeometricIntegratorsBase 0.8.2, GeometricSolvers 0.1.9, GeometricProblems 0.10.4).
- kind: defect
- found: #159, review

### K55 · On the perturbed pendulum, 3 of 10 step solves of `ShallowNetAutodiffReversible` with `tanh` stop at a residual norm of up to 6.5e-10, far above its default `f_abstol` of 1.2e-14.

- location: `src/nvi/shallownet_autodiff_reversible.jl` `default_f_abstol(::ShallowNetAutodiffReversible, ::Type{Float64}) = 1.2e-14`
- evidence: the run of K54 with
  `ShallowNetAutodiffReversible(ShallowNetBasis{Float64}(act, 4; symbolic = false), GaussLegendreQuadrature(Float64, 4); …)`
  and all options at their defaults. With `tanh`, no step ends `SUCCESS`: step 1 ends `STALLED`
  and steps 2 to 10 end `LINESEARCH_FAILED`, after 3 to 48 iterations, at a residual norm of
  5.5e-10 to 3.2e-8. With `silu`, 8 steps end `STALLED` and steps 8 and 10 end
  `LINESEARCH_FAILED`, after 3 or 4 iterations, at 1.2e-10 to 1.5e-9. Both runs end with
  `retcode = Stalled`. The default `f_abstol` of 1.2e-14 was measured on the harmonic and the
  coupled oscillator only (`scripts/default_tolerance_floor.jl`), where K53, the entry on
  `ShallowNetAutodiff`, records 3.7e-17 to 1.2e-15 for the same method, on a tree without the
  residual fix of #159. Measured on `1f7cf7b`, with the versions of K54. With the default SVD cut
  `eps(T)^(2/3)` of K54 the same runs give: with `tanh`, 7 steps `SUCCESS`, 2 `STALLED` and 1
  `MAXITERS`, at a residual norm of up to 6.5e-10; with `silu`, all 10 steps `SUCCESS`. With
  Gauss–Legendre of 8 nodes, `tanh` gives 9 steps `SUCCESS` and 1 `STALLED` at 1.8e-11, so the
  rest is not the error of the quadrature alone. With the ReLU³ basis the quadrature is the
  cause: the docstring of `ShallowNetAutodiffReversible` states 8 nodes as the minimum.
- kind: defect
- found: #159, review

### K59 · `ShallowNetAutodiffReversible` with the ReLU³ basis on Gauss–Legendre of 4 nodes fails every step solve of the long runs on the perturbed pendulum and on Hénon–Heiles.

- location: `src/nvi/shallownet_autodiff_reversible.jl` `of at least 8 Gauss–Legendre nodes`
- evidence:
  `ShallowNetAutodiffReversible(get_shallownet_basis(:relu3, 4; symbolic = false), GaussLegendreQuadrature(4); dict_amount = 400)`
  with `regularization_factor = 1e-5, max_iterations = 150`, at the step 0.5, on the problems of
  the long runs of `scripts/ode_benchmark.jl` `function run_study_structure(`, with the status of
  each step read by `integrate`'s `callback`. On `PerturbedPendulum` over `T = 250`, all 500
  steps fail: 299 end `LINESEARCH_FAILED`, 193 `MAXITERS` and 8 `STALLED`, at a residual norm of
  9e-12 to 1.9e-8 (median 3.8e-9); the trajectory error against the reference is 4.8e-9. On
  `:henon_heiles_qp` over `T = 150`, all 300 steps fail: 298 end `MAXITERS` and 2
  `LINESEARCH_FAILED`, at 1.3e-8 to 5.9e-5 (median 8.8e-7); the trajectory error is 4.7e-6. The
  cause is the quadrature, which is too coarse at 4 nodes: the docstring of
  `ShallowNetAutodiffReversible` states 8 nodes as the minimum with ReLU³, and on Gauss-8, which
  every ADRev ReLU³ row of the benchmark uses, the rows `lt-perturbed_pendulum-snadrev-relu3` and
  `lt-henon_heiles_qp-snadrev-relu3` end every step `SUCCESS`, at a residual norm of at most
  1.2e-14 and a final error of 9.8e-15 and 1.3e-11; both rows expect `:ok`. The constructor does
  not check the number of nodes. Measured on `75078cb`: Julia 1.13.5, GeometricIntegratorsBase
  0.8.4, GeometricSolvers 0.1.10, GeometricProblems 0.10.4, the SVD cut `eps(T)^(2/3)`.
- kind: defect
- found: #163, review; K55

### K60 · On the perturbed pendulum, `VISE` with the single-cosine ansatz fails 117 of the 500 step solves of a long run, from step 112, at a residual norm of 1.8e-13 to 1.7e-8.

- location: `src/vise/vise.jl`
- evidence: the row `lt-perturbed_pendulum-vise` of `scripts/ode_benchmark.jl`
  `function run_study_structure(`: `VISE(nb, GaussLegendreQuadrature(8), init)` with the basis and
  start of `build_vise_basis_and_init(:perturbed_pendulum, :paper_single)`, the one-term ansatz
  `W₁ cos(W₂ t + W₃)`, over `T = 250` at the step 0.5 with the default solver options, whose
  `f_abstol` is 1e-13 in `Float64`. Steps 1 to 111 end `SUCCESS`; from step 112 on, 117 of the
  389 steps end `STALLED`, at a residual norm of 1.8e-13 to 1.7e-8 (median 1.5e-9; 12 of them
  below 1e-10), and the converged steps end at a residual norm of at most 9.9e-14. The run ends
  `Stalled`, and the trajectory error against the reference is 7.8e-7. Two runs give the same
  statuses. Whether the floor is a limit of the one-term ansatz on a non-harmonic problem or of
  the solve is not determined. The benchmark marks the row `expected_status = :unconverged` with
  this ID. Measured with the versions of K59. With the SVD cut `√eps` and GeometricIntegratorsBase
  0.8.2, 420 of the 500 steps failed from step 32, at 2e-10 to 1.5e-7, and
  `extrapolation_substep = 100, reset_threshold = 1.0` gave the same statuses there.
- kind: defect
- found: #163, review

### K61 · `ShallowNet` with the ReLU³ basis fails one step solve of the long run on Hénon–Heiles, near `t = 144`, at a residual norm of 2.4e-4.

- location: `src/nvi/shallownet.jl` `default_f_abstol(::ShallowNet, ::Type{Float64}) = 6e-13`
- evidence: the row `lt-henon_heiles_qp-sn-relu3` of `scripts/ode_benchmark.jl`
  `function run_study_structure(`:
  `ShallowNet(get_shallownet_basis(:relu3, 4), GaussLegendreQuadrature(4); dict_amount = 400)`
  with `regularization_factor = 1e-5, max_iterations = 150`, over `T = 150` at the step 0.5. Step
  288 ends `MAXITERS`, at a residual norm of 2.4e-4; the other 299 steps end `SUCCESS`, at a
  median residual norm of 4.2e-15 and at most 5.9e-13. The run ends `MaxIters`, and the
  trajectory error against the reference is at most 1.8e-5. The benchmark marks the row
  `expected_status = :unconverged` with this ID. Measured with the versions of K59. With the SVD
  cut `√eps` and GeometricIntegratorsBase 0.8.2, the same step ended `LINESEARCH_FAILED` with a
  step norm of 0, at 2.5e-7 and a numerical rank of 11, a stationary point of the residual norm
  that is not a zero, in the rank-deficient Jacobian of K35; there it also failed with
  `regularization_factor = 0` (1.3e-7) and with `dict_amount = 1000` (2.1e-8), and at the step
  0.25 step 572 ended `STALLED` at 2.6e-6, at the same time.
- kind: defect
- found: #163, review

### K62 · On the Morse oscillator with `h = 2`, the first `FreeKnotSpline(2)` step raises "the reduced action has no minimum in z", because the action with fixed endpoints is unbounded below there.

- location: `src/free_knot/free_knot_spline.jl` `function descend_knots(`
- evidence: `MorseOscillator.lodeproblem([-0.65], [0.0]; timespan = (0.0, 2.0), timestep = 2.0,
  parameters = (m = 1.0, D = 1.0, a = 1.0, r₀ = 0.0))` of GeometricProblems, integrated with
  `FreeKnotSpline(2)`. The inner solve of stage 2, at uniform knots from the cubic step, starts at
  `|∇A|∞ = 2.9e-3` with a positive definite Hessian of `A` in `z`, eigenvalues 1.1e-4 to 0.29.
  Plain Newton ends `MAXITERS` after 50 iterations with `|∇A|∞ = 2.9e-3`, and `A` does not move.
  With `Newton(; globalization = DogLeg())` the solve ends `MAXITERS` after 2000 iterations at
  `|∇A|∞ = 1.4e-3`, and with `LevenbergMarquardt()` it ends `STALLED` after 856 at 1.3e-3; both
  judge a step by `‖∇A‖`. A trust region on `A` itself, with the exact subproblem by the
  eigenvalues of the Hessian and the radius capped at 0.5, decreases `A` at every step: `|∇A|∞`
  falls to 1.35e-3 after about 4.5 units of `z`, the Hessian then turns indefinite, and `A`
  reaches -1.5e32 after 200 steps; uncapped, it reaches -1e176 in 9 steps. The trajectory runs
  into the exponential wall of the potential, where `-V` is unbounded below, so no stationary
  point of `A` in `z` lies within reach of the start, and no globalisation of the inner solve
  makes the step converge. The step is outside the method's range, as its docstring states.
  Measured on `7b6b0e5` (Julia 1.13.5, GeometricSolvers 0.1.9, GeometricProblems 0.10.4).
  The same step is the first step of the benchmark row `conv-morse_oscillator-freeknot-h2` of
  `scripts/ode_benchmark.jl` `function run_study_convergence(`,
  `FreeKnotSpline(2; quadrature = GaussLegendreQuadrature(4))` with default solver options over
  `T = 10` at `h = 2` (5 steps): the row ends `status = :failed` with `retcode` `ErrorException`,
  "FreeKnotSpline: the reduced action has no minimum in z at t = 0.0.", and computes no step. The
  benchmark marks the row `expected_status = :failed` with this ID. Measured on `607663b` with
  Julia 1.13.5, `NonlinearIntegrators` 0.6.1, `GeometricIntegrators` 0.21.1,
  `GeometricIntegratorsBase` 0.8.4, `GeometricSolvers` 0.1.10 and `GeometricProblems` 0.10.4.
- kind: defect
- found: #163, diagnosis

### K63 · No single default SVD cut converges every measured step solve: at a cut of 5e-9 or below, `ShallowNetAutodiffReversible` with `tanh` and Gauss–Legendre of 2 nodes fails one step on the perturbed pendulum.

- location: `src/nvi/network_integrator_core.jl` `svd_cut(::Type{T}) where {T}`
- evidence: the fixture of the testset "ShallowNetAutodiffReversible symplecticity" of
  `test/nvi/reversible_variational_gradient.jl` (`S = 4`, `PerturbedPendulum` with
  `(ω = 0.7, ϵ = 0.6, ϕ = 0.9)`, `q = 0.43`, `p = 0.27`, one step, `max_iterations = 200`), with
  `tanh` at `h = 0.2` and Gauss–Legendre of 2 nodes: the cut `√eps` ends `SUCCESS` at 1e-16 with
  rank 6 of 9, and each of the cuts 1e-9, 1e-10, 1e-11, 3.7e-11 (the default) and 1e-12 keeps
  rank 8 and ends `LINESEARCH_FAILED` or `STALLED` at 6.5e-11, 8.1e-12, 1.4e-12, 3.3e-12 and
  6.2e-14. Over the 8 solves of the testset's central differences, the cuts `√eps` and 1e-8 end
  all 8 `SUCCESS` at rank 6, and the cuts 5e-9 and 2e-9 end none (at most 6.5e-9 and 7.5e-11).
  With 4 nodes no cut from `√eps` to 1e-12 converges it. The `silu` fixture (`h = 0.4`,
  2 nodes) converges at every one of these cuts. The one-step `S = 6` `ShallowNet` run of
  `test/nvi/network_integrators_unit.jl` ends `SUCCESS` at the cuts 1e-10 and 3.7e-11 and fails
  at each of 1e-9, 2e-9, 5e-9, 1e-8 and `√eps`, so no value of the cut converges both; the
  symplecticity testset passes the cut `√eps` as the caller's solver (Julia
  1.13.5, GeometricIntegratorsBase 0.8.2, GeometricSolvers 0.1.9).
- kind: defect
- found: 2026-12-17, a limit of the decided default cut `eps(T)^(2/3)`; the fixture is from #165

### K64 · With the shift `regularization_factor = 1e-5`, the `S = 6` `ShallowNet` run on the oscillator ends 1 or 2 of 40 step solves `MAXITERS` at the default SVD cut.

- location: `src/nvi/network_integrator_core.jl` `svd_cut(::Type{T}) where {T}`
- evidence: `ShallowNet` with the ReLU³ basis of `S = 6` neurons and Gauss–Legendre of 6 nodes on
  the harmonic oscillator (`m = 1`, `k = 0.5`, `q = 0.5`, `p = 0`), `h = 0.25`, 40 steps,
  `regularization_factor = 1e-5`. With `max_iterations = 120`, the cap of the benchmark harness of
  #163, steps 1 and 36 end `MAXITERS` at a residual norm of 5.0e-5 and 1.2e-6; with the default
  `max_iterations = 1000`, step 36 ends `MAXITERS` at 1.2e-7. With no shift all 40 steps end
  `SUCCESS`. With the cut `√eps` and the shift, 6 steps end `LINESEARCH_FAILED` at 1.6e-7 to
  1.9e-6 at either cap (Julia 1.13.5, GeometricIntegratorsBase 0.8.3, GeometricSolvers 0.1.9).
- kind: defect
- found: #167, review; a limit of the decided default cut `eps(T)^(2/3)`

### K65 · `ShallowNet` with the ReLU³ basis of `S = 6` on Gauss–Legendre of 6 nodes, with no shift, ends 21 of the 28 rows of the convergence ladder unconverged.

- location: `scripts/ode_benchmark.jl` `function run_study_convergence(`
- evidence: the rows `conv-<problem>-sn-relu3-s6-h<h>`:
  `ShallowNet(get_shallownet_basis(:relu3, 6), GaussLegendreQuadrature(6); dict_amount = 400)`
  with `max_iterations = 120` and no `regularization_factor`, over `T = 10` (Kepler with
  `e = 0.7`: over one period, `2π`). Each row gives the `retcode` of the run and, in brackets, the
  largest absolute error of the trajectory against the reference. Harmonic oscillator: `h = 0.125`
  `Stalled` (3.1e-7), `h = 2` `Stalled` (7.7e-4), `h = 5` `MaxIters` (3.4e-3). Perturbed
  pendulum: 0.125 `InternalLineSearchFailed` (1.9e-7), 2 `Stalled` (1.8e-5), 5 `MaxIters`
  (7.7e-4). Morse oscillator: 0.0625 `Stalled` (3.1e-8), 0.125 `Stalled` (1.5e-6), 0.5 `Stalled`
  (4.9e-3), 1 `MaxIters` (9.9e-2), 2 `Stalled` (0.24). Hénon–Heiles: 0.125
  `InternalLineSearchFailed` (1.5e-7), 0.25 `MaxIters` (8.9e-7), 1 `InternalLineSearchFailed`
  (9.9e-6), 2 `MaxIters` (1.2e-3), 5 `MaxIters` (5.4e-3). Kepler: 0.025
  `InternalLineSearchFailed` (1.1e-7), 0.05 `Stalled` (5.6e-6), 0.1 `Stalled` (3.7e-4), 0.2
  `MaxIters` (0.25), 0.4 `MaxIters` (0.71). The other 7 rows end every step `Success`: the
  oscillator and the perturbed pendulum at `h = 0.25`, 0.5 and 1, the Morse oscillator at 0.25 and
  Hénon–Heiles at 0.5. The number of failed steps per row and the cause are not determined. The
  benchmark marks the 21 rows `expected_status = :unconverged` with this ID. Measured on `5d277af`:
  Julia 1.13.5, GeometricIntegratorsBase 0.8.4, GeometricSolvers 0.1.10, GeometricProblems
  0.10.4, the SVD cut `eps(T)^(2/3)`.
- kind: defect
- found: #163, sweep of the harness

### K66 · `ShallowNetAutodiffReversible` with the ReLU³ basis of `S = 4` on Gauss–Legendre of 8 nodes ends 11 of the 28 rows of the convergence ladder and the core row on the Morse oscillator unconverged.

- location: `scripts/ode_benchmark.jl` `function run_study_convergence(`
- evidence: the rows `conv-<problem>-snadrev-relu3-h<h>`:
  `ShallowNetAutodiffReversible(get_shallownet_basis(:relu3, 4; symbolic = false), GaussLegendreQuadrature(8); dict_amount = 400)`
  with `regularization_factor = 1e-5, max_iterations = 120`, over the ladders of K65; `retcode`
  and largest absolute error as there. Harmonic oscillator: `h = 5` `InternalLineSearchFailed`
  (0.20). Perturbed pendulum: 5 `MaxIters` (3.5e-2). Morse oscillator: 0.5
  `InternalLineSearchFailed` (5.3e-2), 1 `MaxIters` (0.93), 2 `InternalLineSearchFailed` (2.6).
  Hénon–Heiles: 1 `InternalLineSearchFailed` (6.4e-3), 2 `MaxIters` (2.9e-2), 5
  `InternalLineSearchFailed` (0.22). Kepler: 0.025 `Stalled` (4.8e-13), 0.2
  `InternalLineSearchFailed` (0.35), 0.4 `MaxIters` (1.75). The other 17 rows end every step
  `Success`. The core row `core-morse_oscillator-snadrev-relu3-s4` of
  `scripts/ode_benchmark.jl` `function run_study_core(`, the same method and options over
  `T = 20` at `h = 0.25`, ends `MaxIters` (1.8e-2); the ladder's row at `h = 0.25` over `T = 10`
  ends `Success`. The number of failed steps per row and the cause are not determined. The
  benchmark marks the 12 rows `expected_status = :unconverged` with this ID. Measured with the
  versions of K65.
- kind: defect
- found: #163, sweep of the harness

### K67 · `VISE` with the single-cosine ansatz ends two rows of the benchmark `MaxIters`: the convergence row on the Morse oscillator at `h = 2` and the core row on the pendulum.

- location: `src/vise/vise.jl`
- evidence: `VISE(nb, GaussLegendreQuadrature(8), init)` with the basis and start of
  `build_vise_basis_and_init(<problem>, :paper_single)` in `scripts/ode_benchmark.jl`. The row
  `conv-morse_oscillator-vise-h2` (default solver options, `T = 10`, `h = 2`) ends `MaxIters`,
  with a largest absolute error of the trajectory of 2.8 against the reference; the row
  `core-pendulum-vise-single` (`max_iterations = 120`, `T = 25`, `h = 0.5`) ends `MaxIters`, with
  3.2e-4. The single-cosine rows of the ladder on the Morse oscillator at `h` from 0.0625 to 1
  and the core rows on the oscillator, the perturbed pendulum, the Morse oscillator and Kepler
  with `e = 0.7` end every step `Success`. The number of failed steps and the cause are not
  determined. The benchmark marks both rows `expected_status = :unconverged` with this ID.
  Measured with the versions of K65.
- kind: defect
- found: #163, sweep of the harness

### K68 · On the Toda lattice of 4 particles, the core rows of `ShallowNet` and of `ShallowNetAutodiffReversible` with the ReLU³ basis of `S = 4` end unconverged.

- location: `scripts/ode_benchmark.jl` `function run_study_core(`
- evidence: over `T = 20` at `h = 0.5`. The row `core-toda_lattice_4-sn-relu3-s4`,
  `ShallowNet(get_shallownet_basis(:relu3, 4), GaussLegendreQuadrature(4); dict_amount = 400)`
  with `regularization_factor = 1e-5, max_iterations = 120`, ends `MaxIters`, with a largest
  absolute error of the trajectory of 8.1e-5 against the reference. The row
  `core-toda_lattice_4-snadrev-relu3-s4`, `ShallowNetAutodiffReversible` of the basis with
  `symbolic = false` on `GaussLegendreQuadrature(8)`, with `regularization_factor = 1e-5,
  max_iterations = 40`, ends `InternalLineSearchFailed`, with 1.1e-2. The row
  `core-toda_lattice_4-snrev-relu3-s4` ends `Success`. The number of failed steps and the cause
  are not determined. The benchmark marks both rows `expected_status = :unconverged` with this
  ID. Measured with the versions of K65.
- kind: defect
- found: #163, sweep of the harness

### K69 · On the double pendulum, the core rows of `ShallowNet`, `ShallowNetReversible` and `ShallowNetAutodiffReversible` with the ReLU³ basis of `S = 4` end `Stalled`.

- location: `scripts/ode_benchmark.jl` `function run_study_core(`
- evidence: over `T = 5` at `h = 0.05`, with `regularization_factor = 1e-5,
  max_iterations = 120`. The rows `core-double_pendulum-sn-relu3-s4` and
  `core-double_pendulum-snrev-relu3-s4` (Gauss–Legendre of 4 nodes) end `Stalled`, each with a
  largest absolute error of the trajectory of 5.7e-6 against the reference, and the row
  `core-double_pendulum-snadrev-relu3-s4` (8 nodes, `symbolic = false`) ends `Stalled`, with
  6.5e-5. The number of failed steps and the cause are not determined. The benchmark marks the
  three rows `expected_status = :unconverged` with this ID. Measured with the versions of K65.
- kind: defect
- found: #163, sweep of the harness

## Dead code and documentation

### K21 · `ShallowNetAutodiff` and `ShallowNetAutodiffReversible` spell the accumulator of `update_solution!` in two ways.

- location: `src/nvi/shallownet_autodiff.jl` `z = zero(eltype(sol.p))`
- evidence: The two integrators are near-copies of each other, so every gratuitous difference is a
  place where a reader has to stop and work out whether it is meaningful. The other file has
  `src/nvi/shallownet_autodiff_reversible.jl` `z = zero(DT)`. Same type, two spellings; `zero(DT)`
  is the one that says where the type comes from.
- kind: defect
- found: 2026-08-14

### K22 · `docs/src/index.md` renders past Documenter's `size_threshold_warn`

- location: `docs/src/index.md`
- evidence: (118 KiB against
  100 KiB), warning on every build. Still well under the 200 KiB hard threshold. It wants
  splitting into per-family pages, which is a docs reorganisation rather than a fix.
- kind: docs
- found: 2026-08-14

### K46 · `compare_float16_activations.jl` labels its strategy `DogLeg`, but it measures `Newton/Backtracking`.

- location: `benchmark/compare_float16_activations.jl:3`
- evidence: the script takes `const STRAT = SOLVERS_QUICK[1]` with the comment `# DogLeg`
  (`:69`), and its header (`:3`) and its report text (`:137`) name the `DogLeg` solver.
  `SOLVERS_QUICK` is a `filter` over `SOLVERS_FULL` in the order of `SOLVERS_FULL`
  (`benchmark/shallownet_benchmark_common.jl`), whose second entry is
  `("Newton", "Backtracking")` and whose fourth is `("DogLeg", "-")`, so `SOLVERS_QUICK[1]` is
  `Newton/Backtracking`. The CSV rows of the script carry `STRAT.solver` and `STRAT.linesearch`
  (`:107`), so they record `Newton,Backtracking`; only the comment, the header and the report text
  are wrong.
- kind: docs
- found: 2026-12-05, the benchmark's move to GeometricSolvers; the part's spec records the label
  and leaves its fix out

### K56 · The docs say that `SharedMirrorPairs` makes the mirrored pair share one output weight in the integrator, but the output weights of `ShallowNetAutodiffReversible` are independent.

- location: `docs/src/oga/algorithms.md` `that sharing is what`
- evidence: the table row of `SharedMirrorPairs` in `docs/src/oga/algorithms.md` gives its output
  weights as "shared", and the paragraph below it says that both members carry the same output
  weight and that this sharing enforces the time-reversal symmetry of the ansatz. The docstring of
  `SharedMirrorPairs` (`src/oga/greedy.jl` `struct SharedMirrorPairs`) says the same. In the
  integrator, `components!` (`src/nvi/shallownet_autodiff_reversible.jl`) sets
  `ps[k][2].W[i] = x[D * (i - 1) + k]` for each `i in 1:S`, so each of the `S` neurons has its
  own output weight as an unknown of the step solve, and only the hidden weights and biases are
  mirrored. Only the OGA seed gives the two members of a pair one weight, through the one design
  column of the pair.
- kind: docs
- found: #159, review

### K57 · The `VISE` and `VISEpert` families of `scripts/default_tolerance_floor.jl` cannot run.

- location: `scripts/default_tolerance_floor.jl` `function vise_basis(`
- evidence: `vise_basis` builds a `VISEBasis`, a name that the package does not define (the type
  is `NestedSymbolicBasis`, see the first entry of `[Unreleased]` in `CHANGELOG.md`), and
  `make` passes `VISE` the initial weights as `[T[...]]`, a `Vector{Vector{T}}`, where the
  constructor takes the flat `init_w::AbstractVector{T}`. Each case of the two families
  therefore prints `ERROR` in the script's `try`. The other families of the script are not
  affected.
- kind: defect
- found: #159, review (the same call in `test/nvi/network_integrators_unit.jl`, fixed in the pull
  request that adds this entry)

## Symbolic derivatives

Surfaced while updating to `SymbolicNeuralNetworks` 0.5.

### K23 · The first basis construction in a process costs about 9.3 s

- location: —
- evidence: , with `cse`/`inplace` on or
  off (9.31 s against 9.63 s for `DenseNetBasis{Float64}(tanh, 3, 3)`). Practically all of it
  is compiling the code-generation machinery rather than generating code: the same build warm
  is 27 ms with the defaults and 110 ms without them. That latency is upstream and not
  something this package can fix, but it dominates what a user actually pays for the first
  basis, and it is two orders of magnitude above the warm figures the docstrings quote. The
  docstrings now say they are warm measurements; a note in the user-facing documentation
  would be more use than a note here.
- kind: upstream
- found: 2026-08-15

### K24 · The 0.5 kernel numbers were measured in `quick` mode only.

- location: `test/integration/`
- evidence: That tier sweeps Float64 and
  Float32 over two problems, so 0.5's effect at Float16 and on the double pendulum is
  unmeasured. Float16 is the tier where this package has been bitten before — it has its own
  regression test in `test/integration/` precisely because the OGA/Newton path is
  ill-conditioned there — and 0.5 changed both the emitted code and the allocation of the
  in-place result, whose element type comes from the *inputs*. A `full` run would settle it.
- kind: missing test
- found: 2026-08-15

### K25 · The build figures in the *`SymbolicNeuralNetworks` 0.3 → 0.4* entry above (3.22 s → 0.79 s) are not comparable to the warm figures now quoted in the docstrings

- location: —
- evidence: (110 ms → 27 ms for the
  same basis). The ratio is the same ~4× and that is the claim both make, but the absolute
  numbers differ by a factor of thirty and nothing records how the older pair was measured —
  most likely a first build in a fresh process, i.e. mostly the compile latency of the entry
  above. Left as written, since it is the record of what was measured then; re-stating it would
  be inventing a measurement that was never taken.
- kind: docs
- found: 2026-08-15

### K26 · `V_func` returns a 1×1 matrix that both of its call sites immediately unwrap.

- location: `src/nvi/densenet.jl:520`
- evidence: The shape
  is an honest consequence of the Jacobian of a scalar-in/scalar-out network being 1×1, but it
  carries no information: the one integrator that consumes it (`src/nvi/densenet.jl:520`)
  strips it with `[1]`, and so do both kernel testsets in
  `test/nvi/dispatch_variants_unit.jl`, one with `vec` and one with `[1]`.
  `ShallowNetBasis` builds the slot as well, and no integrator reads that one at all. Either
  build it from `VNN[1,1]` like the two gradients now are, which would make it return a scalar
  — `build_nn_function` does accept a scalar expression — or leave it and note why; but the
  three derivative slots should not disagree about whether they are scalars.
- kind: defect
- found: 2026-08-15

### K58 · The in-place evaluation of the compiled derivative kernels depends on internals of `SymbolicNeuralNetworks` that it does not declare public.

- location: `src/nvi/network_integrator_core.jl` `fn.f.kernel!(out, tmat, psd, 1)`
- evidence: `_eval_eqset!` dispatches on the type names `SymbolicNeuralNetworks.EquationSetFunction`
  and `SymbolicNeuralNetworks.InPlaceBatchedFunction`, reads the field `fn.f.kernel!`, and calls
  the kernel with the argument convention `(out, x, ps, k)`. SymbolicNeuralNetworks 0.11.0
  exports neither type (`src/SymbolicNeuralNetworks.jl:39-47` of that release), and `[compat]`
  admits every 0.11.x. A patch release that renames the field or changes the convention breaks
  the method, or sends the call to the allocating fallback `_eval_eqset!` method. The
  `residual!` allocation budget of `test/quality/inference_and_allocations.jl` catches the
  fallback. A public in-place entry point in SymbolicNeuralNetworks removes the dependency.
- kind: upstream
- found: #160

## Reviewing the 0.5 update

Surfaced while reviewing the `SymbolicNeuralNetworks` 0.5 update, after the fixes that review
did make. None of these is a defect in the update: the compiled kernels were checked against
`ForwardDiff` off the integrator and agree to round-off at both bases, both codegen settings
and both precisions (≤ 7.2e-16 at Float64, ≤ 9.4e-8 at Float32, with `dvdθ` flattening to
exactly `NP`), which is the check now in `test/nvi/dispatch_variants_unit.jl`.

### K27 · The `29 ns` that the `symbolic = false` build is measured at is a measurement of nothing.

- location: `src/nvi/shallownet_basis.jl`
- evidence: `ShallowNetBasis{Float64}(tanh, 8; symbolic = false)` allocates 0 bytes, and a million
  constructions in a loop take 2.9 µs in total — the compiler elides them. `Dense` carries its
  dimensions in type parameters and stores only the activation, so a derivative-free basis puts
  nothing on the heap; the parameters do not exist until `NeuralNetwork(NN, T)` is called. The
  figure is therefore harness overhead, and it sits an order of magnitude below the ~0.042 µs
  timer resolution the kernel table already flags. What the docstring
  (`src/nvi/shallownet_basis.jl`) and the *Added* entry above should say is that the build costs
  15 ms and the opt-out costs nothing at all — the "pure overhead" claim they make is right, it
  is only the second number that pretends to be a cost. Left as measured rather than silently
  restated.
- kind: docs
- found: 2026-08-15

### K28 · The *0.3 → 0.4* comparability note above names only the `DenseNetBasis` pair.

- location: —
- evidence: The same
  applies to the other figures in that entry — `ShallowNetBasis` construction "1.6–2.0× faster",
  and 0.24 s against 0.017 s for generating the in-place kernel at `S = 8` — which are quoted
  with no record of how they were taken either, and which the warm re-measurement puts three
  orders of magnitude away. The entry should either scope its caveat to the whole 0.3 → 0.4
  entry or the figures should be re-taken as a set.
- kind: docs
- found: 2026-08-15

### K29 · `benchmark/results/` is gitignored, so the CSV the *Nonlinear solve conditioning* entry cites is not in the repository.

- location: `benchmark/results/`
- evidence: `benchmark/results/.gitignore` is `*` plus `!.gitignore`,
  which is right — those files are generated — but it makes
  `benchmark/results/derivative_backends_codegen_agreement.csv` a citation only the person who
  last ran the benchmark can follow. Either name the run that produces it or quote the number
  and drop the path.
- kind: docs
- found: 2026-08-15

### K30 · The new `ForwardDiff` cross-check is a point check, not a sweep.

- location: —
- evidence: One time input
  (`t = 0.37`), one random parameter draw per basis, the default code generation only, and
  `TEST_TYPES`, so no Float16. That is enough for what it was added for — a wrong shape or a
  wrong expression shows up immediately, which is the failure mode the 0.5 rename could have
  produced — but an expression that happens to agree at that one point would pass. Sweeping a
  few nodes, or reusing the quadrature nodes the integrators actually evaluate at, would cost
  almost nothing.
- kind: missing test
- found: 2026-08-15

## Seeds, solver outcomes and benchmark scripts

Unless an entry says otherwise, its numbers are one step of the pendulum `L = v²/2 + 0.5 cos q` with
`q₀ = 0.5`, `p₀ = 0.3`, `h = 0.5`, on Gauss–Legendre nodes, against RK4 with 4000 sub-steps, at `bf7c71d`
with Julia 1.13.5. `S` is the width of the network, `R` the number of nodes and `μ` the
`regularization_factor`.

### K73 · With `μ = 0`, the default seed of `ShallowNetAutodiff`, `OGA1dNormalized`, starts the step solve where it stalls; `OGA1d` does not.

- location: `src/nvi/shallownet_autodiff.jl` `initial_guess_method::IPMT = OGA1dNormalized(),`
- evidence: ReLU³, `S = 4`, `μ = 0`. With `R = 8` the default ends `STALLED` at a residual of 1.1e-10
  and an error of `q` of 1.7e-6; `OGA1d()` ends `SUCCESS` in 3 iterations at 1.3e-15 with no error
  in `q`. With `R = 4` the default ends `LINESEARCH_FAILED` at 1.2e-9, and `OGA1d()` `SUCCESS` at
  4.0e-16. With `R = 4` and `μ = 1e-5`, as in the benchmark, `OGA1d()` fails too, at 4.4e-9. The
  three sibling methods default to `OGA1d()`. The comment at the default calls the choice a tuned
  baseline.
- kind: defect
- found: 2026-12-21, audit

### K74 · A step of `ShallowNetAutodiffReversible` that ends `Success` is not unique, and the shift `μ` selects the root.

- location: `src/nvi/shallownet_autodiff_reversible.jl`
  `default_f_abstol(::ShallowNetAutodiffReversible, ::Type{Float64}) = 1.2e-14`
- evidence: ReLU³, `S = 4`, `R = 8`: `μ = 0` and `μ = 1e-5` both end `SUCCESS` at a residual of at
  most 9e-15. Their `q` differs by 2e-6 for `h = 0.5` and by 4e-5 for `h = 1`, where the root of
  `μ = 1e-5` has an error of 7e-13. SiLU, `S = 6`, `R = 6`, `μ = 0`: the residual is 4e-16 and the
  error of `q` 1.9e-6. A shift of the Newton matrix keeps the equations, so both are roots of one
  residual. `Success` states a small residual and not the accuracy of the step. Why the second root
  exists is not determined.
- kind: defect
- found: 2026-12-21, audit

### K75 · `initial_trajectory_method = HermiteExtrapolation()` without `initialguess = HermiteExtrapolation()` seeds a `ShallowNetMethod` integrator with zeros.

- location: `src/nvi/network_integrator_core.jl`
  `default_iguess(::NetworkIntegratorMethod) = GeometricIntegratorsBase.NoInitialGuess()`
- evidence: with this option alone, `ShallowNetMethod` integrators inherit `NoInitialGuess`, whereas
  `DenseNet` overrides `default_iguess` (`src/nvi/densenet.jl`
  `default_iguess(::DenseNet) = MidpointExtrapolation()`) and ends `Unstable` (`maxfnorm = NaN`,
  0 iterations). For ReLU³ `ShallowNet` (`S = 4`, `R = 4` and `R = 8`), the step ends `Stalled` at
  `maxfnorm = 0.404`, with `q = 0` and `|p| < 3e-12` where the solution is 0.6176 and 0.1664, and
  the run goes on with a warning. The comment above the default states that the option extrapolates
  nothing by itself; the docstring of `ShallowNet` and `docs/src/index.md` list it with no
  condition. An `ArgumentError` for the combination closes it.
- kind: defect
- found: 2026-12-21, audit

### K76 · The convergence figures and their archive hold no solver outcome.

- location: `scripts/run_convergence.jl` `result = Logging.with_logger(Logging.NullLogger()) do`
- evidence: `max_hamiltonian_error` drops the warnings and returns the largest energy error alone, so
  an unconverged point looks like a converged one. In the audit, steps of `tanh` networks with
  `S = 6` end `MAXITERS` for `R = 6`, 8 and 12. `sol.retcode` and `sol.stats` in each record, and a
  mark in the figure, close it. The script is read, not run.
- kind: defect
- found: 2026-12-21, audit

### K77 · The tables of `scripts/ode_benchmark.jl` do not show how many steps failed or by how much.

- location: `scripts/ode_benchmark.jl` `st_s = r.status == r.expected_status ? string(r.status) :`
- evidence: a row holds the status, and the expected status when they differ. It has no number of
  failed steps, no residual and no `expected_reason`, so a run with one failed step and a run with
  only failed steps look the same. `sol.stats` holds both numbers. Two columns close it.
- kind: defect
- found: 2026-12-21, audit

### K78 · The structure table of `scripts/ode_benchmark.jl` prints `ok` for a row whose step solves did not converge.

- location: `scripts/ode_benchmark.jl` `status = isempty(errs) ? :ok : :failed, expected_status = :ok,`
- evidence: `:ok` means that nothing threw. The number of unconverged solves is in the column
  `Unconv.` of the same row. The status `:unconverged` for a nonzero count closes it.
- kind: defect
- found: 2026-12-21, audit

### K79 · A run of `FreeKnotSpline` that completes reports `Success`, also where an inner solve ends with another return code.

- location: `src/free_knot/free_knot_spline.jl` `# no solver, so no status: GeometricIntegratorsBase reads`
- evidence: `integrate_step!` returns `nothing`, so `sol.stats` holds 0 iterations and no failure.
  `dense_newton` accepts a residual up to 10 000 times its tolerance after a return code other than
  `SUCCESS` and returns `nothing` above that level. In `descend_knots`, a trial solve returning
  `nothing` halves the step `s` and can retain the previous accepted state, whereas a `nothing`
  from the cubic, initial reduced-action, or final full-system solve makes the caller throw. The
  worst status of the inner solves as return value closes it.
- kind: defect
- found: 2026-12-21, audit

### K80 · The example under "Getting started" in the documentation does not converge.

- location: `docs/src/index.md` `basis  = ShallowNetBasis{Float64}(tanh, 8)`
- evidence: with its options, but 1000 iterations in place of 10 000, each of the first 3 steps fails
  at a residual of up to 4.3e-10, and the run ends `InternalLineSearchFailed`. ReLU³ with `S = 4` and
  8 nodes converges on the pendulum in 3 iterations.
- kind: docs
- found: 2026-12-21, audit

### K81 · No constructor of a network integrator compares the number of ansatz parameters with the number of conditions that the quadrature gives.

- location: `src/nvi/shallownet.jl` `struct ShallowNet{`
- evidence: a rule of `R` nodes sees a trajectory in one degree of freedom through `R` values and `R`
  slopes, so at most `2R + 2` directions with both end points, or `2R + 1` with one fixed end. The
  benchmark has `S = 6`, `R = 6` with 18 parameters against 14, and the documentation 24 against 18.
  The count is not the only cause of a stall: `tanh` with `S = 6` and `R = 12` satisfies the bound and
  ends at 3.6e-8 after 1000 iterations, and ReLU³ at `S = 4` with all kinks outside `[0, 1]` (K35)
  converges beyond the bound, because its tangent space has dimension 4 (at `S = 6`, `R = 6`,
  interior kinks appear and 21 of 28 benchmark rows end unconverged; K65). A warning and a sentence
  in the docstrings close it.
- kind: defect
- found: 2026-12-21, audit

### K82 · The documentation does not say that `TemporalELM` with `:chebykan` is a polynomial method.

- location: `src/elm/temporal_elm_basis.jl` `Orthonormalised bubble feature basis on normalised slab time`
- evidence: the span with `r` features equals the polynomials of degree `r + 1` to 7e-14 for `r = 3`
  and 6e-12 for `r = 6`. One step with `r = 6` on 8 nodes agrees with the continuous Galerkin
  integrator of degree 7 on 8 nodes to 7e-16 for `h` from 0.5 to 4. `docs/src/` does not name
  `TemporalELM`. A sentence in the docstring closes it.
- kind: docs
- found: 2026-12-21, audit

### K83 · The accuracy studies of the benchmark set `TemporalELM` with `:chebykan`, of polynomial degree 7, beside Gauss methods with 2 to 4 stages only.

- location: `scripts/ode_benchmark.jl` `# TemporalELM (ChebyKAN r=6, SiLU r=6 on Gauss-8)`
- evidence: at `h = 1` the error of one step is 2.4e-15 for `TemporalELM`, 5.2e-9 for
  `VPRKGauss(4)` and 1.8e-15 for `VPRKGauss(7)`. Rows of `VPRKGauss(7)` or of the Galerkin integrator
  of degree 7 close it.
- kind: defect
- found: 2026-12-21, audit

### K84 · The rows of `VISE` on the harmonic oscillator start the step solve near the parameters of the exact solution, and no label says so.

- location: `scripts/ode_benchmark.jl` `[-0.5000433, 0.70535007, -1.567814033]`
- evidence: the exact parameters are the amplitude 0.5, the frequency 0.70711 and the phase −π/2, up
  to the sign. The hybrid variant starts at `[0.5, sqrt(0.5), 0.0, …]`. A label, or a second row from
  perturbed parameters, closes it.
- kind: docs
- found: 2026-12-21, audit

### K85 · The benchmark never records the accuracy of its reference solutions.

- location: `scripts/ode_benchmark_problems.jl` `ref_diff = NaN`
- evidence: both callers in `scripts/ode_benchmark.jl` pass `check_refinement = false`, and no record
  holds the field `refinement_diff`. With the check on, the largest difference over the times of the
  core study is 5.8e-13, on the Morse oscillator, so no result changes. The runs to `T = 150` and
  250 are not checked.
- kind: missing test
- found: 2026-12-21, audit

### K86 · The symplecticity test of `ShallowNetAutodiffReversible` has no control that fails, and `ShallowNet` and `ShallowNetReversible` have no such test.

- location: `test/nvi/reversible_variational_gradient.jl`
  `@testset "ShallowNetAutodiffReversible symplecticity" begin`
- evidence: a factor 0.999 on `p` gives `|det J − 1| = 1.0e-3`, against 7e-11 to 3e-10 for converged
  ReLU³ steps of the three methods. Unconverged steps of `ShallowNetReversible` with `tanh` give up to
  7.7e-4. The factor as a control, and ReLU³ fixtures for the two other methods, close it.
- kind: missing test
- found: 2026-12-21, audit

### K87 · The docstring of `ShallowNetAutodiff` contradicts its ansatz and default seed.

- location: `src/nvi/shallownet_autodiff.jl` `The ansatz and optimisation are otherwise identical to`
- evidence: the docstring states that the ansatz and optimisation are identical to `ShallowNet`,
  whereas the ansatz of `ShallowNetAutodiff` is `(1 − t) q̄ + t q + t (1 − t) N(t)` rather than
  `N(t)`, and its default `initial_guess_method` is `OGA1dNormalized()` rather than `OGA1d()`.
- kind: docs
- found: 2026-12-21, audit

### K88 · `box_init_plain` draws typed random numbers, so a `Float32` and a `Float64` `DenseNet` start from different streams.

- location: `src/nvi/utilities.jl` `p = rand(rng, T, input_dim)`
- evidence: `rand(rng, T, …)` and `randn(rng, T, …)` take another stream for each `T`.
  `box_init_plain(1, 3, T; rng = Random.Xoshiro(1))` gives the weights 1.079, 3.320 and 11.755 in
  `Float64` and 1.078, 1.028 and 9.410 in `Float32`. An untyped draw that is converted to `T` closes it.
- kind: defect
- found: 2026-12-21, audit

### K89 · `components!` of `DenseNet` fills `C.X`, which nothing reads, in an order other than that of the unknowns.

- location: `src/nvi/densenet.jl` `C.X[i][d] = x[D * (i - 1) + d]`
- evidence: the unknowns are packed per degree of freedom (`src/nvi/densenet.jl`
  `function densenet_unpack!(`), and the line reads them as interleaved. No line reads the array. The
  removal of the loop and of the field closes it.
- kind: dead code
- found: 2026-12-21, audit

### K90 · The docstring of `reference_solution` states order 8 for `Gauss(8)`, which has order 16.

- location: `scripts/experiments.jl` `panel is measured against. Eighth order at`
- evidence: `reference_solution` integrates with `Gauss(8)`, an 8-stage Gauss–Legendre Runge–Kutta
  method of order 16, whereas its docstring calls it eighth order.
- kind: docs
- found: 2026-12-21, audit

### K91 · The benchmark description of `PerturbedPendulum` names only the `q q̇` coupling, which drops out of the Euler–Lagrange equation.

- location: `scripts/ode_benchmark_problems.jl` `"VISE benchmark; non-separable`
- evidence: the description names only the non-separable `q*q̇` coupling; with constant `φ`, the
  Lagrangian `v²/2 + ω² cos q + A q v + A² q²/2` (`GeometricProblems` 0.10.4
  `src/perturbed_pendulum.jl:68`) has `A q q̇ = d/dt(A q²/2)`, which drops out of the
  Euler–Lagrange equation. Only `A² q²/2` alters the Euler–Lagrange equation, while `A q q̇` shifts
  the canonical momentum `p = q̇ + A q` and thus `q̇₀ = p₀ − A q₀` for fixed `(q₀, p₀)`.
- kind: docs
- found: 2026-12-21, audit

## Entries about the form of this file

### K31 · Several moved entries refer to text that is not in this file.

- location: `KNOWN_ISSUES.md`
- evidence: K1 says "Unlike the two above … that trio", but the two entries it means are closed and
  are not in this file. K25 cites "the *`SymbolicNeuralNetworks` 0.3 → 0.4*
  entry above", K28 cites "the whole 0.3 → 0.4 entry", K27 cites "the *Added* entry above", and
  K27 also cites "the kernel table". These are in `CHANGELOG.md`, and `[0.2.0]` has
  no link definition in this file. The text is word for word, so it stays as written.
- kind: docs
- found: 2026-09-26

