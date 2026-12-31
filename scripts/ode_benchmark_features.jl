# The comparison of moving features with a polynomial and with frozen features at the same number of
# unknowns, on five problems, with rows of package methods beside it.
#
#   julia --project=scripts scripts/ode_benchmark_features.jl run <directory> [<problem>-<state> …]
#   julia --project=scripts scripts/ode_benchmark_features.jl report <directory> [<docs/src>]
#   julia --project=scripts scripts/ode_benchmark_features.jl figures <records.tsv> <directory>
#
# `run` writes one file of records, `<problem>-<state>.tsv`, for each named part, and for all ten
# without a name. The parts are independent, so each can have a process of its own. `report` joins
# the ten files into `assets/ode_features.tsv` and writes the pages `benchmarks/ode_features.md`,
# with the rule, and `benchmarks/ode_features_rows.md`, all below `docs/src`. It refuses parts that
# are incomplete or differ in a condition other than the load: the commit, a version, the processor
# type or the number of BLAS threads. `run` and `report` refuse code without a commit and code with
# changes after it. `figures` draws the errors against the work. All settings are the constants and
# the rows of section 1.
#
# **The rule.** One case is a problem, an activation σ and a number S of moving features. At one
# step size, let e be the largest error of the two moving rows (two seeds), r the smallest error of
# the rivals with the same number N = 3 + 3S of unknowns, and δ the error of the reference in the
# same measure. The rivals are the polynomial of degree N, the 3S frozen features of both
# activations and both seeds, and on the spring pendulum the sines and cosines at √K. The case holds
# at this step size when 3(e + δ) ≤ r - δ and r > δ. The errors are those of the runs where every
# step of both moving rows converged; elsewhere they are those of the best approximation of the
# exact curve. A rival with a step that did not converge keeps the error of its run, and one whose
# run ended early has the error Inf. Where all rivals have it, the best approximation decides. A
# case holds when it does so at two neighbouring step sizes, and a problem when one of its cases
# does. The rule reads the initial state of the catalogue. The held-out state is reported beside it
# and decides nothing. Cost does not enter.

using GeometricIntegrators
using GeometricIntegratorsBase
using LinearAlgebra
using Logging
using NonlinearIntegrators
using Printf
using QuadratureRules

for file in ("solver_outcome.jl", "ode_benchmark_problems.jl", "ode_benchmark_diagnostics.jl",
    "ode_features.jl")
    include(joinpath(@__DIR__, file))
end

# ---- 1. The settings ------------------------------------------------------------

# The final time, three neighbouring step sizes of the ladder of the catalogue, each a divisor of
# the final time, and the held-out initial state (q, p).
const FEATURE_STUDY = (
    pendulum = (T = 24.0, hs = (0.5, 1.0, 2.0), held_out = ([2.0], [0.5])),
    henon_heiles_qp = (
        T = 20.0, hs = (0.5, 1.0, 2.0), held_out = ([0.1, -0.2], [0.0, 0.3])),
    kepler_e09 = (T = 6.0, hs = (0.025, 0.05, 0.1),
        held_out = ([-1.9, 0.0], [0.0, -sqrt(0.19) / 1.9])),       # the aphelion
    spring_pendulum = (T = 6.0, hs = (0.15, 0.3, 0.6),
        held_out = ([0.97 * cos(0.6), -0.97 * sin(0.6)], [0.0, 0.0])),
    perturbed_pendulum_phase = (
        T = 100.0, hs = (0.5, 1.0, 2.0), held_out = ([-0.3], [0.4]))
)
const STATES = (:catalogue, :held_out)
const NEURONS = (1, 2, 3)                   # S; the comparison is at N = 3 + 3S
const SEEDS = (1, 2)
const SIGMAS = (:tanh, :sin)
const APPROXIMATION_STARTS = 16             # fits of each best approximation
const TIMED_STEPS = 10
const RIVALS = (:polynomial, :frozen, :root_k)
const SMALLEST_RATIO = 3                    # the rivals' error over that of the moving rows

part_name(id, state) = "$id-$state"
const PARTS = [(id, state) for id in keys(FEATURE_STUDY) for state in STATES]

# Sine and cosine at the frequency √K in time, as features of the local variable z of the step.
function root_k_galerkin(N, h, D)
    w = sqrt(GeometricProblems.SpringPendulum.default_parameters().K) * h / 2
    return frozen_galerkin(:sin, fill(w, 2, D), repeat([0.0, π / 2], 1, D); degree = N - 2)
end

# `M` ReLU³ features with the kinks i/(M + 1) in one dimension.
function uniform_galerkin(M)
    frozen_galerkin(:relu3, ones(M, 1), reshape([1 - 2i / (M + 1) for i in 1:M], M, 1))
end

network_relu3(x) = max(zero(x), x)^3
function reversible_network(activation)
    basis = ShallowNetBasis{Float64}(activation, 4; symbolic = false)
    return ShallowNetAutodiffReversible(basis, GaussLegendreQuadrature(8); dict_amount = 400)
end

# The options of the solver of a package method. Those of the network are the ones of the core study
# in `ode_benchmark.jl` for up to three degrees of freedom.
solver_options(::Any) = (;)
function solver_options(::ShallowNetAutodiffReversible)
    (regularization_factor = 1e-5, max_iterations = 120)
end

"""
    study_rows(spec, state, h) -> rows

The rows of one problem, state and step size. A row holds its key (`kind`, `σ`, `features`, `seed`),
its unknowns `N` per degree of freedom, and its `method`. The held-out state has the rows of the
rule alone.
"""
function study_rows(spec, state, h)
    D = spec.D
    rows = NamedTuple[]
    add(kind, σ, features, seed, N, method) = push!(
        rows, (; kind, σ, features, seed, N, method))
    equal = [3 + 3S for S in NEURONS]
    for N in equal
        add(:polynomial, :none, 0, 0, N, polynomial_galerkin(N))
        spec.id === :spring_pendulum &&
            add(:root_k, :sin, 2, 0, N, root_k_galerkin(N, h, D))
    end
    for σ in SIGMAS, seed in SEEDS, S in NEURONS
        add(:frozen, σ, 3S, seed, 3 + 3S, frozen_galerkin(σ, 3S; seed))
        add(:moving, σ, S, seed, 3 + 3S, moving_galerkin(σ, S; seed))
    end
    state === :held_out && return rows
    add(:polynomial, :none, 0, 0, 3, polynomial_galerkin(3))
    for σ in SIGMAS, seed in SEEDS, S in NEURONS
        # 3 frozen features are both S = 3 and 3S for S = 1
        3 + S in equal || add(:frozen, σ, S, seed, 3 + S, frozen_galerkin(σ, S; seed))
        add(:fitted, σ, S, seed, 3 + S, fitted_galerkin(σ, S; seed))
    end
    for s in (4, 7)
        add(:gauss, :none, 0, 0, s, VPRKGauss(s))
    end
    add(:reversible, :relu3, 4, 0, 9, reversible_network(network_relu3))
    add(:reversible, :tanh, 4, 0, 9, reversible_network(tanh))
    if D == 1
        for S in NEURONS
            add(:uniform, :relu3, 2S, 0, 3 + 2S, uniform_galerkin(2S))
            # on each of the S + 1 pieces, with the formula of the step with the uniform knots
            rule = GaussLegendreQuadrature(max(8, cld(32, S + 1)))
            add(:freeknot, :relu3, S, 0, 3 + 2S, FreeKnotSpline(S; quadrature = rule))
        end
    end
    return rows
end

# The problem with the initial data of `state`.
function study_problem(id, state)
    spec = build_ode_problem_catalog()[1][id]
    return state === :catalogue ? spec :
           with_initial_state(spec, FEATURE_STUDY[id].held_out...)
end

# ---- 2. The reference ------------------------------------------------------------

# The problem `spec` with another reference step and no exact solution.
function with_reference_step(spec::ODEProblemSpec, h_ref)
    ODEProblemSpec((f === :h_ref ? h_ref :
                    f === :exact_solution ? nothing : getfield(spec, f)
    for f in fieldnames(ODEProblemSpec))...)
end

"""
    interpolate_grid(values, x)

The polynomial of degree 9 through the ten columns of `values` next to `x`, where the column i is
the value at the integer i.
"""
function interpolate_grid(values::AbstractMatrix, x::Real)
    M = size(values, 2)
    M >= 10 || throw(ArgumentError("the interpolation needs 10 points, got $M"))
    first_point = clamp(floor(Int, x) - 4, 1, M - 9)
    y = zeros(size(values, 1))
    for i in 0:9
        l = prod((x - first_point - j) / (i - j) for j in 0:9 if j != i)
        y .+= l .* view(values, :, first_point + i)
    end
    return y
end

# One solution of the problem on the grid of the steps, its states `qs_fine` after each of its own
# steps, and its velocities dq/dτ at the nodes of `fine_rule(Float64)` in each step, D × 64.
function reference_solution(spec, h, n)
    substeps = ceil(Int, h / spec.h_ref)
    r = compute_reference(spec, [k * h for k in 0:n]; nplot = substeps + 1)
    problem = spec.build_lode(spec.q0, spec.p0; timespan = (0.0, n * h), timestep = h)
    v̄, params = initialguess(problem).v, GeometricIntegratorsBase.parameters(problem)
    V = zeros(spec.D, length(r.ts_fine))
    for i in eachindex(r.ts_fine)
        v̄(view(V, :, i), r.ts_fine[i], r.qs_fine[i], r.ps_fine[i], params)
    end
    τ = fine_rule(Float64).τ
    velocities = [reduce(hcat,
                      [h .* interpolate_grid(V, 1 + (k - 1 + t) * substeps) for t in τ])
                  for k in 1:n]
    return (; r.qs, r.ps, r.qs_fine, velocities)
end

"""
    study_reference(spec, h, n)

The reference of `n` steps: the states `qs` and `ps`, the `amplitude` of each coordinate, which is
half its range on the grid of the reference with all its steps, the `velocities` of each step, and
the difference from a second reference, `VPRKGauss(8)` with half the reference step, in the measure
of the runs (`error`) and in that of the best approximation (`velocity_error`).
"""
function study_reference(spec, h, n)
    a = reference_solution(spec, h, n)
    b = reference_solution(with_reference_step(spec, spec.h_ref / 2), h, n)
    amplitude = coordinate_amplitudes(a.qs_fine)
    w = fine_rule(Float64).w
    velocity_error = maximum(norm((v .- u) .* sqrt.(w'))
    for (v, u) in zip(a.velocities, b.velocities))
    return (; a.qs, a.ps, a.velocities, amplitude,
        error = maximum(coordinate_errors(b.qs, a.qs, amplitude)),
        velocity_error = velocity_error / maximum(amplitude))
end

# The L² error of dq/dτ of the best trial curve, the largest over the steps, over the largest
# amplitude. `best_approximation` gives it relative to the velocity minus its mean.
function approximation_error(method, reference)
    w = fine_rule(Float64).w
    return maximum(reference.velocities) do v
        best_approximation(method, v).error * norm((v .- v * w) .* sqrt.(w'))
    end / maximum(reference.amplitude)
end

# The end of `substeps` steps of a package method from (q, p) at the time t to t + h. A run that ends
# early leaves zeros in the solution, so it gives `NaN`. A run with a solve that did not converge
# gives its last state, and `NaN` where `converged` is asked for.
function short_run(spec, t, q, p, h, substeps, method; converged = false)
    problem = spec.build_lode(q, p; timespan = (t, t + h), timestep = h / substeps)
    solution = integrate(problem, method)
    solution.stats.naccept == substeps || return fill(NaN, spec.D)
    converged && solution.stats.nnonlinconvfail > 0 && return fill(NaN, spec.D)
    return collect(Float64, solution.q[end])
end
function exact_step(spec, t, q, p, h)
    short_run(
        spec, t, q, p, h, ceil(Int, h / spec.h_ref), VPRKGauss(8); converged = true)
end

# ---- 3. One run ------------------------------------------------------------------

# `run_method(problem, method, spec, h)` runs a row. It returns the solution, the number of steps
# `taken` before the run ended and of those that `converged`, and, over the steps taken, the ends of
# the `starts` and the largest or summed diagnostics. The calls of the force are those of the run.

function run_method(problem, method::FeatureGalerkin, spec, h)
    solution, steps = integrate(problem, method)
    # a step that is not finite is the last one
    taken = filter(s -> s.status !== :nonfinite, steps)
    largest(f) = isempty(taken) ? NaN : maximum(s -> Float64(getfield(s, f)), taken)
    return (; solution, taken = length(taken), converged = count(s -> s.converged, taken),
        starts = [s.start_q for s in taken],
        start_failed = count(s -> !(s.start_status in (:converged, :chord)), taken),
        dual = largest(:dual_relative), refined = largest(:refined_residual),
        unresolved = count(s -> !s.resolved, taken),
        evaluations = sum(s -> s.evaluations, steps), partials = sum(s -> s.partials, steps))
end

# The stage velocities of a Gauss method or the unknowns of another package method after a step, from
# the integrator that the callback sees.
curve_data(::VPRKMethod, int) = [collect(v) for v in GeometricIntegratorsBase.cache(int).V]
curve_data(::Any, int) = collect(Float64, GeometricIntegratorsBase.nlsolution(int))

# `package_curve(method, data, q, h)` gives the curve of a step from the state q: a rule for it, and
# its values and velocities dq/dt at the nodes of the rule.

function package_curve(m::VPRKMethod, V, q, h)
    c = GeometricIntegratorsBase.tableau(m).q.c
    rule = fine_rule(Float64)
    basis(τ, j) = prod((τ - c[i]) / (c[j] - c[i]) for i in eachindex(c) if i != j; init = 1.0)
    # the type of the tableau does not infer
    dq = Float64[sum(basis(τ, j) * V[j][k] for j in eachindex(c))
                 for k in eachindex(q), τ in rule.τ]
    return rule, q .+ h .* dq * rule.primitive', dq
end

function package_curve(m::FreeKnotSpline, x, q, h)
    # one degree of freedom, whose last unknown is the momentum
    θ, S = x[1:(end - 1)], m.S
    rule = fine_rule(Float64; breaks = NonlinearIntegrators.spline_τ(θ, S, 1))
    Q = reduce(hcat, [NonlinearIntegrators.spline_q(θ, S, 1, τ) for τ in rule.τ])
    dQ = reduce(hcat, [NonlinearIntegrators.spline_dq(θ, S, 1, τ) for τ in rule.τ])
    return rule, Q, dQ ./ h
end

function package_curve(m::ShallowNetAutodiffReversible, x, q, h)
    D, S, σ = length(q), m.basis.S, m.basis.activation
    X = reshape(x, D, :)                    # columns: S output weights, q₁, S/2 slopes, S/2 biases
    networks = map(1:D) do k
        w, b = X[k, (S + 2):(S + 1 + S ÷ 2)], X[k, (S + 2 + S ÷ 2):end]
        # each feature and its mirror image under τ → 1 - τ
        vcat(X[k, 1:S], vec([w -w]'), vec([b w .+ b]'))
    end
    kinks = [-ps[2S + i] / ps[S + i] for ps in networks for i in 1:S]
    rule = fine_rule(Float64; breaks = σ === network_relu3 ? kinks : Float64[])
    at(f) = [f(networks[k], S, σ, τ, q[k], X[k, S + 1]) for k in 1:D, τ in rule.τ]
    return rule, at(NonlinearIntegrators.NN_ansatz),
    at(NonlinearIntegrators.VNN_ansatz) ./ h
end

# The start of a reversible network is ten steps of the implicit midpoint rule. The package gives
# no start of the other methods.
function package_start(::ShallowNetAutodiffReversible, spec, t, q, p, h)
    short_run(spec, t, q, p, h, 10, VPRKGauss(1))
end
package_start(::Any, spec, t, q, p, h) = fill(NaN, spec.D)

function run_method(problem, method, spec, h)
    counted, counter = counted_problem(problem)
    data, success = Any[], Bool[]
    result = integrate(counted, method; solver_options(method)...,
        callback = function (run, n, status)
            push!(data, curve_data(method, run.integrator))
            push!(success, status.code == GeometricSolvers.SUCCESS)
        end)
    solution = _unpack_sol(result)
    at(n) = collect(Float64, solution.q[n]), collect(Float64, solution.p[n])
    # the solution holds zeros after an early end, so the callbacks count the steps; the state of
    # the last one can be `NaN`
    taken = count(n -> all(x -> all(isfinite, x), at(n)), eachindex(data))
    duals, starts = Float64[], Vector{Float64}[]
    for n in 1:taken
        t, (q, p) = solution.t[n - 1], at(n - 1)
        rule, Q, V = package_curve(method, data[n], q, h)
        push!(duals, dual_residual(problem, t, h, Q, V; rule).relative)
        push!(starts, package_start(method, spec, t, q, p, h))
    end
    # a spline evaluates its action from the Lagrangian, whose calls the counter does not see
    unknown = method isa FreeKnotSpline
    return (;
        solution, taken, converged = count(success[1:taken]), starts, start_failed = -1,
        dual = isempty(duals) ? NaN : maximum(duals), refined = NaN, unresolved = -1,
        evaluations = unknown ? -1 : counter.values,
        partials = unknown ? -1 : counter.partials)
end

# The largest error of one step from the states of the run, over the amplitudes, for its end and for
# its start. `NaN` for no start, for no step, and where an exact step ends early or has a solve that
# did not converge.
function step_errors(spec, h, qs, ps, starts, amplitude)
    isempty(starts) && return (; ends = NaN, begins = NaN)
    ends, begins = 0.0, 0.0
    for n in eachindex(starts)
        exact = exact_step(spec, (n - 1) * h, qs[n], ps[n], h)
        distance(q) = maximum(abs.(q .- exact) ./ amplitude)
        ends, begins = max(ends, distance(qs[n + 1])), max(begins, distance(starts[n]))
    end
    return (; ends, begins)
end

# The time per step of a warm run of the first steps, with its setup and without the diagnostics.
# `build(k)` gives the problem of k steps, and `clock()` the time in nanoseconds.
function measure_seconds(build, method, taken; clock = time_ns)
    k = min(taken, TIMED_STEPS)
    k == 0 && return NaN
    options = method isa FeatureGalerkin ? (; diagnostics = false) : solver_options(method)
    integrate(build(k), method; options...)
    start = clock()
    integrate(build(k), method; options...)
    return (clock() - start) / 1e9 / k
end

"""
    study_record(spec, state, h, n, row, reference; first_run = nothing) -> (record, states)

Run one row for `n` steps and measure it. `first_run` holds the states of the run with the first
seed; the record gives the largest difference from them. A run that ends early gets the error
`Inf`, and its other numbers are those of the steps before the end. A run that throws gets the error
`Inf`, `converged = -1` and the name of the exception as its outcome. `states` is `nothing` for
both.
"""
function study_record(spec, state, h, n, row, reference; first_run = nothing)
    build(k) = spec.build_lode(spec.q0, spec.p0; timespan = (0.0, k * h), timestep = h)
    approximation = if row.kind === :moving
        approximation_error(
            moving_galerkin(row.σ, row.features; row.seed, starts = APPROXIMATION_STARTS),
            reference)
    elseif row.kind in RIVALS
        approximation_error(row.method, reference)
    else
        NaN
    end
    record = (;
        problem = spec.id, state, row.kind, row.σ, row.features, row.seed, row.N, h,
        steps = n, converged = -1, outcome = "", error = Inf, error_q1 = Inf,
        error_q2 = spec.D == 1 ? NaN : Inf, reference_error = reference.error, approximation,
        approximation_reference_error = reference.velocity_error, step_error = NaN,
        start_error = NaN, start_failed = -1, dual = NaN, refined = NaN, unresolved = -1,
        evaluations = -1, partials = -1, seconds_per_step = NaN, seed_difference = NaN)
    run = try
        run_method(build(n), row.method, spec, h)
    catch e
        e isa InterruptException && rethrow()
        return merge(record, (; outcome = string(nameof(typeof(e))))), nothing
    end
    _, qs, ps = _extract_qp(run.solution)
    local_errors = step_errors(spec, h, qs, ps, run.starts, reference.amplitude)
    record = merge(record,
        (; run.converged, outcome = solver_outcome(run.solution).retcode,
            step_error = local_errors.ends, start_error = local_errors.begins,
            run.start_failed, run.dual, run.refined, run.unresolved, run.evaluations,
            run.partials, seconds_per_step = measure_seconds(build, row.method, run.taken)))
    run.taken == n || return record, nothing
    errors = coordinate_errors(qs, reference.qs, reference.amplitude)
    seed_difference = isnothing(first_run) ? NaN :
                      maximum(coordinate_errors(qs, first_run, reference.amplitude))
    return merge(record,
        (; error = maximum(errors), error_q1 = errors[1],
            error_q2 = spec.D == 1 ? NaN : errors[2], seed_difference)),
    qs
end

# The records of one problem and state, for the final time `T` and the step sizes `hs`.
function run_part(spec, state::Symbol, (; T, hs))
    records = NamedTuple[]
    with_logger(ConsoleLogger(stderr, Logging.Error)) do
        for h in hs
            n = round(Int, T / h)
            reference = study_reference(spec, h, n)
            first_runs = Dict{Tuple{Symbol, Int}, Any}()
            for row in study_rows(spec, state, h)
                # both seeds of a moving row solve the same equations from other starts
                key = (row.σ, row.features)
                first_run = row.kind === :moving ? get(first_runs, key, nothing) : nothing
                record, states = study_record(spec, state, h, n, row, reference; first_run)
                row.kind === :moving && row.seed == SEEDS[1] && (first_runs[key] = states)
                push!(records, record)
            end
            println(stderr, spec.id, " ", state, " h = ", h, " done")
        end
    end
    return identity.(records)
end

# ---- 4. The files of records -------------------------------------------------------

const RECORD_TYPES = (;
    problem = Symbol, state = Symbol, kind = Symbol, σ = Symbol, features = Int, seed = Int,
    N = Int, h = Float64, steps = Int, converged = Int, outcome = String, error = Float64,
    error_q1 = Float64, error_q2 = Float64, reference_error = Float64, approximation = Float64,
    approximation_reference_error = Float64, step_error = Float64, start_error = Float64,
    start_failed = Int, dual = Float64, refined = Float64, unresolved = Int, evaluations = Int,
    partials = Int, seconds_per_step = Float64, seed_difference = Float64)

print_cell(x) = string(x)
parse_cell(::Type{Symbol}, s) = Symbol(s)
parse_cell(::Type{String}, s) = String(s)
parse_cell(::Type{T}, s) where {T} = parse(T, s)

# A file of records: lines `# name: value` with the conditions, the names of the columns, and one
# line per record.
function write_records(path, conditions, records)
    open(path, "w") do io
        foreach(((k, v),) -> println(io, "# ", k, ": ", v), pairs(conditions))
        println(io, join(keys(RECORD_TYPES), '\t'))
        for r in records
            println(io, join([print_cell(r[k]) for k in keys(RECORD_TYPES)], '\t'))
        end
    end
    return path
end

function read_records(path)
    lines = readlines(path)
    head = filter(startswith("# "), lines)
    conditions = (;
        (Symbol(k) => String(v)
    for (k, v) in (split(l[3:end], ": "; limit = 2) for l in head))...)
    body = lines[(length(head) + 1):end]
    # an empty file has no line of columns
    split(join(first(body, 1)), '\t') == collect(string.(keys(RECORD_TYPES))) ||
        throw(ArgumentError("$path has other columns than $(join(keys(RECORD_TYPES), ", "))"))
    records = map(body[2:end]) do line
        cells = split(line, '\t')
        length(cells) == length(RECORD_TYPES) ||
            throw(ArgumentError("$path has a line with $(length(cells)) cells"))
        NamedTuple{keys(RECORD_TYPES)}(map(parse_cell, values(RECORD_TYPES), Tuple(cells)))
    end
    return conditions, records
end

function study_conditions()
    # the hash alone, without the name of a tag
    git = ignorestatus(`git -C $(@__DIR__) describe --always --dirty --abbrev=12 --exclude='*'`)
    commit = readchomp(pipeline(git; stderr = devnull))
    return (; commit = isempty(commit) ? "none" : commit, julia = string(VERSION),
        geometric_integrators = string(pkgversion(GeometricIntegrators)),
        geometric_integrators_base = string(pkgversion(GeometricIntegratorsBase)),
        geometric_solvers = string(pkgversion(GeometricSolvers)),
        processor = Sys.CPU_NAME, architecture = string(Sys.ARCH),
        blas_threads = BLAS.get_num_threads(), load = round(Sys.loadavg()[1]; digits = 1))
end

# The records name the code that made them, so it needs a commit and no change after it.
function check_commit(commit)
    commit == "none" || endswith(commit, "-dirty") || return nothing
    throw(ArgumentError("the study needs the code of one clean commit, not of \"$commit\""))
end

row_key(r) = (r.problem, r.state, r.kind, r.σ, r.features, r.seed, r.N, r.h)

# The keys of every row that the settings ask for.
function planned_keys()
    [(id, state, r.kind, r.σ, r.features, r.seed, r.N, h)
     for (id, state) in PARTS for h in FEATURE_STUDY[id].hs
     for r in study_rows(study_problem(id, state), state, h)]
end

function check_complete(records)
    planned, present = planned_keys(), row_key.(records)
    allunique(present) || throw(ArgumentError("a row is in the records twice"))
    missing_rows, other = setdiff(planned, present), setdiff(present, planned)
    isempty(missing_rows) || throw(ArgumentError(
        "$(length(missing_rows)) rows are missing, the first is $(first(missing_rows))"))
    isempty(other) || throw(ArgumentError("$(first(other)) is no row of the settings"))
    return nothing
end

# ---- 5. The rule --------------------------------------------------------------------

all_converged(r) = r.converged == r.steps

"""
    step_verdict(records, σ, S) -> (; source, moving, rival, δ, rivals_converged, holds)

The rule of the head of this file at one step size, for the records of one problem, state and step
size. `source` is `:run` or `:approximation`. A row of the rule that is missing or there twice, a
number that is `NaN` where the rule reads it, and a rival whose run has the error `NaN` are errors.
"""
function step_verdict(records, σ::Symbol, S::Int)
    N = 3 + 3S
    moving = filter(r -> r.kind === :moving && r.σ === σ && r.features == S, records)
    rivals = filter(r -> r.kind in RIVALS && r.N == N, records)
    sort([r.seed for r in moving]) == collect(SEEDS) || throw(ArgumentError(
        "the moving rows with $σ and S = $S have the seeds $([r.seed for r in moving])"))
    found = sort([(r.kind, r.σ, r.seed) for r in rivals])
    wanted = [(:polynomial, :none, 0); [(:frozen, s, k) for s in SIGMAS for k in SEEDS]]
    first(records).problem === :spring_pendulum && push!(wanted, (:root_k, :sin, 0))
    found == sort(wanted) || throw(ArgumentError(
        "a rival with N = $N is missing or there twice: $found"))
    # before the choice of the source, which would pass over such an error
    any(r -> isnan(r.error), rivals) && throw(ArgumentError(
        "the run of a rival with N = $N has the error NaN"))
    by_run = all(all_converged, moving) && any(r -> isfinite(r.error), rivals)
    source = by_run ? :run : :approximation
    value(r) = by_run ? r.error : r.approximation
    δ = maximum(r -> by_run ? r.reference_error : r.approximation_reference_error,
        vcat(moving, rivals))
    e, r = maximum(value, moving), minimum(value, rivals)
    all(isfinite, (e, r, δ)) || throw(ArgumentError(
        "the $source errors of $σ, S = $S are not finite: $e, $r and $δ"))
    return (; source, moving = e, rival = r, δ,
        rivals_converged = "$(count(all_converged, rivals)) of $(length(rivals))",
        holds = r > δ && SMALLEST_RATIO * (e + δ) <= r - δ)
end

"""
    study_verdict(records) -> cases

One entry for each problem, state, σ and S, with the verdict at each step size, in the order of the
step sizes, and `holds` for two neighbours.
"""
function study_verdict(records)
    cases = NamedTuple[]
    for (id, state) in PARTS, σ in SIGMAS, S in NEURONS
        steps = map(collect(FEATURE_STUDY[id].hs)) do h
            at_h = filter(r -> r.problem === id && r.state === state && r.h == h, records)
            (; h, step_verdict(at_h, σ, S)...)
        end
        holds = any(i -> steps[i].holds && steps[i + 1].holds, 1:(length(steps) - 1))
        push!(cases, (; problem = id, state, σ, S, steps, holds))
    end
    return identity.(cases)
end

function problems_that_hold(cases, state)
    unique(c.problem for c in cases if c.state === state && c.holds)
end

# ---- 6. The pages --------------------------------------------------------------------

number(x) = isnan(x) ? "–" : isinf(x) ? "∞" : @sprintf("%.1e", x)
integer(x) = x < 0 ? "–" : string(x)
yes_no(x) = x ? "yes" : "no"
converged_steps(r) = r.converged < 0 ? "–" : "$(r.converged)/$(r.steps)"

function print_table(io, names, rows)
    println(io, "| ", join(names, " | "), " |")
    println(io, "|", repeat(":--|", length(names)))
    foreach(r -> println(io, "| ", join(r, " | "), " |"), rows)
    println(io)
end

const PAGE_HEAD = """
# Moving features at equal numbers of unknowns

This page, the [table of the rows](ode_features_rows.md) and the
[records](../assets/ode_features.tsv) are written by `scripts/ode_benchmark_features.jl`, which
holds all settings. The question is whether a step whose features move with the solution has a
smaller error than a polynomial or fixed features with the same number of unknowns.

**The rows.** `polynomial`, `frozen`, `root_k`, `fitted`, `moving` and `uniform` are one Galerkin
step (`scripts/ode_features.jl`) with one solver, one tolerance (a relative residual of 32 eps) and
at least 32 nodes; only the trial functions differ. `N` is the number of unknowns of the curve per
degree of freedom. A feature is `τ(1 - τ)σ(wz + b)` with the local time `τ` of the step and
`z = 2τ - 1`, so it vanishes at both ends. `polynomial` has the degree `N` and no feature. Beside
its features another row holds the polynomials up to the degree 3. Only `root_k` differs: one sine
and one cosine at the known frequency √K, with the same factor `τ(1 - τ)`, join the polynomials up
to the degree `N - 2`. `moving` with `S` features has `N = 3 + 3S`, `frozen` and `fitted` have three
plus the number of their features. The slopes and biases of `frozen` are drawn once from a seed,
those of `fitted` are fitted before each step and then held. `gauss`, `reversible` and `freeknot`
are methods of the packages with solvers and tolerances of their own, so a difference between them
and the other rows has more than one cause. For `gauss`, `N` is the number of stages. `reversible`
has 8 nodes, 4 mirrored neurons and a shift of 1e-5 of the Newton matrix.

**What was known before.** The factor three, the problems and the rule were fixed after measurements
of single steps and short runs on the pendulum, Hénon–Heiles, Kepler's problem and the spring
pendulum. There the best approximation of one step with moving `sin` features had less than a third
of the error of the frozen features and the polynomial on the spring pendulum with `h = 0.6` for
`N = 9` and `12`, and on Kepler's problem with `h = 0.1` for `N = 12`. It had more than a third on
Kepler's problem with `h = 0.1`, on Hénon–Heiles with `h = 2` and on the pendulum with `h = 2`, each
for `N = 9`. None of these comparisons of single steps had `root_k` among its rows. In runs of
Kepler's problem one case reached the factor three, with 22 to 24 of 63 steps that did not converge.
Two more kinds of runs were known: the spring pendulum with `h = 0.3` for `N = 6` and `9`, with a
row at √K, and methods of the packages on the pendulum with `h = 1` and `2`. Many moving steps were
known not to converge. The settings of this page were fixed before its first run. Of the held-out
initial states only the references and running times were known.

**What the comparison does not say.** The unknowns are equal and the cost is not. The order of a
polynomial grows with `N`, so equal unknowns are not equal order. Two seeds and two initial states
are no sample. A row with a step that did not converge goes on from the last iterate of that step.
A method that holds sin(√K t) itself is not among the rivals of the spring pendulum.
"""

const PAGE_RULE = """
## The rule

At one step size, `e` is the largest error of the two moving rows, `r` the smallest error of the
rivals with the same `N`, and `δ` the difference of two references. The rivals are the polynomial,
the frozen features of both activations and seeds, and `root_k`. The case holds at the step size
when `3(e + δ) ≤ r - δ` and `r > δ`. The source is `run` where every step of both moving rows
converged and the run of at least one rival reached the final time, and else `approximation`: the
best approximation of the exact curve, for moving features the best of $APPROXIMATION_STARTS fits in
each step. The error of a run is the largest one of `q` over the steps and coordinates, each over
its amplitude. The amplitude of a coordinate is half its range on the grid of the reference, with
all steps of the reference and not only those of size `h`. The error of an approximation is the
largest L² error of `dq/dτ` over the steps, over the largest amplitude. A rival keeps the error of
its run where some of its steps did not converge, and has the error ∞ where its run ended early;
`rivals converged` says for how many of them every step did. A case holds when it does so at two
neighbouring step sizes. The state `catalogue` decides; `held_out` is a second look.
"""

const PAGE_KNOTS = """
## Free and uniform knots in one dimension

Both rows have `N` unknowns: `S` free knots, or `2S` uniform ones. A feature of `uniform` has the
factor `τ(1 - τ)`, so its curve has pieces of degree 5 and that of `freeknot` pieces of degree 3.
The solvers differ. These rows do not enter the rule. A dash means that there is no such number.
"""

const ROWS_HEAD = """
# Moving features: the rows at the middle step size

These are the rows of the [comparison at equal numbers of unknowns](ode_features.md), which states
what each row is, and the conditions. The [records](../assets/ode_features.tsv) hold the other step
sizes, the held-out state and further columns. An error is the largest over the run and over the
coordinates `q`, each over its amplitude, half its range on the grid of the reference with all steps
of the reference. It is ∞ for a run that ended early or threw. `q₁` and `q₂` are the errors of the
coordinates. `step` is the largest error of one step from the state of the run, and `start` that of
the start of its solve: the polynomial step for `moving` and `fitted`, the chord for the other rows
of `scripts/ode_features.jl`, ten midpoint steps for `reversible`. Both have no number where the
exact step that they are measured against did not converge. `dual` is the largest relative residual
of the equation of motion along the curve; it is no error bound. `unresolved` counts the steps whose
quadrature rule decides their result. `calls` are those of the force, `partials` the directional
derivatives in them, per run. `ms per step` is the time of one run of at most $TIMED_STEPS steps
with its setup, over their number. `seeds` is the largest difference between the runs of the two
seeds of a `moving` row, which solve the same equations from other starts. A dash means that there
is no such number.
"""

# The pages `ode_features.md`, with the rule, and `ode_features_rows.md` in the directory `dir`. They
# are two pages, because one with both tables passes the size limit of Documenter.
function write_pages(dir, conditions, records)
    path = joinpath(dir, "ode_features.md")
    open(io -> print_rule_page(io, conditions, records), path, "w")
    open(io -> print_rows_page(io, records), joinpath(dir, "ode_features_rows.md"), "w")
    return path
end

function print_rule_page(io, conditions, records)
    cases = study_verdict(records)
    println(io, PAGE_HEAD)
    # names in code marks, because Markdown reads two underscores in a text as emphasis
    println(
        io, "**Conditions.** ", join(("`$k: $v`" for (k, v) in pairs(conditions)), "; "),
        ". `Float64`.\n")
    println(io, PAGE_RULE)
    for state in STATES
        held = problems_that_hold(cases, state)
        println(io, "On the state `", state, "` the condition of the rule holds for ",
            isempty(held) ? "none of the $(length(FEATURE_STUDY)) problems" :
            join(("`$p`" for p in held), ", "), ".\n")
    end
    print_table(io,
        ("problem", "state", "σ", "S", "h", "source", "rivals converged", "e", "r", "δ",
            "holds at h", "case holds"),
        [("`$(c.problem)`", "`$(c.state)`", c.σ, c.S, s.h, "`$(s.source)`",
             s.rivals_converged, number(s.moving),
             number(s.rival), number(s.δ), yes_no(s.holds), yes_no(c.holds))
         for c in cases for s in c.steps])
    println(io, PAGE_KNOTS)
    print_table(io,
        ("problem", "h", "N", "error, free", "converged", "error, uniform", "converged"),
        map(filter(r -> r.kind === :freeknot, records)) do f
            u = only(filter(
                r -> r.kind === :uniform && r.problem === f.problem && r.h == f.h &&
                     r.N == f.N, records))
            ("`$(f.problem)`", f.h, f.N, number(f.error), converged_steps(f),
                number(u.error), converged_steps(u))
        end)
end

function print_rows_page(io, records)
    println(io, ROWS_HEAD)
    for (id, settings) in pairs(FEATURE_STUDY)
        h = settings.hs[2]
        println(io, "### `", id, "`, h = ", h, ", T = ", settings.T, "\n")
        shown = filter(r -> r.problem === id && r.state === :catalogue && r.h == h, records)
        # with one coordinate its error is that of the run
        coordinates = all(r -> isnan(r.error_q2), shown) ? () : (:error_q1, :error_q2)
        print_table(io,
            ("row", "features", "seed", "N", "converged", "error",
                ("q₁", "q₂")[1:length(coordinates)]..., "step", "start", "dual",
                "unresolved", "calls + partials", "ms per step", "seeds"),
            [(r.σ === :none ? r.kind : "$(r.kind) $(r.σ)", r.features, r.seed, r.N,
                 converged_steps(r), number(r.error), (number(r[c])
                 for c in coordinates)...,
                 number(r.step_error), number(r.start_error), number(r.dual),
                 integer(r.unresolved),
                 r.evaluations < 0 ? "–" : "$(r.evaluations) + $(r.partials)",
                 isnan(r.seconds_per_step) ? "–" :
                 @sprintf("%.2f", 1000 * r.seconds_per_step),
                 number(r.seed_difference))
             for r in sort(shown; by = r -> (r.N, r.kind, r.σ, r.features, r.seed))])
    end
end

# ---- 7. The commands ------------------------------------------------------------------

# `conditions()` gives the head of the file of a part, read before the part runs.
function run_study(dir, names = [part_name(p...) for p in PARTS]; conditions = study_conditions)
    parts = Dict(part_name(p...) => p for p in PARTS)
    unknown = setdiff(names, keys(parts))
    isempty(unknown) ||
        throw(ArgumentError("no part $(join(unknown, ", ")); the parts are " *
                            join((part_name(p...) for p in PARTS), ", ")))
    mkpath(dir)
    return map(names) do name
        head = conditions()
        check_commit(head.commit)
        id, state = parts[name]
        records = run_part(study_problem(id, state), state, FEATURE_STUDY[id])
        write_records(joinpath(dir, name * ".tsv"), head, records)
    end
end

function report_study(dir, docs = joinpath(@__DIR__, "..", "docs", "src");
        conditions = study_conditions)
    check_commit(conditions().commit)
    files = [read_records(joinpath(dir, part_name(p...) * ".tsv")) for p in PARTS]
    shared(c) = NamedTuple(k => v for (k, v) in pairs(c) if k !== :load)
    allequal(shared(first(f)) for f in files) || throw(ArgumentError(
        "the parts come from several commits or machines: " *
        join(unique(shared(first(f)) for f in files), ", ")))
    check_commit(first(first(files)).commit)
    records = reduce(vcat, last.(files))
    check_complete(records)
    loads = [parse(Float64, first(f).load) for f in files]
    conditions = (; shared(first(first(files)))...,
        load = "$(minimum(loads)) to $(maximum(loads))")
    foreach(d -> mkpath(joinpath(docs, d)), ("assets", "benchmarks"))
    write_records(joinpath(docs, "assets", "ode_features.tsv"), conditions, records)
    return write_pages(joinpath(docs, "benchmarks"), conditions, records)
end

# The arguments of a call as a script, and none where this file is included.
const COMMAND = abspath(PROGRAM_FILE) == (@__FILE__) ? ARGS : nothing

# a statement of its own, so that the next one sees the functions of the file
COMMAND !== nothing && first(COMMAND, 1) == ["figures"] &&
    include(joinpath(@__DIR__, "ode_benchmark_plots.jl"))

if COMMAND !== nothing
    command, arguments = first(COMMAND, 1), COMMAND[2:end]
    if command == ["run"] && !isempty(arguments)
        length(arguments) == 1 ? run_study(arguments[1]) :
        run_study(arguments[1], arguments[2:end])
    elseif command == ["report"] && length(arguments) in (1, 2)
        report_study(arguments...)
    elseif command == ["figures"] && length(arguments) == 2
        plot_feature_study(last(read_records(arguments[1])); results_dir = arguments[2])
    else
        error("usage: ode_benchmark_features.jl run <directory> [<problem>-<state> …] | " *
              "report <directory> [<docs/src>] | figures <records.tsv> <directory>")
    end
end
