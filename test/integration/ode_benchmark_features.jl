# The comparison of moving and frozen features of `scripts/ode_benchmark_features.jl`: its settings,
# its rule, its measurements and its files. The rule runs on synthetic records with a known answer,
# and the measurements on problems or with steps outside the study, so no test holds a result of it.
module ODEBenchmarkFeaturesTests

using Test
using CairoMakie
using InteractiveUtils: Markdown

const SCRIPTS = joinpath(@__DIR__, "..", "..", "scripts")
include(joinpath(SCRIPTS, "ode_benchmark_features.jl"))
include(joinpath(SCRIPTS, "ode_benchmark_plots.jl"))

const CATALOG = build_ode_problem_catalog()[1]

# A record with the key of a row: converged, with the given errors and nothing else of interest.
function synthetic(problem, state, h, row; error = 1.0, approximation = 1.0, converged = 10)
    values = (;
        problem, state, row.kind, row.σ, row.features, row.seed, row.N, h, steps = 10,
        converged, outcome = "Success", error, error_q1 = error,
        error_q2 = CATALOG[problem].D == 1 ? NaN : error,
        reference_error = 0.0, approximation, approximation_reference_error = 0.0,
        step_error = 1.0, start_error = NaN, start_failed = 0, dual = 1.0, refined = 1.0,
        unresolved = 0, evaluations = 100, partials = 100, seconds_per_step = 1e-3,
        seed_difference = NaN)
    return NamedTuple{keys(RECORD_TYPES)}(values)
end

# The records of one step size on the spring pendulum, where `change(record)` gives the new fields.
function one_step_size(change)
    rows = study_rows(CATALOG[:spring_pendulum], :catalogue, 0.3)
    map(r -> (s = synthetic(:spring_pendulum, :catalogue, 0.3, r); merge(s, change(s))), rows)
end
is_case(r) = r.kind === :moving && r.σ === :sin && r.features == 2
is_rival(r) = r.kind in (:polynomial, :frozen, :root_k) && r.N == 9
holds(change) = step_verdict(one_step_size(change), :sin, 2).holds

@testset "rule at one step size" begin
    # the rivals have the error 1; a third, 0.25 and 0.375 are far from round-off or exact
    base(r) = is_case(r) ? (; error = 0.25) : (;)
    @test holds(base)
    @test !holds(r -> is_case(r) ? (; error = 0.375) : (;))
    # the limit itself holds: 3 ⋅ 0.25 = 0.75
    @test holds(r -> is_case(r) ? (; error = 0.25) : (; error = 0.75))
    @test !holds(r -> is_case(r) ? (; error = 0.25) : (; error = 0.75 - 1e-9))
    # the largest error over the seeds, so one seed is not enough
    @test !holds(r -> is_case(r) && r.seed == 1 ? (; error = 0.25) : (;))
    @test !holds(r -> is_case(r) && r.seed == 2 ? (; error = 0.25) : (;))
    # each rival with N = 9 alone can end it
    key(r) = (r.kind, r.σ, r.seed)
    rivals = key.(filter(is_rival, one_step_size(base)))
    @test length(rivals) == 6
    for rival in rivals
        @test !holds(r -> is_rival(r) && key(r) == rival ? (; error = 0.5) : base(r))
    end
    # and no other row can: another N, the control, the other activation, a package method
    other(r) = is_case(r) || is_rival(r) ? base(r) : (; error = 1e-9, converged = 0)
    @test holds(other)
    @test step_verdict(one_step_size(other), :sin, 2).source === :run
end

@testset "error of the reference" begin
    # 3(0.25 + δ) ≤ 1 - δ holds up to δ = 1/16
    at(δ) = holds(r -> (; error = is_case(r) ? 0.25 : 1.0, reference_error = δ))
    @test at(0.0625)
    @test !at(0.0626)
    # below the error of the reference nothing holds, also for equal zeros
    @test !holds(r -> (; error = 0.0))
    @test !holds(r -> (; error = is_case(r) ? 0.0 : 1e-15, reference_error = 1e-14))
end

@testset "source of the errors" begin
    # by the runs it holds, and by the approximation not; and the other way round
    runs(r) = is_case(r) ? (; error = 0.1) : (;)
    curves(r) = is_case(r) ? (; approximation = 0.1) : (;)
    @test step_verdict(one_step_size(runs), :sin, 2).source === :run
    @test holds(runs) && !holds(curves)
    # one step of one moving row did not converge, or its run threw
    for change in ((; converged = 9), (; converged = 0, error = Inf),
            (; converged = -1, error = Inf)),
        seed in SEEDS

        with(f) = r -> is_case(r) && r.seed == seed ? merge(f(r), change) : f(r)
        verdict = step_verdict(one_step_size(with(curves)), :sin, 2)
        @test verdict.source === :approximation && verdict.holds
        @test !holds(with(runs))
    end
    # a rival whose steps did not all converge keeps the error of its run
    polynomial(r) = is_rival(r) && r.kind === :polynomial
    late(error) = r -> polynomial(r) ? (; converged = 9, error) : runs(r)
    @test holds(late(1.0)) && !holds(late(0.2))
    verdict = step_verdict(one_step_size(late(0.2)), :sin, 2)
    @test verdict.source === :run && verdict.rivals_converged == "5 of 6"
    # one that ended early has the error Inf and is not the smallest
    @test holds(late(Inf))
    # where all of them did, no run is left to compare with
    ended(f) = r -> is_rival(r) ? merge(f(r), (; converged = 0, error = Inf)) : f(r)
    verdict = step_verdict(one_step_size(ended(curves)), :sin, 2)
    @test verdict.source === :approximation && verdict.holds
    @test !holds(ended(runs))
    # the approximation has a reference error of its own
    @test !holds(r -> merge(curves(r),
        (; converged = 0, approximation_reference_error = 0.2)))
end

@testset "records that the rule refuses" begin
    records = one_step_size(r -> (;))
    verdict(rows) = step_verdict(rows, :sin, 2)
    dropped(is_row) = verdict(filter(!is_row, records))
    doubled(is_row) = verdict(vcat(records, filter(is_row, records)))
    @test_throws r"^ArgumentError: .*seeds" dropped(r -> is_case(r) && r.seed == 1)
    @test_throws r"^ArgumentError: .*seeds" doubled(r -> is_case(r) && r.seed == 1)
    for kind in (:polynomial, :frozen, :root_k)
        is_row(r) = is_rival(r) && r.kind === kind && r.seed in (0, 2) && r.σ !== :tanh
        @test count(is_row, records) == 1
        @test_throws r"^ArgumentError: .*rival" dropped(is_row)
        @test_throws r"^ArgumentError: .*rival" doubled(is_row)
    end
    @test_throws r"^ArgumentError: .*not finite" holds(
        r -> is_case(r) ? (; error = NaN) : (;))
    @test_throws r"^ArgumentError: .*not finite" holds(
        r -> (; converged = 0, approximation = NaN))
    # the run of a rival with the error NaN, where without the refusal the approximation decides
    broken(r) = is_rival(r) && r.kind === :polynomial
    @test_throws r"^ArgumentError: .*rival with N = 9 has the error NaN" holds(
        r -> broken(r) ? (; error = NaN) : is_rival(r) ? (; error = Inf) : (;))
    @test_throws r"^ArgumentError: .*rival with N = 9 has the error NaN" holds(
        r -> broken(r) ? (; error = NaN) : is_case(r) ? (; converged = 9) : (;))
    # only the spring pendulum has the row at √K
    pendulum = [synthetic(:pendulum, :catalogue, 1.0, r)
                for r in study_rows(CATALOG[:pendulum], :catalogue, 1.0)]
    @test verdict(pendulum).rivals_converged == "5 of 5"
end

# Every record of the study. `better(r)` says where the runs have the error 0.1 in place of 1.
function all_records(better)
    [synthetic(id, state, h, r;
         error = r.kind === :moving && better((; id, state, h, r.σ, S = r.features)) ? 0.1 :
                 1.0)
     for (id, settings) in pairs(FEATURE_STUDY) for state in STATES for h in settings.hs
     for r in study_rows(study_problem(id, state), state, h)]
end
function answer(better, state = :catalogue)
    problems_that_hold(study_verdict(all_records(better)), state)
end

@testset "two neighbouring step sizes" begin
    on(hs) = c -> c.id === :kepler_e09 && c.σ === :tanh && c.S == 3 && c.h in hs
    @test answer(c -> false) == []
    @test answer(on((0.025, 0.05))) == [:kepler_e09]
    @test answer(on((0.05, 0.1))) == [:kepler_e09]
    @test answer(on((0.025, 0.1))) == []
    @test answer(on((0.05,))) == []
    # one activation and one S at both step sizes
    @test answer(c -> c.id === :pendulum && (c.h, c.S) in ((0.5, 1), (1.0, 2))) == []
    @test answer(c -> c.id === :pendulum && (c.h, c.σ) in ((0.5, :sin), (1.0, :tanh))) == []
    # the two states are apart
    @test answer(c -> c.state === :held_out) == []
    @test answer(c -> c.state === :held_out, :held_out) == collect(keys(FEATURE_STUDY))
end

@testset "settings" begin
    for (id, settings) in pairs(FEATURE_STUDY)
        spec = CATALOG[id]
        i = findfirst(==(settings.hs[1]), spec.h_ladder)
        @test collect(settings.hs) == spec.h_ladder[i:(i + 2)]
        @test all(h -> isinteger(round(settings.T / h; digits = 9)), settings.hs)
        held_out = study_problem(id, :held_out)
        @test held_out.q0 != spec.q0 && study_problem(id, :catalogue).q0 == spec.q0
        rows = study_rows(spec, :catalogue, settings.hs[1])
        spring = id === :spring_pendulum
        @test length(rows) == (spec.D == 1 ? 58 : 52) + 3 * spring
        @test length(study_rows(held_out, :held_out, settings.hs[1])) == 27 + 3 * spring
        @test all(r -> !(r.method isa FeatureGalerkin) || unknowns(r.method) == r.N, rows)
        @test all(r -> !(r.method isa FeatureGalerkin) || r.seed in (0, r.method.seed), rows)
        for S in 1:3
            count_of(kind) = count(r -> r.kind === kind && r.N == 3 + 3S, rows)
            @test count_of(:moving) == 4 && count_of(:frozen) == 4 &&
                  count_of(:polynomial) == 1
            @test count_of(:root_k) == spring
        end
        @test count(r -> r.kind === :polynomial && r.N == 3, rows) == 1
        @test sort(unique(r.features for r in rows if r.kind === :frozen)) ==
              [1, 2, 3, 6, 9]
        @test count(r -> r.kind === :fitted, rows) == 12
        @test [r.N for r in rows if r.kind === :gauss] == [4, 7]
        free = filter(r -> r.kind === :freeknot, rows)
        @test [r.N for r in free] == [r.N for r in rows if r.kind === :uniform] ==
              (spec.D == 1 ? [5, 7, 9] : [])
        # max(8, ⌈32/m⌉) nodes on each of the m = 2, 3 and 4 pieces
        @test [length(QuadratureRules.nodes(r.method.quadrature)) for r in free] ==
              (spec.D == 1 ? [16, 11, 8] : [])
        # the solver of the package rows
        for r in rows
            @test solver_options(r.method) == (r.kind === :reversible ?
                   (regularization_factor = 1e-5, max_iterations = 120) : (;))
        end
    end
    # the kinks of the uniform row in τ = (z + 1) / 2
    uniform = uniform_galerkin(4)
    @test vec((1 .- uniform.b ./ uniform.w) ./ 2) ≈ [0.2, 0.4, 0.6, 0.8]
    # the features at √K follow τ(1 - τ) sin(√K (t - t₀) + k) without an error
    h = 0.6
    ω = sqrt(1000.0) * h
    τ = fine_rule(Float64).τ
    velocity = [(1 - 2x) * sin(ω * x + k) + ω * x * (1 - x) * cos(ω * x + k)
                for k in 1:2, x in τ]
    @test best_approximation(root_k_galerkin(6, h, 2), velocity).error < 1e-10
    @test best_approximation(polynomial_galerkin(6), velocity).error > 1e-2
end

@testset "reference" begin
    values = [k^9 / 1e9 - 2k^4 + d for d in 1:2, k in 1.0:14.0]
    @test all(x -> interpolate_grid(values, x) ≈ [x^9 / 1e9 - 2x^4 + d for d in 1:2],
        (1.0, 1.3, 6.5, 9.9, 14.0))
    @test_throws r"^ArgumentError: .*10 points" interpolate_grid(values[:, 1:9], 2.0)
    # Kepler's problem: the velocity is the momentum of the exact solution
    spec, h, n = CATALOG[:kepler_e07], 0.1, 3
    reference = study_reference(spec, h, n)
    τ = fine_rule(Float64).τ
    for k in 1:n
        # the first time is that of the perihelion
        _, p = exact_kepler_perihelion([0.0; (k - 1 .+ τ) .* h], 0.7)
        @test reference.velocities[k] ≈ h .* reduce(hcat, p[2:end]) rtol = 1e-10
    end
    @test 0 < reference.error < 1e-11 && 0 < reference.velocity_error < 1e-11
    qs, ps = exact_kepler_perihelion((0:n) .* h, 0.7)
    @test reference.qs ≈ qs && reference.ps ≈ ps
    # a coarse reference says so
    coarse = study_reference(with_reference_step(spec, 0.05 / 5), 0.1, n)
    @test coarse.velocity_error > 100 * reference.velocity_error
    # both errors against the reference with half its step, whose amplitudes differ
    half = study_reference(with_reference_step(spec, 0.05 / 10), 0.1, n)
    w = fine_rule(Float64).w
    @test coarse.amplitude[1] < 0.7 * coarse.amplitude[2] < 0.7
    @test coarse.velocity_error ≈
          maximum(sqrt(sum(abs2.(v .- u) * w))
    for (v, u) in zip(coarse.velocities, half.velocities)) / coarse.amplitude[2]
    @test coarse.error ≈
          maximum(maximum(abs.(a .- b) ./ coarse.amplitude)
    for (a, b) in zip(coarse.qs, half.qs))
    # one period in three steps, whose ends leave out the aphelion and the ends of the minor axis;
    # the amplitudes are the half axes of the ellipse, up to the square of the reference step
    @test study_reference(spec, 2π / 3, 3).amplitude ≈ [1.0, sqrt(1 - 0.7^2)] rtol = 1e-5
    # with explicit time the velocity belongs to the time of its node: its integral is the
    # displacement of each step
    phase = study_reference(CATALOG[:perturbed_pendulum_phase], 0.25, 4)
    for k in 1:4
        @test phase.velocities[k] * w ≈ phase.qs[k + 1] .- phase.qs[k] atol = 1e-12
    end
    # the closed form of the best approximation: the degree 3 leaves the last term of the velocity
    curve = (;
        velocities = [c .* [1, 0] .* τ' .^ 3 for c in (4, 8)], amplitude = [0.25, 0.5])
    P₃ = @. 20τ^3 - 30τ^2 + 12τ - 1
    @test approximation_error(polynomial_galerkin(3), curve) ≈
          8 / 20 * sqrt(sum(w .* P₃ .^ 2)) / 0.5
end

@testset "curves of the package methods" begin
    networks = (reversible_network(tanh), reversible_network(network_relu3))
    # steep ReLU³ features with kinks at 0.3, 0.4 and their mirror images: the rule is cut there, so
    # it integrates the velocity, a piecewise polynomial, without an error
    x = [1.0, -0.5, 0.3, 0.2, 0.7, 50.0, -30.0, -15.0, 12.0]
    rule, Q, V = package_curve(networks[2], x, [0.2], 0.5)
    @test 0.2 .+ 0.5 .* V * rule.primitive' ≈ Q rtol = 1e-12
    # one and two degrees of freedom
    for (id, h, methods) in (
        (:morse_oscillator, 0.5,
        (VPRKGauss(4), networks...,
            FreeKnotSpline(2; quadrature = GaussLegendreQuadrature(8)))),
        (:kepler_e07, 0.05, (VPRKGauss(4), networks...)))
        spec, n = CATALOG[id], 2
        problem = spec.build_lode(
            spec.q0, spec.p0; timespan = (0.0, n * h), timestep = h)
        for method in methods
            data = Any[]
            result = with_logger(NullLogger()) do
                integrate(problem, method; solver_options(method)...,
                    callback = (run, k, status) -> push!(data, curve_data(method, run.integrator)))
            end
            solution = _unpack_sol(result)
            for k in 1:n
                q₀, q₁ = collect(Float64, solution.q[k - 1]),
                collect(Float64, solution.q[k])
                rule, Q, V = package_curve(method, data[k], q₀, h)
                @test q₀ .+ h .* V * rule.primitive' ≈ Q atol = 1e-9
                @test q₀ .+ h .* V * rule.w ≈ q₁ atol = 1e-11
                if method isa ShallowNetAutodiffReversible &&
                   method.basis.activation === tanh
                    # the values that the package records on 41 points of the step
                    recorded = permutedims(result[2][k])
                    @test Q ≈
                          reduce(hcat, [interpolate_grid(recorded, 1 + 40τ) for τ in rule.τ]) atol = 1e-8
                end
            end
        end
    end
end

# The same problem with a force to which each call adds `error(t)`.
function disturb_force(problem, error)
    e = GeometricIntegratorsBase.equation(problem)
    force(f, t, q, v, params) = (e.f(f, t, q, v, params); f .+= error(t); nothing)
    return LODEProblem(e.ϑ, force, e.g, e.ω, e.lagrangian, problem.timespan,
        problem.timestep, problem.ics; e.v̄, e.f̄, e.invariants, problem.parameters,
        e.periodicity)
end

# The problem `spec` whose `LODEProblem` comes from `build`.
function with_build(spec, build)
    ODEProblemSpec((f === :build_lode ? build : getfield(spec, f)
    for f in fieldnames(ODEProblemSpec))...)
end

# The problem `spec` with a force that is `NaN` after the time `t_end`.
function with_broken_force(spec, t_end)
    with_build(spec,
        (q, p; kwargs...) -> disturb_force(
            spec.build_lode(q, p; kwargs...), t -> t > t_end ? NaN : 0.0))
end

@testset "one record" begin
    # the oscillator with the frequency √0.5, whose exact step is known
    spec, h, n = CATALOG[:harmonic_oscillator], 0.5, 8
    reference = study_reference(spec, h, n)
    measure(row, spec = spec; kwargs...) = with_logger(NullLogger()) do
        study_record(spec, :catalogue, h, n, row, reference; kwargs...)
    end
    record(row) = first(measure(row))
    row(kind, σ, features, N, method) = (; kind, σ, features, seed = 0, N, method)
    ω = sqrt(0.5)
    exact(q, p) = [cos(ω * h) * q + sin(ω * h) / ω * p]
    for (kind, method) in (:polynomial => polynomial_galerkin(2), :gauss => VPRKGauss(2),
        :reversible => reversible_network(network_relu3))
        r = record(row(kind, :none, 0, 2, method))
        problem = spec.build_lode(spec.q0, spec.p0; timespan = (0.0, n * h), timestep = h)
        s = with_logger(NullLogger()) do
            _unpack_sol(integrate(problem, method; solver_options(method)...))
        end
        step = maximum(abs(s.q[k][1] - exact(s.q[k - 1][1], s.p[k - 1][1])[1]) for k in 1:n)
        run = maximum(abs(s.q[k][1] - reference.qs[k + 1][1]) for k in 1:n)
        @test r.step_error ≈ step / reference.amplitude[1] rtol=1e-3 atol=1e-12
        @test r.error ≈ run / reference.amplitude[1] rtol=1e-3 atol=1e-12
        @test r.error_q1 == r.error && isnan(r.error_q2)
        @test r.converged == n - s.stats.nnonlinconvfail
        @test r.start_failed == (kind === :polynomial ? 0 : -1)
        @test r.evaluations > 0 && r.seconds_per_step > 0 && isfinite(r.dual)
        @test keys(r) == keys(RECORD_TYPES)
    end
    # the start of a linear dictionary is the chord q + h p
    r = record(row(:polynomial, :none, 0, 2, polynomial_galerkin(2)))
    @test r.start_error > 10 * r.step_error && r.unresolved == 0 && r.start_failed == 0
    @test isnan(record(row(:gauss, :none, 0, 2, VPRKGauss(2))).start_error)
    # a run whose steps stop after one iteration
    unfinished = row(:moving, :sin, 1, 6,
        moving_galerkin(:sin, 1; tolerance = 1e-3, max_iterations = 1))
    r = record(unfinished)
    @test r.converged < n && r.outcome != "Success" && isfinite(r.error)
    # the polynomial step before the fit has the same limits
    @test r.start_failed == n
    # a rule of 5 nodes for a feature with the slope 20 decides the result
    coarse = frozen_galerkin(:sin, fill(20.0, 1, 1), zeros(1, 1); nodes = 5)
    @test record(row(:frozen, :sin, 1, 4, coarse)).unresolved == n
    # a run that throws
    r, states = measure(row(:gauss, :none, 0, 2, nothing))
    @test r.converged == -1 && r.error == Inf && r.outcome == "MethodError"
    @test keys(r) == keys(RECORD_TYPES) && isnothing(states)
    # an interrupt ends the study and is no record
    interrupted = with_build(spec, (q, p; kwargs...) -> throw(InterruptException()))
    @test_throws InterruptException measure(
        row(:gauss, :none, 0, 2, VPRKGauss(2)), interrupted)
    # two coordinates, each with its own error
    kepler = CATALOG[:kepler_e07]
    orbit = study_reference(kepler, 0.1, 2)
    r, states = study_record(
        kepler, :catalogue, 0.1, 2, row(:polynomial, :none, 0, 4, polynomial_galerkin(4)), orbit)
    errors = [maximum(abs(q[k] - x[k]) for (q, x) in zip(states, orbit.qs)) /
              orbit.amplitude[k] for k in 1:2]
    @test [r.error_q1, r.error_q2] ≈ errors && r.error == max(r.error_q1, r.error_q2)
    @test !isapprox(errors...; rtol = 0.1)
    r, _ = study_record(
        kepler, :catalogue, 0.1, 2, row(:gauss, :none, 0, 2, nothing), orbit)
    @test r.error_q1 == r.error_q2 == Inf
    # the best approximation of a moving row has 16 fits, and its step 4
    fits(starts) = approximation_error(moving_galerkin(:tanh, 2; seed = 0, starts), orbit)
    moving = row(:moving, :tanh, 2, 9, moving_galerkin(:tanh, 2; seed = 0))
    r, _ = study_record(kepler, :catalogue, 0.1, 2, moving, orbit)
    @test r.approximation ≈ fits(16) rtol = 0.01
    @test fits(16) < 0.5 * fits(4)
    # a run that ends in the fifth step: its first four steps are measured
    broken = with_broken_force(spec, 4h)
    for (kind, method) in (:polynomial => polynomial_galerkin(2), :gauss => VPRKGauss(2))
        r, states = measure(row(kind, :none, 0, 2, method), broken)
        whole = record(row(kind, :none, 0, 2, method))
        @test r.error == r.error_q1 == Inf && isnothing(states)
        @test r.converged == 4 && r.outcome == "Unstable" && r.steps == n
        @test 0 < r.step_error <= whole.step_error && 0 < r.dual <= whole.dual
        @test isfinite(r.seconds_per_step)
    end
    # where the four steps before the end did not converge, no step did
    @test first(measure(unfinished, broken)).converged == 0
    # a run that ends in its first step measures none
    for method in (polynomial_galerkin(2), VPRKGauss(2))
        r, _ = measure(row(:gauss, :none, 0, 2, method), with_broken_force(spec, -1.0))
        @test r.converged == 0 && r.error == Inf && r.outcome == "Unstable"
        @test isnan(r.step_error) && isnan(r.dual) && isnan(r.seconds_per_step)
    end
    # a force that is `NaN` from one of its calls on; it can end a run after a step that converged,
    # whose momentum is `NaN`, and that step does not count
    whole = spec.build_lode(spec.q0, spec.p0; timespan = (0.0, 3h), timestep = h)
    after_success = map(1:16) do last_call
        calls = Ref(0)
        problem = disturb_force(whole, t -> (calls[] += 1) >= last_call ? NaN : 0.0)
        r = with_logger(() -> run_method(problem, VPRKGauss(2), spec, h), NullLogger())
        @test r.converged == r.taken == length(r.starts) < 3
        @test all(k -> isfinite(r.solution.q[k][1]) && isfinite(r.solution.p[k][1]), 0:(r.taken))
        isnan(r.solution.p[r.taken + 1][1])
    end
    @test any(after_success)
    # after the first step an error of the force that changes with each call keeps the solver from
    # its tolerance, and the run goes on
    noise = Ref(0)
    noisy = disturb_force(whole, t -> t > h ? 1e-3 * sin(noise[] += 1) : 0.0)
    r = with_logger(() -> run_method(noisy, VPRKGauss(2), spec, h), NullLogger())
    @test r.taken == 3 && r.converged == 3 - r.solution.stats.nnonlinconvfail == 1
    # the timed run of a feature method has no diagnostics, whose calls are not those of a step
    counted, counter = counted_problem(whole)
    integrate(counted, polynomial_galerkin(2); diagnostics = false)
    calls_of_a_run, counter.values = counter.values, 0
    measure_seconds(k -> counted, polynomial_galerkin(2), 3)
    @test counter.values == 2 * calls_of_a_run
    # and at most ten steps
    timed = Int[]
    measure_seconds(k -> (push!(timed, k); whole), VPRKGauss(2), 25)
    @test timed == [10, 10]
    # an exact step that ends early is no state
    exact_end = with_logger(() -> exact_step(broken, 4h, [1.0], [0.0], h), NullLogger())
    @test all(isnan, exact_end)
    # a spline has no count of calls
    r = record(row(:freeknot, :relu3, 1, 5, FreeKnotSpline(1)))
    @test r.evaluations == r.partials == -1 && r.converged == n
    # the difference from another run is over the amplitude
    method = row(:moving, :sin, 1, 6, moving_galerkin(:sin, 1))
    _, states = measure(method)
    r, _ = measure(method; first_run = [q .+ 0.25 for q in states])
    @test r.seed_difference ≈ 0.25 / reference.amplitude[1]
end

@testset "terms of a record" begin
    # a problem with explicit time, at a step outside the study, and one with two coordinates
    gauss = :gauss => VPRKGauss(2)
    for (id, h, package_rows) in (
        (:perturbed_pendulum_phase, 0.25, [gauss, :reversible => reversible_network(tanh)]),
        (:kepler_e07, 0.1, [gauss]))
        spec, n = CATALOG[id], 3
        reference = study_reference(spec, h, n)
        measure(kind, method) = with_logger(NullLogger()) do
            first(study_record(spec, :catalogue, h, n,
                (; kind, σ = :none, features = 0, seed = 0, N = 4, method), reference))
        end
        problem = spec.build_lode(spec.q0, spec.p0; timespan = (0.0, n * h), timestep = h)
        for (kind, method) in package_rows
            r = measure(kind, method)
            data = Any[]
            counted, counter = counted_problem(problem)
            s = with_logger(NullLogger()) do
                _unpack_sol(integrate(counted, method; solver_options(method)...,
                    callback = (run, k, status) -> push!(data, curve_data(method, run.integrator))))
            end
            # step k goes from (k - 1)h to kh
            q(k) = collect(Float64, s.q[k])
            p(k) = collect(Float64, s.p[k])
            function from_state(k, substeps, m)
                short = spec.build_lode(q(k - 1), p(k - 1);
                    timespan = ((k - 1) * h, k * h), timestep = h / substeps)
                return collect(Float64, integrate(short, m).q[end])
            end
            exact = [from_state(k, 100, VPRKGauss(4)) for k in 1:n]
            step = [abs.(q(k) .- exact[k]) for k in 1:n]
            @test r.step_error ≈ maximum(maximum(e ./ reference.amplitude) for e in step) rtol = 1e-4
            if kind === :reversible
                start = [abs.(from_state(k, 10, VPRKGauss(1)) .- exact[k]) for k in 1:n]
                @test r.start_error ≈
                      maximum(maximum(e ./ reference.amplitude) for e in start) rtol = 1e-4
            else
                @test isnan(r.start_error)
            end
            duals = map(1:n) do k
                rule, Q, V = package_curve(method, data[k], q(k - 1), h)
                dual_residual(problem, (k - 1) * h, h, Q, V; rule).relative
            end
            @test r.dual ≈ maximum(duals) rtol = 1e-6
            @test r.evaluations == counter.values && r.partials == counter.partials
            @test 0 < r.partials != r.evaluations > n
        end
        # a row of `ode_features.jl` has the largest or the summed numbers of its steps
        r = measure(:polynomial, polynomial_galerkin(4))
        _, steps = integrate(problem, polynomial_galerkin(4))
        @test r.dual == maximum(s.dual_relative for s in steps)
        @test r.refined == maximum(s.refined_residual for s in steps) != r.dual
        @test r.evaluations == sum(s.evaluations for s in steps) > n
        @test r.partials == sum(s.partials for s in steps) != r.evaluations
        # the two errors of the reference are apart
        @test r.reference_error == reference.error != reference.velocity_error
        @test r.approximation_reference_error == reference.velocity_error
    end
end

@testset "exact steps without convergence and the time per step" begin
    # an error of the force that changes with each call keeps solves from their tolerance, and the runs
    # of the exact step and of the midpoint start take all their steps
    spec, h, q₀, p₀, calls = CATALOG[:harmonic_oscillator], 0.5, [1.0], [0.0], Ref(0)
    noisy = with_build(spec,
        (q, p; kwargs...) -> disturb_force(
            spec.build_lode(q, p; kwargs...), t -> 1e-3 * sin(calls[] += 1)))
    for (method, substeps) in ((VPRKGauss(8), ceil(Int, h / spec.h_ref)), (
        VPRKGauss(1), 10))
        s = with_logger(NullLogger()) do
            integrate(
                noisy.build_lode(q₀, p₀; timespan = (0.0, h), timestep = h / substeps), method)
        end
        @test s.stats.naccept == substeps && s.stats.nnonlinconvfail > 0
    end
    with_logger(NullLogger()) do
        # an exact step without convergence is no exact value
        @test all(isnan, exact_step(noisy, 0.0, q₀, p₀, h))
        errors = step_errors(noisy, h, [q₀, q₀], [p₀, p₀], [q₀], [1.0])
        @test isnan(errors.ends) && isnan(errors.begins)
        # a start without convergence is still a start
        @test all(isfinite, package_start(reversible_network(tanh), noisy, 0.0, q₀, p₀, h))
        # and one whose run ends early is none
        broken = with_broken_force(spec, h / 2)
        @test all(isnan, package_start(reversible_network(tanh), broken, 0.0, q₀, p₀, h))
    end
    # the time of the second run over the number of its steps, of which at most ten are timed
    morse = CATALOG[:morse_oscillator]
    build(k) = morse.build_lode(morse.q0, morse.p0; timespan = (0.0, 0.5k), timestep = 0.5)
    for (taken, k) in ((3, 3), (25, 10))
        ticks = UInt64[2_000_000_000, 7_000_000_000]
        @test measure_seconds(build, VPRKGauss(2), taken; clock = () -> popfirst!(ticks)) ≈
              5 / k
        @test isempty(ticks)
    end
end

@testset "one part" begin
    # two step sizes of a problem outside the study, with the rows of the held-out state
    spec = CATALOG[:morse_oscillator]
    records = redirect_stderr(devnull) do
        run_part(spec, :held_out, (T = 1.0, hs = (0.25, 0.5)))
    end
    key(r) = (r.kind, r.σ, r.features, r.seed, r.N)
    for (h, n) in ((0.25, 4), (0.5, 2))
        at_h = filter(r -> r.h == h, records)
        @test key.(at_h) == key.(study_rows(spec, :held_out, h))
        @test all(r -> r.steps == n && r.state === :held_out && 0 <= r.converged <= n, at_h)
        # a moving row of the second seed has the difference from the first, and no other row
        @test all(r -> isfinite(r.seed_difference) == (r.kind === :moving && r.seed == 2), at_h)
        @test all(r -> isfinite(r.approximation), at_h)
    end
    # the best approximation of a polynomial gets better with its degree
    best = [r.approximation for r in records if r.kind === :polynomial && r.h == 0.5]
    @test issorted(best; rev = true) && best[1] > 10 * best[3]
end

@testset "files" begin
    best(c) = c.id === :spring_pendulum && c.σ === :sin && c.S == 2
    records = all_records(best)
    records[1] = merge(records[1], (;
        outcome = "DomainError", error_q2 = Inf, seconds_per_step = NaN))
    conditions = (; commit = "abc: 1", load = "1.0")
    mktempdir() do dir
        path = write_records(joinpath(dir, "a.tsv"), conditions, records)
        c, r = read_records(path)
        @test c == conditions && isequal(r, records)
        write(joinpath(dir, "b.tsv"), replace(read(path, String), "start_error" => "seed_error"))
        @test_throws r"^ArgumentError: .*other columns" read_records(joinpath(dir, "b.tsv"))
        short = replace(read(path, String), r"\tNaN\n$" => "\n")
        write(joinpath(dir, "c.tsv"), short)
        @test_throws r"^ArgumentError: .*cells" read_records(joinpath(dir, "c.tsv"))
        write(joinpath(dir, "d.tsv"), "")
        @test_throws r"^ArgumentError: .*d\.tsv has other columns" read_records(joinpath(dir, "d.tsv"))
    end
    # full round-trip precision in stored records so serialisation does not flip a verdict
    @test parse(Float64, print_cell(1.2345678901234567e-7)) === 1.2345678901234567e-7
    mktempdir() do dir
        boundary = one_step_size(r -> is_case(r) ?
                                      (; error = 0.2500004, reference_error = 1e-14) :
                                      (; error = 0.7500008, reference_error = 1e-14))
        @test !step_verdict(boundary, :sin, 2).holds
        path = write_records(joinpath(dir, "boundary.tsv"), conditions, boundary)
        @test !step_verdict(last(read_records(path)), :sin, 2).holds
    end
    @test check_complete(records) === nothing
    @test_throws r"^ArgumentError: .*missing" check_complete(records[2:end])
    @test_throws r"^ArgumentError: .*twice" check_complete(vcat(records, records[1:1]))
    @test_throws r"^ArgumentError: .*no row" check_complete(
        vcat(records, merge(records[1], (; h = 7.0))))
    # the conditions of a run
    c = study_conditions()
    @test occursin(r"^([0-9a-f]{12,}(-dirty)?|none)$", c.commit)
    @test c.julia == string(VERSION) && c.load isa Real
    # the ten parts, their report and its page
    mktempdir() do dir
        docs = joinpath(dir, "docs")
        function write_parts(change = (id, part) -> part; commit = id -> "abc", processor = id -> "x")
            for (id, state) in PARTS
                part = filter(r -> r.problem === id && r.state === state, records)
                write_records(joinpath(dir, part_name(id, state) * ".tsv"),
                    (; commit = commit(id), processor = processor(id),
                        geometric_integrators_base = "0.8.6",
                        load = state === :catalogue ? "2.0" : "3.0"),
                    change(id, part))
            end
        end
        clean = () -> (; commit = "abc")
        write_parts()
        page = read(report_study(dir, docs; conditions = clean), String)
        for state in STATES
            @test occursin(
                "On the state `$state` the condition of the rule holds for " *
                "`spring_pendulum`.",
                page)
        end
        # the load is the one condition that may differ between the parts
        @test occursin("commit: abc", page) && occursin("load: 2.0 to 3.0", page)
        @test isequal(last(read_records(joinpath(docs, "assets", "ode_features.tsv"))), records)
        cells = [split(l, '|') for l in split(page, '\n') if startswith(l, "|")]
        @test all(c -> length(c) in (14, 9), cells)
        @test count(c -> length(c) == 14, cells) == 2 + 5 * 2 * 6 * 3
        # the free knots of two problems at three step sizes
        @test count(c -> length(c) == 9, cells) == 2 + 2 * 3 * 3
        rows = readlines(joinpath(docs, "benchmarks", "ode_features_rows.md"))
        cells = [split(l, '|') for l in rows if startswith(l, "|")]
        # two problems with one coordinate and 58 rows, three with two and 52, 52 and 55
        @test count(c -> length(c) == 15, cells) == 2 * (2 + 58)
        @test count(c -> length(c) == 17, cells) == length(cells) - 120 ==
              3 * 2 + 52 + 52 + 55
        # the names as a reader sees them, where two underscores in a text give italics
        html = Markdown.html(Markdown.parse(page))
        @test !occursin("<em>", html)
        @test !occursin("<em>", Markdown.html(Markdown.parse(join(rows, '\n'))))
        @test occursin("<code>geometric_integrators_base: 0.8.6</code>", html)
        for id in keys(FEATURE_STUDY)
            @test count("<code>$id</code></td>", html) ==
                  2 * 6 * 3 + (CATALOG[id].D == 1 ? 9 : 0)
        end
        for (name, n) in ("catalogue" => 90, "held_out" => 90, "run" => 180)
            @test count("<code>$name</code></td>", html) == n
        end
        # without a problem that holds
        none = all_records(c -> false)
        write_pages(dir, (; commit = "abc"), none)
        @test occursin("holds for none of the 5 problems.",
            read(joinpath(dir, "ode_features.md"), String))
        # a number that is missing is a dash, and the error of a run that ended early ∞
        is_spline(r) = r.problem === :pendulum && r.h == 1.0 && r.kind === :freeknot &&
                       r.N == 5
        gaps = (; converged = -1, error = Inf, unresolved = -1, evaluations = -1,
            partials = -1, seconds_per_step = NaN)
        write_pages(dir, (; commit = "abc"),
            map(r -> is_spline(r) ? merge(r, gaps) : r, none))
        @test occursin(
            "| `pendulum` | 1.0 | 5 | ∞ | – | 1.0e+00 | 10/10 |",
            read(joinpath(dir, "ode_features.md"), String))
        @test occursin(
            "| freeknot relu3 | 1 | 0 | 5 | – | ∞ | 1.0e+00 | – | 1.0e+00 | – | – | – | – |",
            read(joinpath(dir, "ode_features_rows.md"), String))
        # what the report refuses
        on_pendulum(change) = (id, part) -> id === :pendulum ? change(part) : part
        write_parts(on_pendulum(part -> part[2:end]))
        @test_throws r"^ArgumentError: .*missing" report_study(dir, docs; conditions = clean)
        write_parts(on_pendulum(part -> vcat(part, part[1:1])))
        @test_throws r"^ArgumentError: .*twice" report_study(dir, docs; conditions = clean)
        write_parts(on_pendulum(part -> vcat(part, merge(part[1], (; seed = 3)))))
        @test_throws r"^ArgumentError: .*no row" report_study(dir, docs; conditions = clean)
        write_parts(; commit = id -> id === :pendulum ? "abc" : "abd")
        @test_throws r"^ArgumentError: .*several commits" report_study(
            dir, docs; conditions = clean)
        write_parts(; processor = id -> id === :pendulum ? "x" : "y")
        @test_throws r"^ArgumentError: .*several commits or machines" report_study(
            dir, docs; conditions = clean)
        # code without a commit, or with changes after it, before a part runs and in a report
        for commit in ("none", "0123456789ab-dirty")
            write_parts(; commit = id -> commit)
            refused = @test_throws r"^ArgumentError: .*clean commit" report_study(
                dir, docs; conditions = clean)
            # a code that accepts the commit would run a part of the study here
            refused isa Test.Pass || continue
            write_parts()
            @test_throws r"^ArgumentError: .*clean commit" report_study(
                dir, docs; conditions = () -> (; commit))
            @test_throws r"^ArgumentError: .*clean commit" run_study(
                joinpath(dir, "runs"), ["pendulum-held_out"]; conditions = () -> (; commit))
        end
        write_parts()
        rm(joinpath(dir, "pendulum-held_out.tsv"))
        @test_throws r"^SystemError: opening file .*pendulum-held_out\.tsv" report_study(
            dir, docs; conditions = clean)
        @test_throws r"^ArgumentError: no part" run_study(dir, ["pendulum"])
    end
end

@testset "figure" begin
    records = filter(r -> r.problem === :pendulum, all_records(c -> false))
    records = map(records) do r
        r.kind === :moving ? merge(r, (; converged = 9)) :
        r.kind === :freeknot ? merge(r, (; evaluations = -1)) :
        r.kind === :reversible ? merge(r, (; error = Inf)) : r
    end
    fig = feature_study_figure(records, :pendulum)
    axes = filter(x -> x isa Axis, fig.content)
    @test length(axes) == 6
    points(ax, hollow) = sum(
        length(p[1][])
        for p in ax.scene.plots
        if p isa Scatter &&
            (Makie.to_color(p.color[]) == Makie.to_color(:transparent)) == hollow;
        init = 0)
    rows = filter(r -> r.state === :catalogue && r.h == 0.5, records)
    drawn = count(r -> !(r.kind in (:moving, :reversible)), rows)
    # the axes with the calls have no free knots, those with the time have
    @test sort([points(ax, false) for ax in axes]) == [fill(drawn - 3, 3); fill(drawn, 3)]
    @test all(ax -> points(ax, true) == 12, axes)
    # the legend has the kinds that are drawn: the pendulum has no row at √K, and the networks have
    # no finite error
    labels(fig) = [entry.label[] for x in fig.content if x isa Legend
                   for (_, entries) in x.entrygroups[] for entry in entries]
    @test labels(fig) ==
          ["polynomial", "frozen", "fitted", "moving", "uniform", "freeknot", "gauss"]
    @test isempty(labels(feature_study_figure(
        map(r -> merge(r, (; error = Inf)), records), :pendulum)))
    @test_throws r"^ArgumentError: no catalogue records" feature_study_figure(
        records, :nonexistent_problem)
    mktempdir() do dir
        paths = plot_feature_study(records; results_dir = dir)
        @test all(isfile, paths) && length(readdir(dir)) == 2
    end
end

end # module
