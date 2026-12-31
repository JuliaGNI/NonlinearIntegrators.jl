# The step with three dictionaries of trial functions of `scripts/ode_features.jl`, and the problems
# and diagnostics it uses. Loaded into a module of its own, so that the globals of the scripts do not
# land in `Main` beside the rest of the suite.
module ODEFeaturesTests

using Test
using NonlinearIntegrators
using GeometricIntegrators

for file in ("ode_benchmark_problems.jl", "solver_outcome.jl", "ode_benchmark_diagnostics.jl",
    "ode_features.jl")
    include(joinpath(@__DIR__, "..", "..", "scripts", file))
end
include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))

const CATALOG = build_ode_problem_catalog()[1]
const PENDULUM, KEPLER = CATALOG[:pendulum], CATALOG[:kepler_e07]
const SPRING, PHASE = CATALOG[:spring_pendulum], CATALOG[:perturbed_pendulum_phase]
const PHASE_LAGRANGIAN = GeometricProblems.PerturbedPendulumTimeDependent.lagrangian

function problem(spec, h, n, ::Type{T} = Float64) where {T}
    spec.build_lode(T.(spec.q0), T.(spec.p0); timespan = (zero(T), T(n * h)), timestep = T(h))
end
run_steps(spec, h, n, m, T = Float64) = integrate(problem(spec, h, n, T), m)
states(sol) = [vcat(sol.q[n], sol.p[n]) for n in eachindex(sol.t)]
largest(a, b) = maximum(abs, a .- b)
difference(a, b) = maximum(largest.(states(a), states(b)))

function one_step(spec, h, m, ::Type{T} = Float64; start = nothing) where {T}
    pr = problem(spec, h, 1, T)
    fs = functions(pr)
    data = StepData(fs.ϑ, fs.f, parameters(pr), zero(T), T(h), T.(spec.q0), T.(spec.p0))
    step = feature_step(FeatureStepper{T}(m, spec.D), data, initialguess(pr).v; start)
    return step, data, pr
end

# The discrete action h Σⱼ bⱼ L(t + cⱼh, q(cⱼ), q̇(cⱼ)) with the curve written out: the polynomial
# τ(1 - τ)(θ₁ + θ₂z) and the features, of one or two degrees of freedom.
function gap(θ, w, b, σ, τ)
    τ * (1 - τ) *
    (θ[1] + θ[2] * (2τ - 1) +
     sum(θ[2 + i] * σ(w[i] * (2τ - 1) + b[i]) for i in eachindex(w)))
end

function gradient_of_action(step, data, l, σ)
    D, (w, b), rule = length(step.q), step_features(step), step.stepper.step
    S = size(w, 1)
    τs = range(0.02, 0.98; length = 40)
    curve = [step_curve(step, data, τ)[1] for τ in τs]
    θ = zeros(2 + S, D)
    for k in 1:D
        y = [curve[i][k] - (1 - τ) * data.q[k] - τ * step.q[k] for (i, τ) in enumerate(τs)]
        A = [gap([j == i for j in 1:(2 + S)], w[:, k], b[:, k], σ, τ)
             for τ in τs, i in 1:(2 + S)]
        θ[:, k] = pinv(A; rtol = 1e-13) * y
        @test A * θ[:, k]≈y atol=1e-11
    end
    function S_of(x)
        q₀, q₁ = x[1:D], x[(D + 1):(2D)]
        Θ, W, B = (reshape(x[r], :, D) for r in (
            (2D + 1):(2D + length(θ)), (2D + length(θ)) .+ (1:(S * D)),
            (2D + length(θ) + S * D) .+ (1:(S * D))))
        sum(zip(rule.τ, rule.w)) do (τ, β)
            q(τ) = [(1 - τ) * q₀[k] + τ * q₁[k] + gap(Θ[:, k], W[:, k], B[:, k], σ, τ)
                    for k in 1:D]
            data.h * β *
            l(data.t + τ * data.h, q(τ), ForwardDiff.derivative(q, τ) ./ data.h, data.params)
        end
    end
    g = ForwardDiff.gradient(S_of, vcat(data.q, step.q, vec(θ), vec(w), vec(b)))
    return (;
        start = -g[1:D], stop = g[(D + 1):(2D)], linear = g[(2D + 1):(2D + length(θ))],
        inner = g[(2D + length(θ) + 1):end])
end

@testset "Gauss rules" begin
    function computed(order)
        rule = QuadratureRules.GaussLegendreQuadrature(Float64, order)
        return QuadratureRules.nodes(rule), QuadratureRules.weights(rule)
    end
    at(f, bits) = setprecision(f, BigFloat, bits)
    forget_rules!() = @lock GAUSS_RULES empty!(GAUSS_RULES[])
    # the precision of `BigFloat` changes the weights, so a rule of another precision is another rule
    @test at(() -> computed(79), 128) != at(() -> computed(79), 256)
    for bits in (256, 128, 256), order in (8, 79)

        at(bits) do
            @test gauss_rule(order) == computed(order)
            # the second request gives the arrays of the first
            @test gauss_rule(order) === gauss_rule(order)
            @test composite_rule((), 1, order).w == computed(order)[2]
        end
    end
    # a stored rule gives the numbers of a new one, in each element type
    for T in (Float32, Float64, BigFloat), bits in (256, 128)

        at(bits) do
            gauss_rule(40)
            stored = fine_rule(T; order = 40)
            forget_rules!()
            @test fine_rule(T; order = 40) == stored
        end
    end
    # a composite rule holds arrays of its own
    unit = composite_rule((), 1, 8)
    unit.τ .= 0
    unit.w .= 0
    @test gauss_rule(8) == computed(8)
    # tasks that ask at the same time, each with its own precision
    forget_rules!()
    requests = [(order, bits) for _ in 1:8 for order in (5, 6, 7, 79)
                for bits in (128, 256)]
    tasks = [Threads.@spawn(at(() -> gauss_rule(order), bits))
             for (order, bits) in requests]
    @test all(zip(requests, tasks)) do ((order, bits), task)
        fetch(task) == at(() -> computed(order), bits)
    end
    @test @lock(GAUSS_RULES, length(GAUSS_RULES[])) == 8
    # a stored rule is not computed again
    @test min_allocated(computed, 79) > 1_000_000
    @test min_allocated(composite_rule, (), 1, 79) < 100_000
end

@testset "trial functions" begin
    # the φⱼ are orthonormal in ∫₀¹ φ′ψ′ dτ: 90 nodes are exact for each polynomial degree, and
    # between the kinks for relu3
    function gram_defect(m)
        space = TrialSpace(m, 1)
        kinks = m.activation.name === :relu3 ? (1 .- vec(space.b ./ space.w)) ./ 2 : ()
        rule = composite_rule(kinks, 1, 90)
        dΦ = only(Tables{Float64}(space, rule.τ, rule.w).dΦ)
        return maximum(abs, dΦ' * (rule.w .* dΦ) - I)
    end
    for N in (12, 24, 79)
        @test gram_defect(polynomial_galerkin(N; nodes = 80)) < 1e-12
    end
    # eight kinks at a distance of 0.00125
    close = frozen_galerkin(:relu3, ones(8, 1), reshape(-0.3 .- 0.0025 .* (1:8), 8, 1))
    @test gram_defect(close) < 1e-12
    @test length(one_step(PENDULUM, 0.5, close)[1].x) == unknowns(close) == 11
    for T in (Float64, Float32), (spec, h) in ((PENDULUM, 0.5), (KEPLER, 0.1)),
        N in (24, 36, 48, 72, 79)
        m = polynomial_galerkin(N; nodes = min(80, max(32, N + 8)))
        step, _, _ = one_step(spec, h, m, T)
        @test step.converged && step.residual < 8 * eps(T)
        @test length(step.x) == N * spec.D
    end
    @test total(FeatureStepper{Float64}(fitted_galerkin(:tanh, 24), 1).start.space) == 75
    # the polynomial start of 26 features has the degree 81
    @test_throws r"^ArgumentError: 80 nodes for 81 unknowns" run_steps(
        PENDULUM, 0.5, 1, fitted_galerkin(:tanh, 26))
end

@testset "inference" begin
    pr = problem(PENDULUM, 0.5, 1)
    fs = functions(pr)
    data = StepData(fs.ϑ, fs.f, parameters(pr), 0.0, 0.5, PENDULUM.q0, PENDULUM.p0)
    for m in (polynomial_galerkin(3), moving_galerkin(:tanh, 1))
        s = FeatureStepper{Float64}(m, 1)
        @test (@inferred solve_step(s, data, zeros(total(s.space)))) isa NamedTuple
    end
    @test (@inferred composite_rule((), 2, 3)) isa NamedTuple
    @test (@inferred fine_rule(Float32)) isa NamedTuple
    @test (@inferred dual_residual(pr, 0.0, 0.5, zeros(1, 64), zeros(1, 64))) isa NamedTuple
    # a whole step: the type of a method does not hold its kind, so a step with a fit infers as the
    # union of the records of a fitted and of a moving dictionary, which `@inferred` refuses
    concrete(R) = R isa Union ? concrete(R.a) && concrete(R.b) : isconcretetype(R)
    for T in (Float64, Float32), (spec, h) in ((PENDULUM, 0.5), (KEPLER, 0.1)),
        m in (polynomial_galerkin(3), frozen_galerkin(:tanh, 1), fitted_galerkin(:tanh, 1),
            fitted_galerkin(:sin, 2), moving_galerkin(:tanh, 1), moving_galerkin(:sin, 2))
        step, data, pr = one_step(spec, h, m, T)
        arguments = (FeatureStepper{T}(m, spec.D), data, initialguess(pr).v)
        R = only(Base.return_types(feature_step, typeof.(arguments)))
        @test concrete(R)
        @test step isa R
    end
end

@testset "discrete action" begin
    # away from a solution, the equations of the slopes and biases are those of the action: the
    # residual of a step after one iteration is their largest, relative to momentum × length
    step, data, _ = one_step(KEPLER, 0.1, moving_galerkin(:sin, 2; max_iterations = 1))
    g = gradient_of_action(step, data, _kepler_l, sin)
    unit = repeat([sqrt(3), sqrt(5), 1, 1], 2)
    largest_equation = max(largest(g.start, data.p), maximum(abs, unit .* g.linear),
        maximum(abs, g.inner) / step.length) / step.momentum
    @test step.status === :maxiters
    @test step.residual≈largest_equation rtol=1e-3
    for (spec, h, l, σ, m) in (
        (PHASE, 1.0, PHASE_LAGRANGIAN, sin, frozen_galerkin(:sin, 2)),
        (PHASE, 1.0, PHASE_LAGRANGIAN, z -> max(z, 0)^3, frozen_galerkin(:relu3, 2)),
        (KEPLER, 0.1, _kepler_l, tanh, frozen_galerkin(:tanh, 3)),
        (PENDULUM, 0.5, _pendulum_l, tanh, moving_galerkin(:tanh, 2)),
        (KEPLER, 0.1, _kepler_l, sin, moving_galerkin(:sin, 2)))
        step, data, _ = one_step(spec, h, m)
        g = gradient_of_action(step, data, l, σ)
        # frozen slopes are no unknowns, so their equation does not hold
        @test (maximum(abs, g.inner) < 1e-11) == (m.kind === :moving)
        @test maximum(abs, g.linear) < 1e-11
        @test g.start≈data.p atol=1e-12
        @test g.stop≈step.p atol=1e-12
        @test step.converged
    end
    # the scales of the equations at the nodes of the step: |p₀|, |∂L/∂q̇| and |h ∂L/∂q| are each the
    # largest once. The displacement of the spring pendulum is that of its first coordinate
    for (largest_term, spec, h, m) in (
        (1, with_initial_state(PENDULUM, [-0.5], [1.0]), 0.1, polynomial_galerkin(3)),
        (2, with_initial_state(PENDULUM, [0.5], [1.0]), 0.1, moving_galerkin(:tanh, 1)),
        (3, SPRING, 0.1, polynomial_galerkin(6)))
        step, data, _ = one_step(spec, h, m)
        P, F = zeros(spec.D), zeros(spec.D)
        terms, len = [maximum(abs, data.p), 0.0, 0.0], 0.0
        for τ in step.stepper.step.τ
            q, v = step_curve(step, data, τ)
            data.ϑ(P, data.t + τ * h, q, v, data.params)
            data.f(F, data.t + τ * h, q, v, data.params)
            terms[2:3] .= max.(terms[2:3], (maximum(abs, P), h * maximum(abs, F)))
            len = max(len, largest(q, data.q))
        end
        @test argmax(terms) == largest_term
        @test step.momentum≈maximum(terms) rtol=1e-12
        @test step.length≈len rtol=1e-12
    end
end

@testset "polynomial row" begin
    for (spec, h) in ((PENDULUM, 0.5), (KEPLER, 0.1)), r in (2, 5)

        a, steps = run_steps(spec, h, 5, polynomial_galerkin(r + 1; nodes = r + 9))
        b = _unpack_sol(integrate(problem(spec, h, 5),
            TemporalELM(
                GaussLegendreQuadrature(Float64, r + 9); features = :chebykan, nfeatures = r)))
        @test all(s -> s.converged, steps)
        @test difference(a, b) < 1e-12
    end
    sol, _ = run_steps(KEPLER, 0.1, 10, polynomial_galerkin(10))
    qs, _ = KEPLER.exact_solution(collect(sol.t), KEPLER.q0, KEPLER.p0)
    @test maximum(n -> largest(sol.q[n], qs[n + 1]), 0:10) < 1e-12
    # degree 3 has the order 2 × 3
    s = CATALOG[:harmonic_oscillator]
    e = map((4, 8)) do n
        sol, _ = run_steps(s, 2 / n, n, polynomial_galerkin(3))
        qs, _ = s.exact_solution([0.0, 2.0], s.q0, s.p0)
        abs(sol.q[end][1] - qs[2][1])
    end
    @test log2(e[1] / e[2])≈6 atol=0.2
end

function defect(spec, h, m)
    outcomes = Any[]
    d = symplecticity_defect(canonical_step_map(spec, () -> m, h; outcomes), spec.q0, spec.p0)
    @test all(o -> o.retcode == "Success", outcomes)
    return d.defect
end

@testset "symplectic" begin
    # the difference quotient of step 1e-6 leaves 1e-9
    @test defect(PENDULUM, 0.5, polynomial_galerkin(3)) < 1e-7
    @test defect(PENDULUM, 0.5, frozen_galerkin(:tanh, 3)) < 1e-7
    @test defect(PHASE, 1.0, frozen_galerkin(:tanh, 3)) < 1e-7
    @test defect(PENDULUM, 0.5, moving_galerkin(:tanh, 2)) < 1e-7
    @test defect(KEPLER, 0.1, moving_galerkin(:sin, 3)) < 1e-7
    # the control: features fitted to each step depend on its initial state. Its defect is 1.9e-4 on
    # the spring pendulum and 1.1e-3 on Kepler's problem
    @test defect(SPRING, 0.15, fitted_galerkin(:tanh, 1)) > 1e-4
    @test defect(KEPLER, 0.4, fitted_galerkin(:tanh, 1)) > 1e-4
end

@testset "start of the fit" begin
    step, _, _ = one_step(SPRING, 0.15, moving_galerkin(:tanh, 2))
    poly, data, _ = one_step(SPRING, 0.15, polynomial_galerkin(9))
    @test step.start_status === :converged
    @test step.start_q≈poly.q atol=8 * eps()
    fits = [one_step(SPRING, 0.15, fitted_galerkin(:tanh, 2; starts = n))[1] for n in 1:4]
    errors = [s.fit_error for s in fits]
    @test issorted(errors; rev = true)
    @test errors[4] < errors[1] / 2
    @test step.fit_error≈errors[4] rtol=1e-6
    @test all(s -> maximum(abs, vcat(step_features(s)...)) <= 100, fits)
    # the error is that of the least-squares fit of the velocity with the features of the control
    fine = fine_rule(Float64)
    w, b = step_features(fits[4])
    left = map(1:2) do k
        v = [0.15 * step_curve(poly, data, τ)[2][k] for τ in fine.τ] .-
            (poly.q[k] - data.q[k])
        A = [ForwardDiff.derivative(
                 x -> gap([j == i for j in 1:4], w[:, k], b[:, k], tanh, x), τ)
             for τ in fine.τ, i in 1:4]
        A, v = sqrt.(fine.w) .* A, sqrt.(fine.w) .* v
        sum(abs2, v - A * (pinv(A; rtol = 1e-12) * v))
    end
    @test errors[4]≈sqrt(sum(left)) rtol=1e-2
    # the momentum of the start is that of its curve, which is the chord of a linear dictionary
    pendulum = with_initial_state(PENDULUM, [0.5], [0.3])
    chord, _, _ = one_step(pendulum, 0.5, polynomial_galerkin(3))
    @test chord.start_status === :chord && isnan(chord.fit_error)
    @test chord.start_q ≈ [0.65]
    # p₁ = p₀ + h ∫ τ sin(0.5 + 0.15 τ) dτ
    ∫ = -cos(0.65) / 0.15 + (sin(0.65) - sin(0.5)) / 0.15^2
    @test chord.start_p≈[0.3 + 0.5 * ∫] atol=1e-13
    # the fit of a curve at rest keeps its first start: the draw of the seed 1000 × 3 + 1, times 2
    kept = best_approximation(fitted_galerkin(:tanh, 2; seed = 3), zeros(1, 64))
    @test (kept.w, kept.b) == 2 .* draw_features(2, 1, 3001)
    # start i multiplies its draw by i mod 4 + 1: on a curve made of those features, start i wins
    for (i, factor) in ((2, 3), (3, 4), (4, 1))
        w, b = factor .* draw_features(4, 1, 3000 + i)
        A, _, _ = feature_velocities(FEATURE_ACTIVATIONS.sin, w[:, 1], b[:, 1], fine.τ)
        own = best_approximation(
            fitted_galerkin(:sin, 4; seed = 3), permutedims(A * [1.0, -0.7, 0.4, 0.9]))
        @test own.w≈w atol=1e-6
        @test own.b≈b atol=1e-6
    end
    # a jump of the velocity asks for a slope above 100
    B = zeros(64, 0)
    target = feature_velocities(FEATURE_ACTIVATIONS.tanh, [400.0], [40.0], fine.τ)[1][:, 1]
    steep = fit_features(
        FEATURE_ACTIVATIONS.tanh, B, ones(64), fine.τ, target, [90.0], [9.0])
    @test 90 < only(steep.w) <= 100
    # the polynomial step before the fit, with its nodes, tolerance and iterations
    first_step(m) = FeatureStepper{Float64}(m, 1).start
    s = first_step(moving_galerkin(:tanh, 1; nodes = 7, tolerance = 50, max_iterations = 9))
    @test (unknowns(s.method), length(s.step.τ)) == (6, 14)
    @test (s.method.tolerance, s.method.max_iterations) == (50, 9)
    s = first_step(fitted_galerkin(:tanh, 24))
    @test (unknowns(s.method), length(s.step.τ)) == (75, 80)
    # the start of a fitted step is the best curve of its space on the nodes of the fit
    s = FeatureStepper{Float64}(fitted_galerkin(:tanh, 7; starts = 1), 1)
    pr = problem(PENDULUM, 0.5, 1)
    fs = functions(pr)
    data = StepData(fs.ϑ, fs.f, parameters(pr), 0.0, 0.5, PENDULUM.q0, PENDULUM.p0)
    x = solve_step(s.start, data, chord_start(s.start, data, initialguess(pr).v)).x
    fitted, x₀, fit_error = fitted_start(s, s.start, x)
    left = s.start.fine.dΦ[1] * x[2:end] - fitted.fine.dΦ[1] * x₀[2:end]
    @test sqrt(sum(fitted.fine.w .* left .^ 2)) <= 2 * fit_error
    # a given start at the solution needs no iteration
    given, _, _ = one_step(pendulum, 0.5, polynomial_galerkin(3); start = chord.x)
    @test given.start_status === :given && given.iterations == 0 && given.q == chord.q
    @test_throws r"^DimensionMismatch: the start has 2 unknowns" one_step(
        PENDULUM, 0.5, polynomial_galerkin(3); start = [0.0, 0.0])
    @test_throws r"^ArgumentError: a fitted dictionary takes no start" one_step(
        PENDULUM, 0.5, fitted_galerkin(:tanh, 1); start = zeros(3))
end

@testset "draws" begin
    w, b = draw_features(3, 2, 7)
    rng = Xoshiro(7)
    for k in 1:2
        we = [(-1)^(i + 1) * (0.6 + 2.6 * rand(rng)) for i in 1:3]
        @test w[:, k] ≈ we
        @test b[:, k] ≈ [-we[i] * (2 * rand(rng) - 1) for i in 1:3]
    end
    m = frozen_galerkin(:tanh, 3; seed = 7)
    @test step_features(one_step(PENDULUM, 0.5, m, Float32)[1])[1] ==
          draw_features(3, 1, 7)[1]
    moving(seed) = run_steps(KEPLER, 0.1, 2, moving_galerkin(:sin, 2; seed))[1]
    @test states(moving(2)) == states(moving(2))
    fit(seed) = step_features(one_step(
        SPRING, 0.15, fitted_galerkin(:tanh, 1; seed, starts = 1))[1])
    @test fit(1) == fit(1) != fit(2)
    @test run_steps(PENDULUM, 0.5, 1, m)[1].q[1] !=
          run_steps(PENDULUM, 0.5, 1, frozen_galerkin(:tanh, 3; seed = 8))[1].q[1]
end

@testset "counts and refusals" begin
    for S in 1:3, (spec, h) in ((PENDULUM, 0.5), (KEPLER, 0.1)),
        m in (polynomial_galerkin(3 + 3S), frozen_galerkin(:tanh, 3S), moving_galerkin(:tanh, S))
        @test unknowns(m) == 3 + 3S
        step, _, _ = one_step(spec, h, m)
        @test length(step.x) == (3 + 3S) * spec.D
        @test length(step.stepper.step.τ) == 32
    end
    @test unknowns(frozen_galerkin(:sin, ones(2, 2), [0.0 0.0; 1.0 1.0]; degree = 4)) == 6
    @test unknowns(fitted_galerkin(:tanh, 2)) == 5
    nodes_of(m, D = 1) = length(FeatureStepper{Float64}(m, D).step.τ)
    @test nodes_of.((
        polynomial_galerkin(24), polynomial_galerkin(25), polynomial_galerkin(30),
        polynomial_galerkin(6; nodes = 7), polynomial_galerkin(6; nodes = 80))) ==
          (32, 33, 38, 7, 80)
    # the kinks of relu3: 0.25, once more 1e-10 after it, one on the edge 0, one 1e-10 before the
    # edge 1, and none for the slope 0
    w, b = [1.0; 1.0; 1.0; 1.0; 0.0;;], [0.5; 0.5 - 2e-10; 1.0; -1 + 2e-10; 0.3;;]
    @test nodes_of(frozen_galerkin(:relu3, w, b)) == 2 * 16
    @test nodes_of(frozen_galerkin(:relu3, w, b; nodes = 12)) == 2 * 8
    @test nodes_of(frozen_galerkin(:relu3, -ones(1, 2), [0.0 0.5]), 2) == 3 * 11

    @test_throws r"^ArgumentError: 6 nodes for 6 unknowns" polynomial_galerkin(6; nodes = 6)
    @test_throws r"^ArgumentError: 81 nodes: .* at most 80" polynomial_galerkin(6; nodes = 81)
    @test_throws r"^ArgumentError: the polynomial degree" polynomial_galerkin(0)
    @test_throws r"^ArgumentError: the number of features is negative" frozen_galerkin(:tanh, -1)
    @test_throws r"^ArgumentError: max_iterations" polynomial_galerkin(3; max_iterations = 0)
    for galerkin in (moving_galerkin, fitted_galerkin)
        @test_throws r"^ArgumentError: a fit needs at least 1 feature" galerkin(:tanh, 0)
        @test_throws r"^ArgumentError: a fit needs at least 1 start" galerkin(:tanh, 1; starts = 0)
        @test_throws r"^ArgumentError: relu3 .* `FreeKnotSpline`" galerkin(:relu3, 1)
        @test_throws r"^ArgumentError: the activation :gelu" galerkin(:gelu, 1)
    end
    @test_throws r"^ArgumentError: the activation :gelu" frozen_galerkin(:gelu, 1)
    for (w, b) in (([NaN;;], [0.0;;]), ([1.0;;], [Inf;;]), ([big"1e400";;], [0.0;;]))
        @test_throws r"^ArgumentError: w or b .* not finite" frozen_galerkin(:sin, w, b)
    end
    for (w, b) in ((ones(1, 1), ones(2, 1)), (zeros(0, 1), zeros(0, 1)))
        @test_throws r"^ArgumentError: w and b need one size" frozen_galerkin(:sin, w, b)
    end
    @test_throws r"^ArgumentError: the features have 1 columns for 2" run_steps(
        KEPLER, 0.1, 1, frozen_galerkin(:sin, ones(1, 1), ones(1, 1)))
    for tolerance in (0.0, -1.0, NaN, Inf)
        @test_throws r"^ArgumentError: the tolerance" polynomial_galerkin(3; tolerance)
    end
    # a tolerance that Float32 rounds to infinity or to zero
    for tolerance in (1e39, 1e-60)
        for m in (polynomial_galerkin(3; tolerance), moving_galerkin(:tanh, 1; tolerance))
            @test_throws r"^ArgumentError: the tolerance .* in Float32" run_steps(
                PENDULUM, 0.5, 1, m, Float32)
            @test only(run_steps(PENDULUM, 0.5, 1, m)[2]).converged == (tolerance > 1)
        end
    end
    # numbers of unknowns above typemax(Int)
    @test_throws r"^ArgumentError: .* at most 80" frozen_galerkin(:tanh, typemax(Int))
    @test_throws r"^ArgumentError: .* at most 80" moving_galerkin(:tanh, 2^62)
    m = polynomial_galerkin(3)
    pendulum(q, p, h) = PENDULUM.build_lode([q], [p]; timespan = (0.0, 1.0), timestep = h)
    @test_throws r"^ArgumentError: the initial data" integrate(pendulum(NaN, 0.0, 0.5), m)
    @test_throws r"^ArgumentError: the initial data" integrate(pendulum(1.0, Inf, 0.5), m)
    for h in (NaN, Inf, 0.0)
        @test_throws r"^ArgumentError: the time step" integrate(pendulum(1.0, 0.0, h), m)
    end
    # a step that Float32 rounds to zero
    @test_throws r"^ArgumentError: the time step" integrate(
        PENDULUM.build_lode([1.0f0], [0.0f0]; timespan = (0.0, 1e-60), timestep = 1e-60), m)
    for x in (big(1.0), Float16(1), 1)
        @test_throws r"^ArgumentError: the step runs in Float32 or Float64" integrate(
            pendulum(x, zero(x), 0.5), m)
    end
    for (panels, order) in ((0, 8), (1, 0), (1, 91))
        @test_throws r"^ArgumentError: a composite rule needs" composite_rule((), panels, order)
    end
    @test sum(composite_rule((), 1, 90).w) ≈ 1
end

@testset "reversed step" begin
    for (spec, h) in ((KEPLER, 0.1), (PHASE, 0.5))
        a, _ = run_steps(spec, h, 4, polynomial_galerkin(6))
        b, steps = integrate(
            spec.build_lode(a.q[end], a.p[end]; timespan = (4h, 0.0), timestep = -h),
            polynomial_galerkin(6))
        @test length(steps) == 4 && all(s -> s.converged, steps)
        @test largest(vcat(b.q[end], b.p[end]), vcat(spec.q0, spec.p0)) < 1e-12
    end
end

# Kepler's problem with a mass, in units of length α, time β and mass M
function scaled_kepler(T, α, β, M)
    μ = T(α)^2 / T(β) * (T(α) / T(β))
    function f(F, t, q, v, params)
        r = hypot(q[1], q[2])
        F .= -(T(M) * (μ / r)) .* (q ./ r) ./ r
        nothing
    end
    LODEProblem((p, t, q, v, params) -> (p .= T(M) .* v; nothing), f,
        (Ω, t, q, v, params) -> nothing, (t, q, v, params) -> zero(eltype(q)),
        (zero(T), T(1 // 5) * T(β)), T(1 // 10) * T(β),
        T.(KEPLER.q0) .* T(α), T.(KEPLER.p0) .* T(M) .* (T(α) / T(β));
        v̄ = (v, t, q, p, params) -> (v .= p ./ T(M); nothing), f̄ = f)
end

@testset "units" begin
    # factors that are no powers of 2; the bounds leave room for the round-off of the scaled data
    for (T, scales, bound) in (
        (Float64,
        ((1.3e-8, 1.0, 1.0), (1.0, 7.1e8, 1.0),
            (1.0, 1.0, 2.9e-8), (3.0e40, 7.0e30, 3.0e-60)),
        1e-10),
        (Float32, ((1.3e-3, 1.0, 1.0), (1.0, 1.0, 2.9e8), (1.0, 1.0, 2.9e-8)), 1e-5))
        for m in (polynomial_galerkin(6), moving_galerkin(:sin, 2))
            base, _ = integrate(scaled_kepler(T, 1, 1, 1), m)
            for (α, β, M) in scales
                sol, steps = integrate(scaled_kepler(T, α, β, M), m)
                @test all(s -> s.converged, steps)
                @test sol.q[2] ./ T(α)≈base.q[2] atol=bound
            end
        end
    end
    # momentum × length below floatmin / eps: the equations of the slopes lose their digits
    small = scaled_kepler(Float32, 1.3e-10, 1.0, 1.0e-14)
    @test all(s -> s.converged, integrate(small, polynomial_galerkin(6))[2])
    @test only(integrate(small, moving_galerkin(:sin, 2))[2]).status === :nonfinite
    # and above floatmax × eps
    large = scaled_kepler(Float32, 1.3e10, 1.0, 1.0e14)
    @test all(s -> s.converged, integrate(large, polynomial_galerkin(6))[2])
    @test only(integrate(large, moving_galerkin(:sin, 2))[2]).status === :nonfinite
    rest = with_initial_state(PHASE, [0.0], [0.0])
    for m in (polynomial_galerkin(3), moving_galerkin(:tanh, 2))
        step, _, _ = one_step(rest, 0.5, m)
        @test step.converged && iszero(step.q) && iszero(step.p)
    end
end

# The spring pendulum without its spring: a free fall, whose curve is a polynomial of degree 2
const FALL = ODEProblemSpec(
    :fall, "", :stress, 2, 1.0, 0.5, [0.5], 0.01, [1.05, 0.0], [0.3, 0.2],
    (q0, p0; timespan, timestep) -> GeometricProblems.SpringPendulum.lodeproblem(
        q0, p0; timespan, timestep,
        parameters = map(eltype(q0), (m = 1, l = 1, g = 1, K = 0))),
    SPRING.hamiltonian, nothing, "")

@testset "solver" begin
    # equations in the unknowns alone, with the momentum 1 and the length l
    function solve(F, x; max_iterations = 1, inner = falses(length(x)), l = 1.0)
        equations(x) = (;
            F = F(x), p = zero(x), momentum = one(eltype(x)), length = convert(eltype(x), l))
        r = solve_equations(equations, inner, x; tolerance = eps(), max_iterations)
        return r.status, r.x
    end
    # an unknown of the size l and a slope of the size 1: the scaled Jacobian is the identity
    status, x = solve(x -> [x[1] / 1e-14 - 1, 1e-14 * (x[2] - 1)], [0.0, 0.0];
        inner = [false, true], l = 1e-14)
    @test status === :converged && x ≈ [1e-14, 1]
    # singular values are cut below eps^(7/10) = 1.1e-11 of the largest
    status, x = solve(x -> [x[1], 3e-11 * (x[2] - 1)], [1.0, 0.0])
    @test status === :converged && x ≈ [0, 1]
    status, x = solve(x -> [x[1], 3e-12 * (x[2] - 1)], [1.0, 0.0])
    @test status === :maxiters && x ≈ [0, 0]
    # 12 trials, each with half the step: the last has α = 2⁻¹¹
    wall(α) = x -> abs(x[1] - 1) <= α ? copy(x) : fill(convert(eltype(x), NaN), 1)
    @test solve(wall(2.0^-11), [1.0]) == (:maxiters, [1 - 2.0^-11])
    @test solve(wall(2.0^-12), [1.0]) == (:stalled, [1.0])
    # a trial is taken when the norm falls by more than α / 10⁴
    slow(κ) = x -> x[1] >= 1 ? copy(x) : [1 - κ * (1 - x[1])]
    @test solve(slow(2e-4), [1.0]) == (:maxiters, [0.0])
    @test solve(slow(5e-5), [1.0]) == (:stalled, [1.0])
end

@testset "singular directions" begin
    # the curve is in the space of the polynomial, so every output weight is zero
    for T in (Float64, Float32), S in 1:2

        step, _, _ = one_step(FALL, 0.5, moving_galerkin(:tanh, S), T)
        # round-off decides whether a step from fitted features converges, except for one in Float32
        allowed = T === Float32 && S == 1 ? (:converged,) :
                  (:converged, :stalled, :maxiters)
        @test (T, S, step.status) in [(T, S, status) for status in allowed]
        @test largest(step.q, [1.2, -0.025]) <=
              (step.converged ? 64 * eps(T) : step.residual)
        # from output weights of zero, the columns of the slopes and biases are zero
        w, b = draw_features(S, 1, 1)
        start = repeat(vcat(zeros(3 + S), vec(w), vec(b)), 2)
        step, _, _ = one_step(FALL, 0.5, moving_galerkin(:tanh, S), T; start)
        @test step.converged && step.iterations >= 1
        @test largest(step.q, [1.2, -0.025]) < 64 * eps(T)
    end
    # two equal features act as one, in every iteration
    x = copy(one_step(PENDULUM, 0.5, moving_galerkin(:tanh, 2))[1].x)
    x[4:5] .= (x[4] + 0.01) / 2
    x[7], x[9] = x[6], x[8]
    step, _, _ = one_step(PENDULUM, 0.5, moving_galerkin(:tanh, 2; max_iterations = 5); start = x)
    w, _ = step_features(step)
    @test step.iterations >= 1 && all(isfinite, step.x)
    @test w[1]≈w[2] atol=1e-6
    a, _, _ = one_step(PENDULUM, 0.5, frozen_galerkin(:tanh, [1.3; 1.3;;], [0.2; 0.2;;]))
    b, _, _ = one_step(PENDULUM, 0.5, frozen_galerkin(:tanh, [1.3;;], [0.2;;]))
    @test length(a.x) == length(b.x) == 4
    @test a.q≈b.q atol=1e-11
end

@testset "failed steps" begin
    sol, steps = run_steps(PENDULUM, 2.0, 4, moving_galerkin(:tanh, 1; max_iterations = 2))
    @test all(s -> s.status === :maxiters && !s.converged && s.residual > 32 * eps(), steps)
    @test length(steps) == 4 && all(n -> all(isfinite, sol.q[n]), 0:4)
    outcome = solver_outcome(sol)
    @test outcome.retcode == "MaxIters" && outcome.n_failed == 4
    @test outcome.max_residual ≈ maximum(s -> s.residual * s.momentum, steps)
    # moving steps that stop far above the default tolerance: with the initial data and the start of
    # the solve moved by up to 64 ulp, 21 of 21 stop at a residual above 3e4 eps
    for (spec, h, S, T) in ((SPRING, 0.3, 1, Float64), (SPRING, 0.3, 1, Float32),
        (KEPLER, 0.4, 2, Float64))
        sol, steps = run_steps(spec, h, 1, moving_galerkin(:tanh, S), T)
        step = only(steps)
        @test step.status in (:stalled, :maxiters) && !step.converged
        @test step.residual > 32 * eps(T)
        outcome = solver_outcome(sol)
        @test outcome.retcode in ("Stalled", "MaxIters") && outcome.n_failed == 1
    end
    # a tolerance below the floor of the residual
    sol, steps = run_steps(KEPLER, 0.1, 4, polynomial_galerkin(6; tolerance = 1e-3))
    @test all(s -> s.status === :stalled && s.residual < 32 * eps(), steps)
    @test solver_outcome(sol).retcode == "Stalled"
    # the first of two failures gives the code of the run
    record(status, iterations, residual) = (;
        status, converged = status === :converged, iterations, residual, momentum = 2.0)
    write_outcome!(sol,
        [
            record(:converged, 1, 1e-16), record(:stalled, 2, 3e-13), record(:maxiters, 4, 2e-13)],
        false)
    @test solver_outcome(sol) == (; retcode = "Stalled", n_failed = 2, max_residual = 6e-13)
    @test (
        sol.stats.naccept, sol.stats.nnonliniter, sol.stats.nmaxiters, sol.stats.nstalled,
        sol.stats.nnonfinite) == (3, 7, 1, 1, 0)
    good, steps = run_steps(PENDULUM, 0.5, 4, polynomial_galerkin(3))
    @test all(s -> s.converged && s.residual <= 32 * eps(), steps)
    @test solver_outcome(good).retcode == "Success" && solver_outcome(good).n_failed == 0
    # a force that is NaN after t = 1
    f(F, t, q, v, params) = (F[1] = t > 1 ? eltype(F)(NaN) : sin(q[1]); nothing)
    pr = LODEProblem(
        _pendulum_ϑ!, f, _pendulum_ω!, _pendulum_l, (0.0, 3.0), 0.5, PENDULUM.q0,
        PENDULUM.p0; v̄ = _pendulum_v̄!, f̄ = f, parameters = (m = 1.0, l = 1.0, g = 1.0))
    for m in (polynomial_galerkin(3), moving_galerkin(:tanh, 1))
        sol, steps = integrate(pr, m)
        @test length(steps) == 3 && last(steps).status === :nonfinite
        @test !last(steps).converged && !last(steps).resolved
        # its record holds no unknowns and no state, and not the last iterate
        @test isempty(last(steps).x) && all(isnan, vcat(last(steps).q, last(steps).p))
        @test solver_outcome(sol).retcode == "Unstable" && sol.stats.naccept == 2
        @test isfinite(sol.q[2][1]) &&
              all(n -> isnan(sol.q[n][1]) && isnan(sol.p[n][1]), 3:6)
    end
    # a force that is NaN at the last of the 14 nodes of the polynomial start, 0.993, and finite at
    # the 7 nodes of the moving step: the step ends with its start
    late(F, t, q, v, params) = (F[1] = t > 0.98 ? eltype(F)(NaN) : sin(q[1]); nothing)
    pr = LODEProblem(
        _pendulum_ϑ!, late, _pendulum_ω!, _pendulum_l, (0.0, 1.0), 1.0, [1.0], [0.3];
        v̄ = _pendulum_v̄!, f̄ = late, parameters = (m = 1.0, l = 1.0, g = 1.0))
    step = only(integrate(pr, moving_galerkin(:tanh, 1; nodes = 7))[2])
    @test step.status === step.start_status === :nonfinite
    @test only(integrate(pr, polynomial_galerkin(6; nodes = 7))[2]).converged
    # finite equations, and an end momentum above floatmax
    big_ = floatmax(Float64)
    push_(F, t, q, v, params) = (F[1] = 0.4 * big_; nothing)
    pr = LODEProblem(
        _pendulum_ϑ!, push_, _pendulum_ω!, _pendulum_l, (0.0, 2.0), 1.0, [0.0],
        [0.7 * big_]; v̄ = _pendulum_v̄!, f̄ = push_, parameters = (m = 1.0, l = 1.0, g = 1.0))
    sol, steps = integrate(pr, polynomial_galerkin(1))
    @test only(steps).status === :nonfinite && isnan(sol.p[1][1])
end

@testset "time" begin
    ref = compute_reference(PHASE, 0.0:1.0:5.0)
    for m in (polynomial_galerkin(9), frozen_galerkin(:tanh, 6))
        sol, _ = run_steps(PHASE, 1.0, 5, m)
        # an error of order 0.1 where the functions do not get the time of the node
        @test maximum(n -> largest(sol.q[n], ref.qs[n + 1]), 0:5) < 1e-6
    end
    # a moving step from each of ten states of the reference: round-off decides whether one of them
    # converges, and the converged ones are exact to round-off
    h, ref = 0.5, compute_reference(PHASE, 0.0:0.5:5.0)
    errors = map(1:10) do n
        t = (n - 1) * h
        pr = PHASE.build_lode(ref.qs[n], ref.ps[n]; timespan = (t, t + h), timestep = h)
        step = only(integrate(pr, moving_galerkin(:tanh, 3); diagnostics = false)[2])
        step.converged ? largest(step.q, ref.qs[n + 1]) : NaN
    end
    @test count(!isnan, errors) >= 5
    @test maximum(filter(!isnan, errors); init = 0.0) < 1e-10
end

@testset "precision" begin
    for (spec, h) in ((PENDULUM, 0.5), (KEPLER, 0.1)),
        m in (polynomial_galerkin(9), frozen_galerkin(:relu3, 3), moving_galerkin(:sin, 2))

        a, steps = run_steps(spec, h, 2, m, Float32)
        b, _ = run_steps(spec, h, 2, m)
        @test all(s -> s.converged, steps)
        @test eltype(a.q[2]) === eltype(steps[1].x) === typeof(steps[1].dual_residual) ===
              typeof(steps[1].residual) === Float32
        @test difference(a, b) < 100 * eps(Float32)
    end
end

@testset "dual residual" begin
    # q = τ³ under a constant force -G: w = 3τ²/h + Ghτ minus its mean
    h, G = 0.7, 0.4
    pr = LODEProblem((p, t, q, v, params) -> (p .= v; nothing),
        (f, t, q, v, params) -> (f .= -G; nothing), (Ω, t, q, v, params) -> nothing,
        (t, q, v, params) -> v[1]^2 / 2 - G * q[1], (0.0, h), h, [0.0], [0.0])
    a, b = 3 / h, G * h
    exact = sqrt(h * (a^2 * 4 / 45 + b^2 / 12 + a * b / 6))
    # the norm of ∂L/∂q̇ and ∫ ∂L/∂q dt together
    whole = sqrt(h * (a^2 / 5 + b^2 / 3))
    for T in (Float64, Float32), s in (1, -1)

        τ = fine_rule(T).τ
        r = dual_residual(
            pr, 0.0, s * h, permutedims(τ .^ 3), permutedims(3 .* τ .^ 2 ./ T(s * h)))
        @test r.dual≈exact rtol=8 * eps(T)
        @test r.relative≈exact / whole rtol=8 * eps(T)
        fall = dual_residual(pr, 0.0, s * h, permutedims(-G .* (τ .* h) .^ 2 ./ 2),
            permutedims(-G .* τ .* T(s * h)))
        @test fall.relative < 8 * eps(T)
    end
    broken = dual_residual(pr, 0.0, h, fill(NaN, 1, 64), fill(NaN, 1, 64))
    @test isnan(broken.dual) && isnan(broken.relative)
    broken = dual_residual(
        pr, 0.0, h, zeros(1, 64), [j == 9 ? Inf : 1.0 for _ in 1:1, j in 1:64])
    @test isnan(broken.dual) && isnan(broken.relative)
    @test_throws r"^DimensionMismatch: Q and V need 64" dual_residual(
        pr, 0.0, h, zeros(1, 5), zeros(1, 5))
    @test_throws r"^DimensionMismatch: Q and V need 64" dual_residual(
        pr, 0.0, h, zeros(1, 64), zeros(2, 64))
    # a free particle at rest has no momentum to compare with
    free = LODEProblem((p, t, q, v, params) -> (p .= v; nothing),
        (f, t, q, v, params) -> (f .= 0; nothing), (Ω, t, q, v, params) -> nothing,
        (t, q, v, params) -> v[1]^2 / 2, (0.0, h), h, [0.0], [0.0])
    @test dual_residual(free, 0.0, h, ones(1, 64), zeros(1, 64)) ==
          (; dual = 0.0, relative = 0.0)
    # along a nearly exact curve from t = 3, with the time of each node
    for T in (Float64, Float32), h in (0.5, -0.5)

        pr = PHASE.build_lode(T[0.5], T[0.2]; timespan = (T(3), T(3 + h)), timestep = T(h))
        step = only(integrate(pr, polynomial_galerkin(16))[2])
        @test step.converged && step.dual_relative < 100 * eps(T)
    end
    # the integrals of the powers below the order, also where the powers of the nodes lose their
    # digits in Float64
    for order in (8, 12, 36, 40)
        (; τ, primitive) = fine_rule(Float64; order)
        @test all(k -> largest(primitive * τ .^ k, τ .^ (k + 1) ./ (k + 1)) < 1e-13,
            0:(order - 1))
    end
end

@testset "resolved" begin
    @test step_diagnostics(one_step(KEPLER, 0.1, polynomial_galerkin(6))...).resolved
    # the kinks lie on the edges of the Gauss rules, and 32 nodes hold the drawn slopes
    kinks = step_diagnostics(one_step(PENDULUM, 0.5, frozen_galerkin(:relu3, 3))...)
    @test kinks.resolved && kinks.refined_residual < 1e-12
    @test step_diagnostics(one_step(PENDULUM, 0.125, frozen_galerkin(:tanh, 6))...).resolved
    # a share of 0.73, 0.35 and 0.06 of the dual residual, against the bound 0.1
    for (nodes, resolved) in ((14, false), (22, false), (24, true))
        s = step_diagnostics(one_step(PENDULUM, 0.125, frozen_galerkin(:tanh, 6; nodes))...)
        @test s.resolved == resolved == (s.refined_residual <= 0.1 * s.dual_relative)
    end
    k = sqrt(1000.0) * 0.6 / 2
    fast = frozen_galerkin(:sin, fill(k, 2, 2), repeat([0.0, π / 2], 1, 2); degree = 4)
    @test step_diagnostics(one_step(SPRING, 0.6, fast)...).resolved
    # a step at the round-off of both residuals is resolved, whatever their ratio
    exact = [step_diagnostics(one_step(FALL, h, polynomial_galerkin(3))...)
             for h in 0.1:0.1:1.0]
    @test all(s -> s.resolved && s.dual_relative < 8 * eps(), exact)
    @test any(s -> s.refined_residual > 0.1 * s.dual_relative, exact)
    # the rule of the diagnostics grows with the degree
    for T in (Float64, Float32), (spec, h) in ((PENDULUM, 0.5), (KEPLER, 0.1)),
        N in (16, 18, 24, 48, 72)
        s = step_diagnostics(one_step(spec, h, polynomial_galerkin(N), T)...)
        @test s.resolved && s.refined_residual < 32 * eps(T)
        @test s.dual_relative < 100 * eps(T)
    end
    # 8 panels with max(8, ⌈n/2⌉) nodes, n = 3 + 3S for moving and fitted features and their start
    diagnostic_nodes(s) = length(s.fine.τ)
    stepper(m) = FeatureStepper{Float64}(m, 1)
    @test diagnostic_nodes.(stepper.(polynomial_galerkin.((16, 17, 18, 19)))) ==
          (64, 72, 72, 80)
    @test diagnostic_nodes(stepper(frozen_galerkin(:tanh, 14))) == 72
    for m in (moving_galerkin(:tanh, 5), fitted_galerkin(:tanh, 5))
        s = stepper(m)
        @test diagnostic_nodes(s) == diagnostic_nodes(s.start) == 72
    end
end

@testset "coordinate errors" begin
    ref = [[1000 + sin(t), 0.01 * cos(t), 3.0] for t in 0:0.01:6.29]
    num = [[a + 0.1, b + 0.001, c] for (a, b, c) in ref]
    e = coordinate_errors(num, ref)
    @test e[1:2]≈[0.1, 0.1] rtol=1e-3
    @test isnan(e[3])
    # no amplitude, with an error
    @test isnan(only(coordinate_errors([[1.5], [1.5]], [[1.0], [1.0]])))
    @test coordinate_errors(num, ref, [2.0, 1.0, 1.0])≈[0.05, 0.001, 0.0] atol=1e-10
    num[3][2] = NaN
    @test coordinate_errors(num, ref)[2] == Inf
    @test coordinate_errors(num, ref)[1]≈0.1 rtol=1e-3
    @test_throws r"^DimensionMismatch: 3 states against" coordinate_errors(num[1:3], ref)
    @test_throws r"^DimensionMismatch: a state has not the 2" coordinate_errors(num, ref, ones(2))
    @test_throws r"^ArgumentError: an amplitude needs at least 1 state" coordinate_errors(
        empty(num), empty(ref))
    @test_throws r"^ArgumentError: an error needs at least 1 state" coordinate_errors(
        empty(num), empty(ref), ones(3))
    for x in (NaN, Inf)
        @test_throws r"^ArgumentError: the reference holds" coordinate_errors([[1.0]], [[x]], [1.0])
    end
    for a in (-1.0, NaN, Inf)
        @test_throws r"^ArgumentError: an amplitude is negative" coordinate_errors(
            [[1.0]], [[1.0]], [a])
    end
end

@testset "evaluations" begin
    _, steps = run_steps(CATALOG[:harmonic_oscillator], 0.5, 1, polynomial_galerkin(3))
    # 32 nodes; the start, one Jacobian of 3 columns and one trial
    @test steps[1].iterations == 1
    @test steps[1].evaluations == 3 * 32 && steps[1].partials == 3 * 32
    pr, counter = counted_problem(problem(KEPLER, 0.1, 2))
    @test states(integrate(pr, VPRKGauss(2))) ==
          states(integrate(problem(KEPLER, 0.1, 2), VPRKGauss(2)))
    @test counter.values > 0 && counter.partials > 0
    # the force and the initial guess share the counter
    pr, counter = counted_problem(problem(KEPLER, 0.1, 1))
    F = zeros(2)
    for g in (functions(pr).f, initialguess(pr).f)
        g(F, 0.0, [1.0, 0.0], [0.0, 1.0], parameters(pr))
    end
    @test (counter.values, counter.partials) == (2, 0)
    # a counter around a run also counts the diagnostics, twice 64 nodes in each step
    pr, counter = counted_problem(problem(PENDULUM, 0.5, 2))
    _, steps = integrate(pr, polynomial_galerkin(3))
    @test counter.values == sum(s -> s.evaluations, steps) + 2 * 2 * 64
end

@testset "problems" begin
    # the parameters are written out, so that another default of GeometricProblems fails here
    for (spec, a) in ((SPRING, (m = 1, l = 1, g = 1, K = 1000)),
        (PHASE, (ω = 0.5, ϵ = 0.5, ϕ = π / 3, Ω = 1)))
        D = spec.D
        for T in (Float64, Float32)
            pr = problem(spec, 0.1, 1, T)
            @test keys(parameters(pr)) == keys(a)
            @test all(x -> x isa T, values(parameters(pr)))
            @test collect(values(parameters(pr)))≈collect(values(a)) rtol=8 * eps(T)
            sol, _ = integrate(pr, polynomial_galerkin(3))
            @test all(x -> x isa T, vcat(pr.ics.q, pr.ics.p, states(sol)...))
            @test (@inferred spec.hamiltonian(zero(T), T.(spec.q0), T.(spec.p0))) isa T
        end
        # a span and a step that are neither those of the catalogue nor the defaults of the package
        pr = spec.build_lode(spec.q0, spec.p0; timespan = (0.25, 1.0), timestep = 0.125)
        @test (timespan(pr), timestep(pr)) == ((0.25, 1.0), 0.125)
        # integer data give the problem in Float64
        function short_run(q0, p0)
            integrate(spec.build_lode(q0, p0; timespan = (0.0, 0.1), timestep = 0.1),
                polynomial_galerkin(3))[1]
        end
        q0, p0 = [2, 1][1:D], [1, 3][1:D]
        @test states(short_run(q0, p0)) == states(short_run(float(q0), float(p0)))
        # Int8 does not hold K = 1000
        for I in (Int, Int8)
            @test spec.hamiltonian(0.0, I.(q0), I.(p0)) ===
                  spec.hamiltonian(0.0, float(q0), float(p0))
        end
    end
    # the energies of the catalogue
    @test SPRING.hamiltonian(0.0, SPRING.q0, SPRING.p0) ≈ 500 * 0.05^2
    @test SPRING.hamiltonian(0.0, [0.6, 0.9], [0.3, 0.2]) ≈
          0.13 / 2 + 500 * (sqrt(1.17) - 1)^2 + 0.9
    entry(s) = (
        s.label, s.category, s.default_T, s.default_h, s.h_ladder, s.h_ref, s.q0, s.p0)
    @test entry(SPRING) == ("Stiff Spring Pendulum (K=1000)", :stress, 6.0, 0.15,
        [0.0375, 0.075, 0.15, 0.3, 0.6], 0.0025, [1.05, 0.0], [0.0, 0.0])
    @test entry(PHASE) == ("Perturbed Pendulum with Phase in Time", :stress, 100.0, 0.5,
        [0.125, 0.25, 0.5, 1.0, 2.0], 0.005, [0.5], [0.0])
    # t moves the phase φ = π/3 + t
    for t in (0.0, 0.4)
        φ = π / 3 + t
        A = 0.5 * (3 * sin(2φ) + 7 * sin(3φ)) / 10
        @test PHASE.hamiltonian(t, [0.6], [0.2]) ≈ 0.02 - 0.25 * cos(0.6) - A * 0.12
    end
    ids = build_ode_problem_catalog()[2]
    @test length(ids) == 13 && ids[12:13] == [:spring_pendulum, :perturbed_pendulum_phase]
    other = with_initial_state(KEPLER, [0.4, 0.0], [0.0, 2.0])
    @test compute_reference(other, 0.0:0.1:0.1).qs[1] == [0.4, 0.0]
    for (q, p) in (([0.4], [2.0]), ([0.4, 0.0], [2.0]))
        @test_throws r"^DimensionMismatch: kepler_e07 has 2 degrees" with_initial_state(
            KEPLER, q, p)
    end
    # its way back runs in time, not with the reversed momentum
    @test time_reversibility_defect(PHASE, () -> polynomial_galerkin(4), 0.5) < 1e-12
end

@testset "best approximation" begin
    τ = fine_rule(Float64).τ
    # τ⁴ against degree 3: the last Legendre polynomial of the velocity 4τ³
    v = permutedims(4 .* τ .^ 3)
    @test best_approximation(polynomial_galerkin(3), v).error≈(4 / 20 / sqrt(7)) /
                                                              sqrt(16 / 7 - 1) rtol=1e-9
    # over both degrees of freedom together: the second one, 2τ, is in the space, and its norm counts
    @test best_approximation(polynomial_galerkin(3), [v; permutedims(2 .* τ)]).error ≈
          (4 / 20 / sqrt(7)) / sqrt(16 / 7 - 1 + 1 / 3) rtol=1e-9
    m, wave = fitted_galerkin(:tanh, 1), permutedims(3 .* sin.(9 .* τ))
    norm² = 9 * (1 / 2 - sin(18) / 36 - ((1 - cos(9)) / 9)^2)
    @test best_approximation(m, [wave; permutedims(2 .* τ)]).error ≈
          best_approximation(m, wave).error * sqrt(norm² / (norm² + 1 / 3)) rtol=1e-6
    # the sum of the Legendre polynomials of the degrees 1 to 15 is in the space of the degree 16
    function legendre_sum(z)
        P, Pn, total = 1.0, z, z
        for j in 1:14
            P, Pn = Pn, ((2j + 1) * z * Pn - j * P) / (j + 1)
            total += Pn
        end
        return total
    end
    v = permutedims(legendre_sum.(2 .* τ .- 1))
    @test best_approximation(polynomial_galerkin(16), v).error < 1e-12
    v = permutedims([ForwardDiff.derivative(
                         x -> gap([0.3, -0.2, 0.7, -0.5], [2.3, -1.1], [0.4, 0.2], tanh, x), t)
                     for t in τ])
    m = moving_galerkin(:tanh, 2; starts = 16)
    @test best_approximation(m, v).error < 1e-10
    @test best_approximation(m, 3e200 .* v).error < 1e-10
    # the features of the curve are in the space of a frozen dictionary, and come back
    own = best_approximation(frozen_galerkin(:tanh, [2.3; -1.1;;], [0.4; 0.2;;]), v)
    @test own.error < 1e-10 && own.w == [2.3; -1.1;;] && own.b == [0.4; 0.2;;]
    # the chord is in every space
    for m in (polynomial_galerkin(3), fitted_galerkin(:tanh, 2)), c in (0.0, 0.3)

        @test best_approximation(m, fill(c, 1, 64)).error == 0
    end
    @test_throws r"^ArgumentError: the velocity is not finite" best_approximation(
        m, fill(NaN, 1, 64))
    @test_throws r"^DimensionMismatch: the velocity has 9 columns for 64" best_approximation(
        m, zeros(1, 9))
end

end
