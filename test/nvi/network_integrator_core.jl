# The shared code of the network integrators: the sub-step predictor of `IntegratorExtrapolation`
# and `VISE`, which integrates the step `[t₀, t₀ + h]` in `N` sub-steps, each at its own absolute
# time; the refusal of a Hermite trajectory without an initial guess that gives one; and the
# warning of a constructor on more parameters than conditions.

using Logging
using Test
using NonlinearIntegrators
using GeometricIntegratorsBase
using GeometricEquations: EnsembleProblem, LODEProblem, StateVariable, equation
using QuadratureRules: GaussLegendreQuadrature

const NI = NonlinearIntegrators

# ---- the five network integrators, on one basis per size and element type ----

const BASES = Dict{Any, Any}()
relu3(x) = max(zero(x), x)^3

# `ShallowNetMethod`s with `S` neurons on `R` nodes; the autodiff pair needs no compiled derivatives
function shallow(M, ::Type{T}, S, R; kw...) where {T}
    symbolic = M in (ShallowNet, ShallowNetReversible)
    basis = get!(BASES, (T, S, symbolic)) do
        ShallowNetBasis{T}(relu3, S; symbolic)
    end
    M(basis, GaussLegendreQuadrature(T, R); dict_amount = 400, kw...)
end

# a 3×3 `DenseNet` on `R` nodes: 3 + 3, 9 + 3 and 3 parameters in its layers, 21 in all
function dense(::Type{T}, R; kw...) where {T}
    basis = get!(BASES, (T, :dense)) do
        DenseNetBasis{T}(tanh, 3, 3)
    end
    DenseNet(basis, GaussLegendreQuadrature(T, R); training_epochs = 3, kw...)
end

# The five methods with fewer parameters than conditions.
const METHODS = [
    ("ShallowNet", (T; kw...) -> shallow(ShallowNet, T, 4, 8; kw...)),
    ("ShallowNetReversible", (T; kw...) -> shallow(ShallowNetReversible, T, 4, 8; kw...)),
    ("ShallowNetAutodiff", (T; kw...) -> shallow(ShallowNetAutodiff, T, 4, 8; kw...)),
    ("ShallowNetAutodiffReversible",
        (T; kw...) -> shallow(ShallowNetAutodiffReversible, T, 4, 8; kw...)),
    ("DenseNet", (T; kw...) -> dense(T, 10; kw...))
]

# One step of 0.5 of the pendulum L = v²/2 + cos(q)/2 from q = 0.5, p = 0.3.
function pendulum(::Type{T}) where {T}
    ϑ(p, t, q, v, params) = (p .= v)
    f(f, t, q, v, params) = (f .= -params.k .* sin.(q))
    ω(ω, t, q, v, params) = (ω .= 0)
    l(t, q, v, params) = v[1]^2 / 2 + params.k * cos(q[1])
    v̄(v, t, q, p, params) = (v .= p)
    LODEProblem(ϑ, f, ω, l, (T(0), T(0.5)), T(0.5), [T(0.5)], [T(0.3)];
        v̄ = v̄, f̄ = f, parameters = (k = T(0.5),))
end

@testset "a Hermite trajectory without a guess that gives one is refused ($name, $T)" for (
        name, make) in METHODS,
    T in (Float64, Float32)

    prob = pendulum(T)
    hermite = make(T; initial_trajectory_method = HermiteExtrapolation())
    refusal = r"^ArgumentError: initial_trajectory_method = HermiteExtrapolation\(\) .*initialguess"

    # with no `initialguess` the default of the method applies: `MidpointExtrapolation` for
    # `DenseNet`, `NoInitialGuess` for the others
    @test_throws refusal GeometricIntegrator(prob, hermite)
    for guess in (NoInitialGuess(), NoExtrapolation(), MidpointExtrapolation(),
        EulerExtrapolation())
        @test_throws refusal GeometricIntegrator(prob, hermite; initialguess = guess)
    end
    @test_throws refusal integrate(prob, hermite)
    start = (q = [T(0.5)], p = [T(0.3)])
    ensemble = EnsembleProblem(equation(prob), (T(0), T(0.5)), T(0.5), [start, start],
        [(k = T(0.5),), (k = T(0.4),)])
    @test_throws refusal integrate(ensemble, hermite)
end

# `nvi/network_integrators_unit.jl` runs the five methods with both Hermite options, with the
# default options and with `NoExtrapolation`.
@testset "a guess that gives a Hermite trajectory is accepted, and other methods need none" begin
    make(; kw...) = shallow(ShallowNetAutodiff, Float64, 4, 8; kw...)
    prob = pendulum(Float64)
    hermite = make(; initial_trajectory_method = HermiteExtrapolation())
    for guess in (HermiteExtrapolation(), NormalizedHermiteExtrapolation())
        @test NI.iguess(GeometricIntegrator(prob, hermite; initialguess = guess)) === guess
    end
    for kw in ((;), (; initial_trajectory_method = NoExtrapolation()))
        @test NI.iguess(GeometricIntegrator(prob, make(; kw...))) isa NoInitialGuess
    end
end

@testset "a constructor warns on more parameters than conditions" begin
    # (method, constructor, parameters, conditions): `3S` parameters for `ShallowNet` and
    # `ShallowNetAutodiff`, `2S` for the reversible methods; `2R + 2` conditions on `R` nodes, and
    # `2R` for the autodiff pair
    shallow_cases = [
        (ShallowNet, 6, 6, 18, 14), (ShallowNet, 8, 8, 24, 18), (ShallowNet, 4, 4, 12, 10),
        (ShallowNet, 4, 5, 12, 12), (ShallowNet, 4, 8, 12, 18),
        (ShallowNetReversible, 6, 4, 12, 10), (ShallowNetReversible, 6, 5, 12, 12),
        (ShallowNetAutodiff, 4, 4, 12, 8), (ShallowNetAutodiff, 4, 5, 12, 10),
        (ShallowNetAutodiff, 4, 6, 12, 12),
        (ShallowNetAutodiffReversible, 6, 5, 12, 10),
        (ShallowNetAutodiffReversible, 4, 4, 8, 8)]
    cases = Any[(string(nameof(M)), "S = $S, R = $R", T -> shallow(M, T, S, R), P, C)
                for (M, S, R, P, C) in shallow_cases]
    append!(cases, [("DenseNet", "3×3, R = $R", T -> dense(T, R), 21, 2R + 2)
                    for R in (9, 10)])

    # `test/helpers/testsetup.jl` disables warnings for the rest of the process, so a file run
    # before this one hides the warning. Enable it here, and disable warnings after, as that
    # helper does.
    Logging.disable_logging(Logging.BelowMinLevel)
    try
        @testset "$name, $size ($T)" for (name, size, make, P, C) in cases,
            T in (Float64, Float32)

            if P > C
                text = Regex("^$name: .*\\b$P parameters .*\\b$C conditions")
                # One warning per construction, not one per process. Both constructions share one
                # logger, because each `@test_logs` counts a `maxlog` afresh.
                @test_logs (:warn, text) (:warn, text) min_level=Logging.Warn begin
                    make(T)
                    make(T)
                end
            else
                @test_logs min_level=Logging.Warn make(T)
            end
        end
    finally
        Logging.disable_logging(Logging.Warn)
    end
end

@testset "sub-step predictor of a time-dependent Lagrangian" begin
    # L = v²/2 + a t q, so ϑ = v and f = a t: the force depends on time only. The implicit
    # midpoint rule integrates a force linear in t exactly, so after the step from t₀ the
    # momentum is p₀ + a ((t₀ + h)² − t₀²) / 2 up to the rounding of the N sub-steps, one
    # rounding of order eps each. A sub-step evaluated at a wrong time misses it by O(a h t₀).
    ϑ(p, t, q, v, params) = (p .= v)
    f(f, t, q, v, params) = (f .= params.a * t)
    ω(ω, t, q, v, params) = (ω .= 0)
    l(t, q, v, params) = v[1]^2 / 2 + params.a * t * q[1]
    v̄(v, t, q, p, params) = (v .= p)

    T = Float64
    a, q₀, p₀ = 0.8, [0.2], [0.3]
    prob = LODEProblem(ϑ, f, ω, l, (0.0, 4.0), 0.5, q₀, p₀; v̄ = v̄, parameters = (a = a,))

    for (t₀, N) in ((1.0, 4), (2.5, 3))
        h = 0.5
        pred = NI.build_substep_predictor(prob, GeometricIntegratorsBase.ImplicitMidpoint(), N)
        labels = zeros(T, N + 1, 1)
        q_end, p_end = zeros(T, 1), zeros(T, 1)
        NI.run_substep_predictor!(labels, q_end, p_end, pred, t₀, q₀, p₀, h)

        rtol = 8 * N * eps(T)
        @test isapprox(p_end[1], p₀[1] + a * ((t₀ + h)^2 - t₀^2) / 2; rtol = rtol)

        # The same step through `integrate`, on the sub-problem of `[t₀, t₀ + h]`.
        sub = similar(prob, [t₀, t₀ + h], h / N,
            (q = StateVariable(copy(q₀)), p = StateVariable(copy(p₀))))
        ref = integrate(sub, GeometricIntegratorsBase.ImplicitMidpoint())
        @test isapprox(labels[:, 1], [x[1] for x in collect(ref.q[:, 1])]; rtol = rtol)
        @test isapprox(q_end[1], ref.q[end][1]; rtol = rtol)
        @test labels[end, 1] == q_end[1]
    end
end

@testset "sub-step predictor seeds the velocity from the extrapolated momentum" begin
    # L = log(v) + a t q, so ϑ = 1/v and v̄ = 1/p: the velocity guess is finite only where the
    # momentum input is. The momentum of the implicit midpoint rule is p₀ + a ((t₀ + h)² − t₀²) / 2
    # as above. Newton started from the zero momentum of a fresh cache starts from v = Inf.
    ϑ(p, t, q, v, params) = (p .= 1 ./ v)
    f(f, t, q, v, params) = (f .= params.a * t)
    ω(ω, t, q, v, params) = (ω .= 0)
    l(t, q, v, params) = log(v[1]) + params.a * t * q[1]
    v̄(v, t, q, p, params) = (v .= 1 ./ p)

    T = Float64
    a, q₀, p₀ = 0.8, [0.2], [0.3]
    prob = LODEProblem(ϑ, f, ω, l, (0.0, 4.0), 0.5, q₀, p₀; v̄ = v̄, parameters = (a = a,))

    t₀, N, h = 1.0, 4, 0.5
    pred = NI.build_substep_predictor(prob, GeometricIntegratorsBase.ImplicitMidpoint(), N)
    labels = zeros(T, N + 1, 1)
    q_end, p_end = zeros(T, 1), zeros(T, 1)
    NI.run_substep_predictor!(labels, q_end, p_end, pred, t₀, q₀, p₀, h)

    rtol = 8 * N * eps(T)
    @test isapprox(p_end[1], p₀[1] + a * ((t₀ + h)^2 - t₀^2) / 2; rtol = rtol)
    sub = similar(prob, [t₀, t₀ + h], h / N,
        (q = StateVariable(copy(q₀)), p = StateVariable(copy(p₀))))
    ref = integrate(sub, GeometricIntegratorsBase.ImplicitMidpoint())
    @test isapprox(labels[:, 1], [x[1] for x in collect(ref.q[:, 1])]; rtol = rtol)
end

@testset "sub-step predictor stops at a non-finite sub-step" begin
    # A velocity guess of NaN makes the first sub-step NONFINITE: the prediction keeps the
    # state at t₀ for the whole step, and warns.
    ϑ(p, t, q, v, params) = (p .= v)
    f(f, t, q, v, params) = (f .= params.a * t)
    ω(ω, t, q, v, params) = (ω .= 0)
    l(t, q, v, params) = v[1]^2 / 2 + params.a * t * q[1]
    v̄(v, t, q, p, params) = (v .= NaN)

    T = Float64
    a, q₀, p₀ = 0.8, [0.2], [0.3]
    prob = LODEProblem(ϑ, f, ω, l, (0.0, 4.0), 0.5, q₀, p₀; v̄ = v̄, parameters = (a = a,))

    N = 4
    pred = NI.build_substep_predictor(prob, GeometricIntegratorsBase.ImplicitMidpoint(), N)
    labels = zeros(T, N + 1, 1)
    q_end, p_end = zeros(T, 1), zeros(T, 1)
    # `test/helpers/testsetup.jl` disables warnings for the rest of the process, so a file run
    # before this one hides the warning. Enable warnings for this check, then disable warnings
    # again afterwards (whether or not an earlier file had already disabled them).
    Logging.disable_logging(Logging.BelowMinLevel)
    try
        @test_logs (:warn, r"^Sub-step predictor stopped at sub-step 1 of 4") NI.run_substep_predictor!(
            labels, q_end, p_end, pred, 1.0, q₀, p₀, 0.5)
    finally
        Logging.disable_logging(Logging.Warn)
    end
    @test labels == fill(q₀[1], N + 1, 1)
    @test q_end == q₀
    @test p_end == p₀
end
