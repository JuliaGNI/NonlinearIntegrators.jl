# The sub-step predictor of `IntegratorExtrapolation` and `VISE`: it integrates the step
# `[t₀, t₀ + h]` in `N` sub-steps, each at its own absolute time.

using Logging
using Test
using NonlinearIntegrators
using GeometricIntegratorsBase
using GeometricEquations: LODEProblem, StateVariable

const NI = NonlinearIntegrators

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
    # before this one hides the warning. Enable it here, and restore that setting after.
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
