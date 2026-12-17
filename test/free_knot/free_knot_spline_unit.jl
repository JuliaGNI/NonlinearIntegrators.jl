# Unit tests for `FreeKnotSpline`, the variational integrator on a cubic spline with free knots.
#
# Every reference here is independent of the method: the closed-form solution of a linear
# oscillator, or a fine RK4 run for the pendulum. The thresholds sit between the cubic step and
# the free-knot step. The cubic (S = 0) step has an endpoint error of 5.8e-10 to 5.9e-10 after one
# step of h = 0.5 on these problems, and the free-knot step 1e-13. So a step that collapses onto
# the cubic — knots merged, at 0 or 1, or dead — fails every accuracy test in this file.

using Test
using NonlinearIntegrators
using GeometricIntegratorsBase
using GeometricEquations: LODEProblem
using GeometricIntegratorsBase: nlsolution
using GeometricSolutions: ReturnCode
using GeometricProblems.HarmonicOscillator
using GeometricProblems: MorseOscillator, PerturbedPendulum
using LinearAlgebra: Diagonal
using Logging
using QuadratureRules

# `test/helpers/testsetup.jl`, which the files before this one in a run include, disables every
# log level up to `Warn` for the whole process. The warnings that this file asserts, and their
# absence, need `Warn` enabled; each file that wants them silenced includes that helper again.
Logging.disable_logging(Logging.BelowMinLevel)

# The knots and the truncated-cubic coefficients of the last step, from `x = (a, c, τ, p̃)`.
function knots_and_weights(x, S, D)
    NonlinearIntegrators.spline_τ(x, S, D), NonlinearIntegrators.spline_c(x, S, D)
end

# The cubic (S = 0) step of one degree of freedom from (q̄, p̄) on [t̄, t̄ + h], stage 1 of the
# step, from the velocity guess v̄ = p̄.
function cubic_step(l, q̄, p̄, t̄, h, params, quadrature)
    ξ, β = QuadratureRules.nodes(quadrature), QuadratureRules.weights(quadrature)
    F(x) = NonlinearIntegrators.spline_residual(x, 0, 1, ξ, β, l, t̄, h, params, q̄, p̄)
    tol = 16 * eps() * (1 + abs(q̄[1]) + abs(p̄[1]))
    x = NonlinearIntegrators.dense_newton(F, [q̄[1], h * p̄[1], 0.0, 0.0, p̄[1]], tol, 50)
    NonlinearIntegrators.spline_q(x[1:4], 0, 1, 1.0), x[5:5]
end

# RK4 with `n` steps on q̇ = ∂H/∂p, ṗ = -∂H/∂q of a one-dimensional problem, from (q, p) over T.
function rk4(dq, dp, q, p, T; n = 40000)
    dt = T / n
    for _ in 1:n
        k1q, k1p = dq(q, p), dp(q, p)
        k2q, k2p = dq(q + dt / 2 * k1q, p + dt / 2 * k1p),
        dp(q + dt / 2 * k1q, p + dt / 2 * k1p)
        k3q, k3p = dq(q + dt / 2 * k2q, p + dt / 2 * k2p),
        dp(q + dt / 2 * k2q, p + dt / 2 * k2p)
        k4q, k4p = dq(q + dt * k3q, p + dt * k3p), dp(q + dt * k3q, p + dt * k3p)
        q += dt / 6 * (k1q + 2k2q + 2k3q + k4q)
        p += dt / 6 * (k1p + 2k2p + 2k3p + k4p)
    end
    q, p
end

# A live step: every knot inside (0, 1) and away from its neighbours, every truncated cubic used.
function live(τ, c)
    gaps = diff(vcat(0.0, sort(τ), 1.0))
    minimum(gaps) > 1e-3 && minimum(abs, c) > 1e-3 * maximum(abs, c)
end

@testset "FreeKnotSpline" begin
    @testset "S = 0 is rejected" begin
        @test_throws ArgumentError FreeKnotSpline(0)
    end

    @testset "traits reach the framework" begin
        for m in (FreeKnotSpline(4), FreeKnotSpline)
            @test GeometricIntegratorsBase.isexplicit(m) === false
            @test GeometricIntegratorsBase.isimplicit(m) === true
            @test GeometricIntegratorsBase.issymmetric(m) === missing
            @test GeometricIntegratorsBase.issymplectic(m) === missing
        end
    end

    @testset "dense_newton" begin
        newton = NonlinearIntegrators.dense_newton
        # One step solves a linear system exactly, so a cap of one iteration converges.
        @test isapprox(newton(x -> x .- 1, [0.0], 1e-12, 1), [1.0]; atol = 8eps())
        # x² + 1 has no real root: the smallest |F|∞ of the solve, about 1, lies above the
        # round-off floor 10⁴ tol.
        @test newton(x -> x .^ 2 .+ 1, [0.5], 1e-12, 50) === nothing

        # Eight Newton iterates on x² + 1 = 0 from 0.5, by hand. The sixth has the smallest
        # |F| = 1.0301, below the floor 10⁴ tol = 1.5, and the last, |F| = 2.4877, lies above
        # it. The solve ends at its cap and returns its best iterate, the sixth.
        iterates = accumulate((x, _) -> x - (x^2 + 1) / 2x, 1:8; init = 0.5)
        residuals = abs.(iterates .^ 2 .+ 1)
        @test argmin(residuals) == 6
        @test abs(residuals[6] - 1.0301) < 1e-4 && residuals[8] > 1.5
        best = newton(x -> x .^ 2 .+ 1, [0.5], 1.5e-4, 8)
        @test best !== nothing && isapprox(best, iterates[6:6]; rtol = 8eps())
        # With tol = 1.5e-5 the floor is 0.15, below the best |F| = 1.0301.
        @test newton(x -> x .^ 2 .+ 1, [0.5], 1.5e-5, 8) === nothing

        # The floor is inclusive. With no iteration, a start whose |F|∞ equals 10⁴ tol exactly
        # (tol = 2⁻¹⁴, so that 10⁴ tol is exact) is returned, and one a float above it is not.
        ρ = 10_000 * 2.0^-14
        @test newton(x -> x .- ρ, [0.0], 2.0^-14, 0) == [0.0]
        @test newton(x -> x .- nextfloat(ρ), [0.0], 2.0^-14, 0) === nothing

        # |F(x₀)|∞ = 4 ≤ tol = 4.5 < |F(x₀)|₂ = 5: the max-norm test accepts the start.
        @test newton(x -> x .- [3.0, 4.0], [0.0, 0.0], 4.5, 1) == [0.0, 0.0]

        # The stop is |F|∞ ≤ tol, absolute: a start with tol < |F|∞ = 5 tol takes a step, and a
        # solve from |F(x₀)|∞ ≈ 10⁴ runs to the root and not to a fraction of |F(x₀)|∞.
        @test isapprox(newton(x -> x .- 5e-12, [0.0], 1e-12, 5), [5e-12]; rtol = 8eps())
        @test isapprox(newton(x -> x .^ 2 .- 1e4, [1.0], 1e-12, 50), [100.0]; rtol = 8eps())

        # In two dimensions the floor reads the max norm: the solve ends at its cap on the iterate
        # with |F|∞ = 1.0301 ≤ 10⁴ tol = 1.2 < |F|₂ = 1.4567, which is returned.
        y = newton(x -> x .^ 2 .+ 1, [0.5, 0.5], 1.2e-4, 8)
        @test y !== nothing
        @test isapprox(maximum(abs, y .^ 2 .+ 1), 1.0301; atol = 1e-4)

        # A consistent system whose Jacobian has rank 1 has the minimum-norm root (1, 1).
        y = newton(x -> [x[1] + x[2] - 2, x[1] + x[2] - 2], [0.0, 0.0], 1e-12, 5)
        @test y !== nothing
        @test isapprox(y, [1.0, 1.0]; atol = 8eps())

        # A NaN or negative tolerance gives `nothing`. A negative cap takes no step: the root as
        # start is returned, and a start off the root gives `nothing`. A zero tolerance is valid,
        # and an infinite one accepts the start.
        @test newton(x -> x .- 1, [0.0], NaN, 5) === nothing
        @test newton(x -> x .- 1, [0.0], -1.0, 5) === nothing
        @test newton(x -> x .- 1, [1.0], 1e-12, -1) == [1.0]
        @test newton(x -> x .- 1, [0.0], 1e-12, -1) === nothing
        @test newton(x -> x .- 1, [0.0], 0.0, 1) == [1.0]
        @test newton(x -> x .- 1, [0.0], Inf, 5) == [0.0]

        # A residual that is not finite is never accepted.
        @test newton(x -> fill(NaN, 1), [0.0], 1e-12, 5) === nothing

        # The start is not mutated.
        x₀ = [0.5]
        @test isapprox(newton(x -> x .^ 2 .- 1, x₀, 1e-12, 50), [1.0]; atol = 8eps())
        @test x₀ == [0.5]
    end

    @testset "harmonic oscillator, S = $S" for S in (4, 6)
        params = HarmonicOscillator.default_parameters()
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 1.0), timestep = 0.5, parameters = params)
        int = GeometricIntegrator(prob, FreeKnotSpline(S))
        sol = integrate(int)
        q = collect(sol.q[:, 1])
        for n in 1:2
            qref = HarmonicOscillator.exact_solution_q(0.5n, 0.5, 0.0, 0.0, params)
            @test abs(q[n + 1] - qref) < 1e-12
        end
        τ, c = knots_and_weights(nlsolution(int), S, 1)
        @test live(τ, c)
    end

    @testset "singular" begin
        singular = NonlinearIntegrators.singular
        # σ = (1, s): singular exactly when s ≤ 2 eps, the order 2 times eps times σ₁ = 1
        @test singular([1.0 0.0; 0.0 2eps()])
        @test !singular([1.0 0.0; 0.0 nextfloat(2eps())])
        # the bound scales with σ₁ and the order: σ = (4, 1, 12 eps) is singular, 13 eps not
        @test singular(Matrix(Diagonal([4.0, 1.0, 12eps()])))
        @test !singular(Matrix(Diagonal([4.0, 1.0, 13eps()])))
        @test singular([1.0 2.0; 2.0 4.0])
        @test !singular([2.0 1.0; 1.0 2.0])
    end

    @testset "degenerate" begin
        degenerate = NonlinearIntegrators.degenerate
        # x = (a, c, τ, p̃) with D = 1, S = 2 and max|a| = 2; every value below is exact in binary
        x(τ, c) = vcat([2.0, 1.0, 0.5, 0.25], c, τ, 0.0)
        gap = 2.0^-8
        @test !degenerate(x([0.25, 0.5], [1.0, 1.0]), 2, 1)
        # a gap of at most 2⁻⁸ to t = 0, to t = 1 or to the neighbour, and a knot outside the step
        @test degenerate(x([gap, 0.5], [1.0, 1.0]), 2, 1)
        @test !degenerate(x([nextfloat(gap), 0.5], [1.0, 1.0]), 2, 1)
        @test degenerate(x([0.25, 1 - gap], [1.0, 1.0]), 2, 1)
        @test !degenerate(x([0.25, prevfloat(1 - gap)], [1.0, 1.0]), 2, 1)
        @test degenerate(x([0.5 + gap, 0.5], [1.0, 1.0]), 2, 1)
        @test !degenerate(x([nextfloat(0.5 + gap), 0.5], [1.0, 1.0]), 2, 1)
        @test degenerate(x([0.25, 1.25], [1.0, 1.0]), 2, 1)
        @test degenerate(x([-0.25, 0.5], [1.0, 1.0]), 2, 1)
        # a truncated cubic of at most ε max|a| = 2ε on the step: |c| (1 - 0.5)³ = 16ε / 8
        @test degenerate(x([0.25, 0.5], [1.0, 16eps()]), 2, 1)
        @test degenerate(x([0.25, 0.5], [1.0, -16eps()]), 2, 1)
        @test !degenerate(x([0.25, 0.5], [1.0, nextfloat(16eps())]), 2, 1)
        # with D = 2, the truncated cubic must be that small in every degree of freedom
        a₂ = [2.0, 1.0, 0.5, 0.25, 1.0, 1.0, 1.0, 1.0]
        x₂(c) = vcat(a₂, vec(c), [0.25, 0.5], [0.0, 0.0])
        @test degenerate(x₂([1.0 1.0; 16eps() 16eps()]), 2, 2)
        @test !degenerate(x₂([1.0 1.0; 16eps() 1.0]), 2, 2)
    end

    @testset "undetermined" begin
        undetermined = NonlinearIntegrators.undetermined
        # x = (a, c, τ, p̃) with D = 1, S = 2: 9 unknowns. `regular` has the Jacobian I, `rank8`
        # a singular one.
        x(τ) = vcat([2.0, 1.0, 0.5, 0.25], [1.0, 1.0], τ, 0.0)
        regular(y) = y
        rank8(y) = vcat(y[1:8], 0.0)
        # both conditions together, and each one alone
        @test undetermined(rank8, x([2.0^-8, 0.5]), 2, 1)
        @test !undetermined(regular, x([2.0^-8, 0.5]), 2, 1)
        @test !undetermined(rank8, x([0.25, 0.5]), 2, 1)
    end

    # Without the descent, stage 4 starts from uniform knots and the full Newton solve carries a
    # knot out of the step, where the full system is singular. The step must not return the
    # collapsed point: it drops a knot, and the three-knot step from uniform knots, without the
    # descent, is the three-knot step with it, at an error of 3.4e-13.
    @testset "a collapsed step drops a knot" begin
        params = HarmonicOscillator.default_parameters()
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.5), timestep = 0.5, parameters = params)
        int = GeometricIntegrator(prob, FreeKnotSpline(4; descent_iterations = 0))
        sol = @test_logs (
            :warn, r"^FreeKnotSpline: at t = 0\.0 the 4-knot step does not determine a knot") integrate(int)
        three = integrate(prob, FreeKnotSpline(3; descent_iterations = 0))
        @test isapprox(sol.q[end][1], three.q[end][1]; rtol = 8eps())
        @test isapprox(sol.p[end][1], three.p[end][1]; rtol = 8eps())
        τ, c = knots_and_weights(nlsolution(int), 4, 1)
        @test τ[4] == 1 && c[4] == 0
        @test live(τ[1:3], c[1:3])
        qref = HarmonicOscillator.exact_solution_q(0.5, 0.5, 0.0, 0.0, params)
        @test abs(sol.q[end][1] - qref) < 1e-12
    end

    # On a free particle the cubic step is exact, no knot carries a truncated cubic, and the full
    # system is singular for every number of knots: each step drops the knots one by one and is
    # the cubic step, q(t) = q₀ + p₀ t to round-off.
    @testset "a step that the cubic solves drops every knot" begin
        ϑ(p, t, q, v, params) = (p .= v)
        f(f, t, q, v, params) = (f .= 0)
        ω(ω, t, q, v, params) = (ω .= 0)
        l(t, q, v, params) = v[1]^2 / 2
        v̄(v, t, q, p, params) = (v .= p)
        prob = LODEProblem(ϑ, f, ω, l, (0.0, 0.5), 0.5, [1.0], [0.3]; v̄ = v̄)
        int = GeometricIntegrator(prob, FreeKnotSpline(2))
        sol = @test_logs (
            :warn, r"^FreeKnotSpline: at t = 0\.0 the 2-knot step does not determine a knot") (
            :warn, r"^FreeKnotSpline: at t = 0\.0 the 1-knot step does not determine a knot") integrate(int)
        @test isapprox(sol.q[end][1], 1.15; rtol = 8eps())
        @test isapprox(sol.p[end][1], 0.3; rtol = 8eps())
        τ, c = knots_and_weights(nlsolution(int), 2, 1)
        @test τ == [1.0, 1.0] && c == zeros(2, 1)
    end

    # Near a zero of q, the truncated cubics are about 1e-5 and change sign, and the gain of the
    # knots over the cubic falls below the round-off of the action. A descent that stops on the
    # action alone then leaves Newton next to the dead-knot point, and the step collapses onto
    # the cubic: the error jumps by 1e-11 at the fifth step, t = 2.5. Sixteen steps cross two
    # zeros of q.
    @testset "harmonic oscillator across zeros of q, S = 4" begin
        params = HarmonicOscillator.default_parameters()
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 8.0), timestep = 0.5, parameters = params)
        sol = integrate(prob, FreeKnotSpline(4))
        @test sol.retcode == ReturnCode.Success
        q = collect(sol.q[:, 1])
        qref = [HarmonicOscillator.exact_solution_q(0.5n, 0.5, 0.0, 0.0, params)
                for n in 0:16]
        @test maximum(abs, q .- qref) < 5e-12
    end

    # On a flat reduced action the descent drives a knot towards an end of the step, and the full
    # system at its solution is singular to working precision: the truncated cubic of the knot is
    # no longer determined. The step then drops a knot, solves again with S - 1 knots, warns,
    # and stores the dropped knot as τ = 1 with c = 0, which is the same spline.
    #
    # Morse, h = 0.5, from (-0.65, 0): the two-knot descent ends at τ = (0.302, 0.99929). The step
    # is the one-knot step, whose endpoint errors against RK4 are 4.3e-8 in q and 5.6e-7 in p, the
    # truncation error of the one-knot spline; the bounds are twice that. The RK4 reference has
    # 40000 steps, an error far below 1e-12.
    @testset "a knot at an end of the step is dropped: Morse, h = 0.5" begin
        params = (m = 1.0, D = 1.0, a = 1.0, r₀ = 0.0)
        prob = MorseOscillator.lodeproblem([-0.65], [0.0];
            timespan = (0.0, 0.5), timestep = 0.5, parameters = params)
        int = GeometricIntegrator(prob, FreeKnotSpline(2))
        sol = @test_logs (
            :warn, r"^FreeKnotSpline: at t = 0\.0 the 2-knot step does not determine a knot") integrate(int)
        @test sol.retcode == ReturnCode.Success
        one_knot = integrate(prob, FreeKnotSpline(1))
        @test isapprox(sol.q[end][1], one_knot.q[end][1]; rtol = 8eps())
        @test isapprox(sol.p[end][1], one_knot.p[end][1]; rtol = 8eps())
        τ, c = knots_and_weights(nlsolution(int), 2, 1)
        @test τ[2] == 1 && c[2] == 0
        @test live(τ[1:1], c[1:1])
        dH(q) = 2 * exp(-q) * (1 - exp(-q))
        qref, pref = rk4((q, p) -> p, (q, p) -> -dH(q), -0.65, 0.0, 0.5)
        @test abs(sol.q[end][1] - qref) < 1e-7
        @test abs(sol.p[end][1] - pref) < 1e-6
    end

    # Morse, h = 2, lies outside the method's range: the action with fixed endpoints is unbounded
    # below, stage 2 finds no minimum in z within reach of its start (KNOWN_ISSUES.md K62), and the
    # step raises its error rather than return a point that is not a step.
    @testset "a step outside the range raises an error: Morse, h = 2" begin
        prob = MorseOscillator.lodeproblem([-0.65], [0.0]; timespan = (0.0, 2.0),
            timestep = 2.0, parameters = (m = 1.0, D = 1.0, a = 1.0, r₀ = 0.0))
        @test_throws r"^FreeKnotSpline: the reduced action has no minimum in z at t = 0\.0\.$" integrate(
            prob, FreeKnotSpline(2))
    end

    # Perturbed pendulum, h = 1: steps 1 to 9 keep both knots, and the descent of step 10, from
    # t = 9, ends at τ = (4e-4, 0.701), where the truncated cubic of the first knot is the cubic
    # t³ of the step. Step 10 is the one-knot step from the state at t = 9, whose endpoint errors
    # against RK4 are 6.7e-12 in q and 1.1e-11 in p; the bound, 2e-11, is about twice the larger.
    @testset "a knot at an end of the step is dropped: perturbed pendulum, h = 1" begin
        params = PerturbedPendulum.default_parameters()
        two(T) = PerturbedPendulum.lodeproblem([0.5], [0.0];
            timespan = (0.0, T), timestep = 1.0, parameters = params)
        sol = @test_logs (
            :warn, r"^FreeKnotSpline: at t = 9\.0 the 2-knot step does not determine a knot") integrate(
            two(10.0), FreeKnotSpline(2))
        @test sol.retcode == ReturnCode.Success
        sol9 = integrate(two(9.0), FreeKnotSpline(2))
        @test collect(sol.q[0:9]) == collect(sol9.q[0:9])
        q9, p9 = sol9.q[end][1], sol9.p[end][1]
        one_knot = integrate(
            PerturbedPendulum.lodeproblem([q9], [p9];
                timespan = (9.0, 10.0), timestep = 1.0, parameters = params),
            FreeKnotSpline(1))
        @test isapprox(sol.q[end][1], one_knot.q[end][1]; rtol = 8eps())
        @test isapprox(sol.p[end][1], one_knot.p[end][1]; rtol = 8eps())
        A = PerturbedPendulum.perturbation(params)
        qref, pref = rk4(
            (q, p) -> p - q * A, (q, p) -> -params.ω^2 * sin(q) + p * A, q9, p9, 1.0)
        @test abs(sol.q[end][1] - qref) < 2e-11
        @test abs(sol.p[end][1] - pref) < 2e-11
    end

    # At h = 0.0625 the full system of a converged step is singular to working precision with live
    # knots, because its smallest singular value falls like h⁸, but no knot is degenerate: the step
    # keeps every knot and does not warn. The rounding of each step, at most 8 ulp of
    # |q|, |p| ≤ 0.5, summed over the 64 steps gives the bound 64 · 8 eps(0.5) = 5.7e-14. The
    # truncation error of the four-knot spline lies below round-off here: the errors are 6.1e-15
    # in q and 1.5e-14 in p. The cubic step, which a step that drops every knot is, has errors of
    # 4.5e-13 and 5.4e-13 on the same run, above the bound.
    @testset "live knots at small h are kept: oscillator, h = 0.0625" begin
        ϑ(p, t, q, v, params) = (p .= v)
        f(f, t, q, v, params) = (f .= -q)
        ω(ω, t, q, v, params) = (ω .= 0)
        l(t, q, v, params) = v[1]^2 / 2 - q[1]^2 / 2
        v̄(v, t, q, p, params) = (v .= p)
        h, n = 0.0625, 64
        prob = LODEProblem(ϑ, f, ω, l, (0.0, n * h), h, [0.5], [0.0]; v̄ = v̄)
        int = GeometricIntegrator(prob, FreeKnotSpline(4))
        sol = @test_logs min_level=Logging.Warn integrate(int)
        τ, c = knots_and_weights(nlsolution(int), 4, 1)
        @test all(<(1), τ) && all(!iszero, c)
        t = h .* (0:n)
        bound = n * 8 * eps(0.5)
        @test maximum(abs, collect(sol.q[:, 1]) .- 0.5 .* cos.(t)) < bound
        @test maximum(abs, collect(sol.p[:, 1]) .+ 0.5 .* sin.(t)) < bound
        q, p, eq, ep = [0.5], [0.0], 0.0, 0.0
        for k in 1:n
            q, p = cubic_step(l, q, p, t[k], h, nothing, FreeKnotSpline(4).quadrature)
            eq = max(eq, abs(q[1] - 0.5 * cos(t[k + 1])))
            ep = max(ep, abs(p[1] + 0.5 * sin(t[k + 1])))
        end
        @test eq > bound && ep > bound
    end

    @testset "pendulum, S = 4" begin
        k = 0.5
        ϑ(p, t, q, v, params) = (p .= v)
        f(f, t, q, v, params) = (f .= -params.k .* sin.(q))
        ω(ω, t, q, v, params) = (ω .= 0)
        l(t, q, v, params) = v[1]^2 / 2 + params.k * cos(q[1])
        v̄(v, t, q, p, params) = (v .= p)
        prob = LODEProblem(ϑ, f, ω, l, (0.0, 1.0), 0.5, [1.0], [0.0];
            v̄ = v̄, parameters = (k = k,))
        sol = integrate(prob, FreeKnotSpline(4))
        q = collect(sol.q[:, 1])

        # RK4 with 40000 steps per call, so at most h/20000. Its truncation error, of order
        # (2.5e-5)⁴, is below round-off, and against a 256-bit run its error is 4e-15 at most: far
        # below the thresholds.
        function rk4(q, p, T; n = 40000)
            dt = T / n
            for _ in 1:n
                k1q, k1p = p, -k * sin(q)
                k2q, k2p = p + dt / 2 * k1p, -k * sin(q + dt / 2 * k1q)
                k3q, k3p = p + dt / 2 * k2p, -k * sin(q + dt / 2 * k2q)
                k4q, k4p = p + dt * k3p, -k * sin(q + dt * k3q)
                q += dt / 6 * (k1q + 2k2q + 2k3q + k4q)
                p += dt / 6 * (k1p + 2k2p + 2k3p + k4p)
            end
            q
        end
        @test abs(q[2] - rk4(1.0, 0.0, 0.5)) < 1e-12
        @test abs(q[3] - rk4(1.0, 0.0, 1.0)) < 1e-11
    end

    @testset "two degrees of freedom share the knots" begin
        # q̈ = -ω²q with ω = (1, 0.6), from q = (0.5, 0.2), p = (0, 0.1)
        ωs = [1.0, 0.6]
        ϑ(p, t, q, v, params) = (p .= v)
        f(f, t, q, v, params) = (f .= -params.ω .^ 2 .* q)
        ω(ω, t, q, v, params) = (ω .= 0)
        l(t, q, v, params) = sum(v .^ 2) / 2 - sum(params.ω .^ 2 .* q .^ 2) / 2
        v̄(v, t, q, p, params) = (v .= p)
        q₀, p₀ = [0.5, 0.2], [0.0, 0.1]
        prob = LODEProblem(ϑ, f, ω, l, (0.0, 1.0), 0.5, q₀, p₀;
            v̄ = v̄, parameters = (ω = ωs,))
        int = GeometricIntegrator(prob, FreeKnotSpline(4))
        sol = integrate(int)
        exact(t) = q₀ .* cos.(ωs .* t) .+ p₀ ./ ωs .* sin.(ωs .* t)
        @test maximum(abs, collect(sol.q[2]) .- exact(1.0)) < 1e-11
        τ, c = knots_and_weights(nlsolution(int), 4, 2)
        @test live(τ, c)
    end

    # The step is symmetric, so a step of `h` and then `-h` returns to the start up to the two
    # stage-4 solves, each stopped at `|F|∞ ≤ tol = 16 eps (1 + |q̄|∞ + |p̄|∞)` of its own start.
    # The bound is `10 (tol_fwd + tol_bwd)`, 1.1e-13 and 1.5e-13 here, a factor 10 for the
    # conditioning of those solves; the round-trip errors measure below 1.5e-15. A step that is
    # accurate but not symmetric fails it, because the one-step error against the exact
    # solution is about 4e-13. On a negative step without the sign of `h` in the stage-3
    # objective, the knots collapse, the step drops all four and returns the cubic step, and the
    # round trip misses the start by 5.9e-10 in `q` and 2.3e-9 in `p`.
    @testset "negative step and time reversibility, S = 4" begin
        steptol(q, p) = 16 * eps() * (1 + maximum(abs, q) + maximum(abs, p))
        params = HarmonicOscillator.default_parameters()
        h = 0.5
        prob_fwd = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, h), timestep = h, parameters = params)
        sol_fwd = integrate(prob_fwd, FreeKnotSpline(4))
        q1, p1 = collect(sol_fwd.q[end]), collect(sol_fwd.p[end])

        prob_bwd = HarmonicOscillator.lodeproblem(q1, p1;
            timespan = (h, 0.0), timestep = -h, parameters = params)
        sol_bwd = integrate(prob_bwd, FreeKnotSpline(4))
        bound = 10 * (steptol([0.5], [0.0]) + steptol(q1, p1))
        @test abs(sol_bwd.q[end][1] - 0.5) ≤ bound
        @test abs(sol_bwd.p[end][1] - 0.0) ≤ bound
        # The must-fail side, at the same bound: the error of the forward step against the
        # exact solution, which a step that is only accurate would carry into the round trip.
        ω₀ = params.ω
        @test max(abs(q1[1] - 0.5 * cos(ω₀ * h)), abs(p1[1] + 0.5 * ω₀ * sin(ω₀ * h))) >
              bound

        # Nonlinear pendulum forward + backward round-trip
        k = 0.5
        ϑ(p, t, q, v, pms) = (p .= v)
        f(f, t, q, v, pms) = (f .= -pms.k .* sin.(q))
        ω(ω, t, q, v, pms) = (ω .= 0)
        l(t, q, v, pms) = v[1]^2 / 2 + pms.k * cos(q[1])
        v̄(v, t, q, p, pms) = (v .= p)
        pend_fwd = LODEProblem(ϑ, f, ω, l, (0.0, h), h, [1.0], [0.2];
            v̄ = v̄, parameters = (k = k,))
        psol_fwd = integrate(pend_fwd, FreeKnotSpline(4))
        pq1, pp1 = collect(psol_fwd.q[end]), collect(psol_fwd.p[end])
        pend_bwd = LODEProblem(ϑ, f, ω, l, (h, 0.0), -h, pq1, pp1;
            v̄ = v̄, parameters = (k = k,))
        psol_bwd = integrate(pend_bwd, FreeKnotSpline(4))
        pbound = 10 * (steptol([1.0], [0.2]) + steptol(pq1, pp1))
        @test abs(psol_bwd.q[end][1] - 1.0) ≤ pbound
        @test abs(psol_bwd.p[end][1] - 0.2) ≤ pbound
    end
end
