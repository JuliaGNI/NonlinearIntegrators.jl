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

# The knots and the truncated-cubic coefficients of the last step, from `x = (a, c, τ, p̃)`.
function knots_and_weights(x, S, D)
    NonlinearIntegrators.spline_τ(x, S, D), NonlinearIntegrators.spline_c(x, S, D)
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

    # Without the descent, stage 4 starts from uniform knots and the full Newton solve carries
    # knots out of the step. The step must raise an error rather than return the collapsed point.
    @testset "a collapsed step raises an error" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.5), timestep = 0.5,
            parameters = HarmonicOscillator.default_parameters())
        @test_throws ErrorException integrate(prob, FreeKnotSpline(4; descent_iterations = 0))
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
    # objective, the knots collapse and the step raises an error.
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
