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
# the package's own binding: GeometricSolvers is a dependency of the package, not of the tests
import NonlinearIntegrators: GeometricSolvers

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

# The statuses of the inner solves of stages 2 to 4 with the knots of `method`, for one degree of
# freedom, from the cubic step of the same state as in `cubic_step`.
function attempt_statuses(l, q̄, p̄, t̄, h, params, method)
    quadrature = method.quadrature
    ξ, β = QuadratureRules.nodes(quadrature), QuadratureRules.weights(quadrature)
    F(x) = NonlinearIntegrators.spline_residual(x, 0, 1, ξ, β, l, t̄, h, params, q̄, p̄)
    tol = 16 * eps() * (1 + abs(q̄[1]) + abs(p̄[1]))
    cubic = NonlinearIntegrators.dense_newton(
        F, [q̄[1], h * p̄[1], 0.0, 0.0, p̄[1]], tol, method.newton_iterations)
    statuses = GeometricSolvers.SolverStatus[]
    NonlinearIntegrators.knot_step(
        method.S, 1, cubic, q̄, p̄, ξ, β, l, t̄, h, params, tol, method, statuses)
    statuses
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

        # The status of a solve is recorded when its iterate is returned, also above `tol`, and not
        # when it returns `nothing`.
        statuses = GeometricSolvers.SolverStatus[]
        newton(x -> x .- 1, [0.0], 1e-12, 5, statuses)
        newton(x -> x .^ 2 .+ 1, [0.5], 1.5e-4, 8, statuses)
        newton(x -> x .^ 2 .+ 1, [0.5], 1.5e-5, 8, statuses)
        newton(x -> x .- 1, [0.0], NaN, 5, statuses)
        @test [s.code for s in statuses] ==
              [GeometricSolvers.SUCCESS, GeometricSolvers.MAXITERS]
        # the residual is that of the returned iterate, the best one
        @test isapprox(statuses[2].fnorm, residuals[6]; rtol = 8eps())
    end

    @testset "worst_status" begin
        worst_status = NonlinearIntegrators.worst_status
        (; SUCCESS, STALLED, MAXITERS, SINGULAR, NONFINITE) = GeometricSolvers
        function status(code, iterations, fnorm; T = Float64)
            GeometricSolvers.SolverStatus{T}(
                code, Int32(iterations), T(fnorm), T(0.5), Int32(0), false)
        end
        for order in (identity, reverse)
            function worst(list...)
                s = worst_status(Float64, order([list...]))
                (s.code, Int(s.iterations), s.fnorm)
            end
            # a code that ends a run, then any other failure, then success, whatever the residuals
            @test worst(status(SINGULAR, 2, 1e-9), status(MAXITERS, 3, 1e-3)) ==
                  (SINGULAR, 5, 1e-9)
            @test worst(status(NONFINITE, 2, 1e-9), status(STALLED, 3, 1e-3)) ==
                  (NONFINITE, 5, 1e-9)
            @test worst(status(STALLED, 2, 1e-9), status(SUCCESS, 3, 1e-3)) ==
                  (STALLED, 5, 1e-9)
            # within each, the larger residual
            @test worst(status(SINGULAR, 1, 1e-9), status(NONFINITE, 2, 1e-8)) ==
                  (NONFINITE, 3, 1e-8)
            @test worst(status(STALLED, 1, 1e-9), status(MAXITERS, 2, 1e-8),
                status(STALLED, 4, 1e-10)) == (MAXITERS, 7, 1e-8)
            @test worst(status(SUCCESS, 1, 1e-15), status(SUCCESS, 2, 1e-16)) ==
                  (SUCCESS, 3, 1e-15)
        end
        # the element type is the one asked for, and the other fields are those of the worst solve
        s = worst_status(Float32, [status(STALLED, 2, 0.25)])
        @test s isa GeometricSolvers.SolverStatus{Float32}
        @test (s.code, s.iterations, s.fnorm, s.stepnorm) == (STALLED, 2, 0.25f0, 0.5f0)
    end

    # One step of the pendulum L = v²/2 + cos(q)/2 from q = 0.5, p = 0.3.
    @testset "the outcome of a step" begin
        ϑ(p, t, q, v, params) = (p .= v)
        f(f, t, q, v, params) = (f .= -params.k .* sin.(q))
        ω(ω, t, q, v, params) = (ω .= 0)
        l(t, q, v, params) = v[1]^2 / 2 + params.k * cos(q[1])
        v̄(v, t, q, p, params) = (v .= p)
        prob = LODEProblem(ϑ, f, ω, l, (0.0, 0.5), 0.5, [0.5], [0.3];
            v̄ = v̄, parameters = (k = 0.5,))

        # every inner solve converges, and the iterations are those of all of them: the worst one
        # starts at its solution and takes none
        sol = @test_logs min_level=Logging.Warn integrate(prob, FreeKnotSpline(2))
        @test sol.retcode == ReturnCode.Success
        @test sol.stats.nnonlinconvfail == 0
        @test sol.stats.nnonliniter > 0
        @test 0 < sol.stats.maxfnorm

        # without a descent, stage 2 and stage 4 have one solve each
        @test length(attempt_statuses(l, [0.5], [0.3], 0.0, 0.5, (k = 0.5,),
            FreeKnotSpline(1; descent_iterations = 0))) == 2

        # The cap of two iterations ends the first inner solve, the cubic step, at 1.5e-14, above
        # its tolerance 16 eps (1 + 0.5 + 0.3) = 6.4e-15 and below the floor of 10⁴ times it. The
        # later solves converge, the last one too.
        tol = 16 * eps() * 1.8
        capped = FreeKnotSpline(2; newton_iterations = 2)
        sol = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS at timestep n=1 ") integrate(
            prob, capped)
        @test sol.retcode == ReturnCode.MaxIters
        @test sol.stats.nnonlinconvfail == 1
        @test tol < sol.stats.maxfnorm < 10_000 * tol
        @test_throws r"^Nonlinear solver failed at timestep n=1" integrate(
            prob, capped; on_failure = :error)

        # the status has the element type of the state
        ho = HarmonicOscillator.lodeproblem([0.5f0], [0.0f0]; timespan = (0.0f0, 1.0f0),
            timestep = 0.5f0, parameters = HarmonicOscillator.default_parameters(Float32))
        statuses = Any[]
        sol = integrate(ho, FreeKnotSpline(2); callback = (run, n, st) -> push!(statuses, st))
        @test sol.retcode == ReturnCode.Success
        @test eltype(sol.q[end]) === Float32
        @test length(statuses) == 2
        @test all(s -> s isa GeometricSolvers.SolverStatus{Float32}, statuses)
    end

    @testset "a solver is refused at the construction" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0]; timespan = (0.0, 0.5),
            timestep = 0.5, parameters = HarmonicOscillator.default_parameters())
        err = try
            GeometricIntegrator(prob, FreeKnotSpline(2); solver = GeometricSolvers.Newton())
        catch e
            e
        end
        @test err isa ArgumentError
        @test err isa ArgumentError &&
              startswith(err.msg, "FreeKnotSpline runs its own Newton")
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
    # collapsed point: it drops a knot and is the two-knot step, whose error in q is its truncation
    # error, 2.49e-10; the bound is twice that.
    #
    # Plain Newton from uniform knots can depend on round-off, so the start values matter. From
    # (0.5, -0.3) with h = 1 and three knots, the step drops exactly one knot also when q, p and h
    # are perturbed by a relative 1e-16 to 1e-8 (500 of 500 runs on a DGX Spark, Linux aarch64).
    @testset "a collapsed step drops a knot" begin
        params = HarmonicOscillator.default_parameters()
        prob = HarmonicOscillator.lodeproblem([0.5], [-0.3];
            timespan = (0.0, 1.0), timestep = 1.0, parameters = params)
        int = GeometricIntegrator(prob, FreeKnotSpline(3; descent_iterations = 0))
        sol = @test_logs (
            :warn, r"^FreeKnotSpline: at t = 0\.0 the 3-knot step does not determine a knot") integrate(int)
        two = integrate(prob, FreeKnotSpline(2; descent_iterations = 0))
        @test isapprox(sol.q[end][1], two.q[end][1]; rtol = 8eps())
        @test isapprox(sol.p[end][1], two.p[end][1]; rtol = 8eps())
        τ, c = knots_and_weights(nlsolution(int), 3, 1)
        @test τ[3] == 1 && c[3] == 0
        @test live(τ[1:2], c[1:2])
        qref = HarmonicOscillator.exact_solution_q(1.0, 0.5, -0.3, 0.0, params)
        @test abs(sol.q[end][1] - qref) < 5e-10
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
        # Inner solves can cycle above the tolerance, 16 eps (1 + |q̄|∞ + |p̄|∞) with
        # |q|, |p| ≤ 0.5, and then end at their cap: at up to 45 times 32 eps in 109 runs from
        # starts perturbed by a relative 2e-14 to 5e-14. The round-off decides which do, so the
        # bound on the residual is 100 times 32 eps and the return code is free.
        @test sol.stats.naccept == 16
        @test 0 < sol.stats.maxfnorm < 100 * 16 * eps() * 2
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
            :warn, r"^FreeKnotSpline: at t = 0\.0 the 2-knot step does not determine a knot") (
            :warn, r"^GeometricSolvers returned \w+ at timestep n=1 ") integrate(int)
        # an inner solve of the two-knot attempt stalls above its tolerance, and it counts although
        # its knot is dropped
        @test sol.retcode != ReturnCode.Success
        @test sol.stats.nnonlinconvfail == 1
        one_knot = integrate(prob, FreeKnotSpline(1))
        @test isapprox(sol.q[end][1], one_knot.q[end][1]; rtol = 8eps())
        @test isapprox(sol.p[end][1], one_knot.p[end][1]; rtol = 8eps())
        # the iterations are those of the dropped attempt and of the step with one knot
        l = GeometricIntegratorsBase.equations(int).l
        dropped = attempt_statuses(l, [-0.65], [0.0], 0.0, 0.5, params, FreeKnotSpline(2))
        @test sol.stats.nnonliniter ==
              sum(s -> s.iterations, dropped) + one_knot.stats.nnonliniter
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
        # `:any`, because the run also warns where an inner solve cycles above its tolerance
        sol = @test_logs (
            :warn, r"^FreeKnotSpline: at t = 9\.0 the 2-knot step does not determine a knot") match_mode=:any integrate(
            two(10.0), FreeKnotSpline(2))
        @test sol.stats.naccept == 10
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
