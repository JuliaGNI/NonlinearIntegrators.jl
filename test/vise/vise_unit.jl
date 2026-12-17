# Unit tests for VISE on the expression form of `NestedSymbolicBasis`.
#
# VISE keeps its own `integrate!` override — it is not a `NetworkIntegratorMethod` and so does
# not pick up the shared one — and returns a 3-tuple `(sol, internal_values, x_list)` rather than
# the shared 2-tuple.
#
# The ansatz here is `q(t) = W₁·cos(W₂·t + W₃)`, which is *exact* for the harmonic oscillator:
# with the default parameters (m = 1, k = 0.5) the solution is `0.5·cos(√0.5·t)`, and `init_w`
# starts Newton at exactly that point. So this file can assert real accuracy rather than mere
# finiteness. The accuracy testset runs in Float64 and Float32; the others in Float64.

using Test
using NonlinearIntegrators
include(joinpath(@__DIR__, "..", "helpers", "testsetup.jl"))
# the package's own binding: GeometricSolvers is a dependency of the package, not of the tests
import NonlinearIntegrators: GeometricSolvers
using LinearAlgebra: norm
using GeometricEquations: LODEProblem
import GeometricProblems.PerturbedPendulum

function vise_method(::Type{T} = Float64; kwargs...) where {T}
    VISE(build_vise_basis(T), gauss(T, 4), T[0.5, sqrt(0.5), 0.0]; kwargs...)
end

@testset "VISE accuracy over $nsteps step(s) ($T)" for T in TEST_TYPES, nsteps in (1, 5)

    params = HarmonicOscillator.default_parameters(T)
    tend = T(0.1) * nsteps
    prob = HarmonicOscillator.lodeproblem(T[0.5], T[0.0];
        timespan = (zero(T), tend), timestep = T(0.1), parameters = params)

    sol, internal_values, x_list = integrate(prob, vise_method(T))

    @test eltype(sol.q[end]) == T
    qend = collect(sol.q[:, 1])[end]
    qref = HarmonicOscillator.exact_solution_q(
        0.1 * nsteps, 0.5, 0.0, 0.0, HarmonicOscillator.default_parameters(Float64))
    @debug "VISE" nsteps q_end=qend q_ref=qref abs_err=abs(qend-qref)
    # The ansatz spans the exact solution, so the only error is the Newton residual, and the
    # rounding of the start and of the time grid in Float32.
    @test abs(qend - qref) < (T == Float64 ? 1e-12 : 1e-5)

    # `internal_values` and `x_list` hold one entry per step of `n₁:n₂`, each one assigned.
    @test length(internal_values) == nsteps
    @test length(x_list) == nsteps
    @test all(i -> isassigned(internal_values, i), eachindex(internal_values))
    @test all(i -> isassigned(x_list, i), eachindex(x_list))
    # Concrete element types, not `Vector{Matrix}` / `Vector{Vector}`.
    @test isconcretetype(eltype(internal_values))
    @test isconcretetype(eltype(x_list))
    @test eltype(eltype(internal_values)) == T
    @test eltype(eltype(x_list)) == T
end

@testset "VISE (Float64)" begin
    params = HarmonicOscillator.default_parameters(Float64)

    # `record_grid_points` used to be a `VISECache` keyword that nothing could reach: `VISE`
    # had no such field, `Cache{ST}` passed no value, and `record_finer_solution!` filled a
    # hard-coded 41-point grid. A non-default value is what distinguishes "wired through" from
    # "defaults happen to agree" — with the old code this row is a `BoundsError`.
    @testset "record_grid_points is honoured" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.2), timestep = 0.1, parameters = params)

        _, internal_default, _ = integrate(prob, vise_method())
        @test size(internal_default[1], 1) == 41

        _, internal_21, _ = integrate(prob, vise_method(record_grid_points = 21))
        @test size(internal_21[1], 1) == 21
        @test all(isfinite, internal_21[1])
        # The recording grid spans [0, 1], so both runs sample the same first and last point.
        @test internal_21[1][1, 1] ≈ internal_default[1][1, 1]
        @test internal_21[1][end, 1] ≈ internal_default[1][end, 1]
    end

    # A restart from `n₁ > 1` returns one entry per step of `n₁:n₂` in both output vectors.
    @testset "restart from n₁ > 1" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.3), timestep = 0.1, parameters = params)
        int = GeometricIntegrator(prob, vise_method())
        sol = GeometricIntegratorsBase.GeometricSolution(prob)

        # Step 1 first, so that `sol[1]` holds a real state for the restart to continue from —
        # starting at n₁ = 2 against an unwritten `sol[1]` gives a degenerate Newton system.
        GeometricIntegratorsBase.integrate!(sol, int, 1, 1)
        _, internal_values, x_list = GeometricIntegratorsBase.integrate!(sol, int, 2, 3)

        # one entry for each of the steps 2 and 3
        @test length(internal_values) == 2
        @test all(i -> isassigned(internal_values, i), eachindex(internal_values))
        @test all(i -> isassigned(x_list, i), eachindex(x_list))
    end

    # The start of the step solve: `init_w` on the first step, on non-finite `int_x`, or when
    # `int_x` drifts farther than `reset_threshold` from `init_w`. The default `Inf` continues
    # smoothly from any finite previous parameter vector.
    @testset "the restart rule" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.3), timestep = 0.1, parameters = params)
        state(t) = (t = t, q = [0.5 * cos(sqrt(0.5) * t)],
            p = [-0.5 * sqrt(0.5) * sin(sqrt(0.5) * t)])

        # Default reset_threshold = Inf: continues for arbitrary finite drift, resets on step 1
        # or on non-finite int_x.
        vise_cont = vise_method()
        int_cont = GeometricIntegrator(prob, vise_cont)
        w₀ = vise_cont.init_w
        S = length(w₀)
        x_cont = GeometricIntegratorsBase.nlsolution(int_cont)
        int_x_cont = GeometricIntegratorsBase.cache(int_cont).int_x
        start_cont(t) = (
            GeometricIntegratorsBase.initial_guess!(state(t), nothing, params, int_cont);
            x_cont[1:S])

        near = w₀ .+ [0.3, -0.2, 0.1]
        far = w₀ .+ [2.5, -1.2, 0.8]
        nan_x = [NaN, w₀[2], w₀[3]]
        @test 0 < norm(near - w₀) < 1 < norm(far - w₀)
        for (t, previous, expected) in ((0.2, near, near), (0.2, far, far),
            (0.2, nan_x, w₀), (0.1, near, w₀), (0.1, far, w₀))
            int_x_cont .= previous
            @test start_cont(t) == expected
        end

        # An explicit `reset_threshold = 0.5` resets when the Euclidean drift from `init_w`
        # exceeds 0.5. The drift `mid` has norm 0.57, squared norm 0.32 and max-norm 0.4, so it
        # resets only under the Euclidean test, not under its square or the max-norm.
        vise_bounded = vise_method(; reset_threshold = 0.5)
        int_bounded = GeometricIntegrator(prob, vise_bounded)
        x_b = GeometricIntegratorsBase.nlsolution(int_bounded)
        int_x_b = GeometricIntegratorsBase.cache(int_bounded).int_x
        start_b(t) = (
            GeometricIntegratorsBase.initial_guess!(state(t), nothing, params, int_bounded);
            x_b[1:S])
        mid = w₀ .+ [0.4, 0.4, 0.0]
        @test norm(near - w₀) < 0.5 < norm(mid - w₀)
        for (t, previous, expected) in ((0.2, near, near), (0.2, mid, w₀), (0.2, far, w₀),
            (0.1, near, w₀))
            int_x_b .= previous
            @test start_b(t) == expected
        end

        # Negative timestep: step 1 at `t = t₀ + h = 0.2` resets to `w₀`, step 2 at `t = 0.1`
        # continues from `int_x`.
        prob_neg = HarmonicOscillator.lodeproblem(
            [0.5 * cos(sqrt(0.5) * 0.3)], [-0.5 * sqrt(0.5) * sin(sqrt(0.5) * 0.3)];
            timespan = (0.3, 0.0), timestep = -0.1, parameters = params)
        int_neg = GeometricIntegrator(prob_neg, vise_method())
        x_neg = GeometricIntegratorsBase.nlsolution(int_neg)
        int_x_neg = GeometricIntegratorsBase.cache(int_neg).int_x
        start_neg(t) = (
            GeometricIntegratorsBase.initial_guess!(state(t), nothing, params, int_neg);
            x_neg[1:S])
        for (t, previous, expected) in ((0.2, near, w₀), (0.1, near, near),
            (0.1, far, far), (0.1, nan_x, w₀))
            int_x_neg .= previous
            @test start_neg(t) == expected
        end

        # A large initial time: at `t₀ = 1e9`, `t₁ - t₀` misses `h = ±0.1` by 2.4e-8, far more
        # than a tolerance relative to `h` alone. Step 1 still starts from `init_w`, not from the
        # zeros of a fresh cache; step 2 continues from `int_x`. The times are those of the
        # solution's own time grid, which the run hands to `initial_guess!`.
        @testset "first step at t₀ = 1e9, h = $h" for h in (0.1, -0.1)
            t₀ = 1e9
            prob_big = HarmonicOscillator.lodeproblem([0.5], [0.0];
                timespan = (t₀, t₀ + 3h), timestep = h, parameters = params)
            ts = GeometricIntegratorsBase.timesteps(
                GeometricIntegratorsBase.GeometricSolution(prob_big))
            int_big = GeometricIntegrator(prob_big, vise_method())
            x_big = GeometricIntegratorsBase.nlsolution(int_big)
            int_x_big = GeometricIntegratorsBase.cache(int_big).int_x
            start_big(t) = (
                GeometricIntegratorsBase.initial_guess!(state(t), nothing, params, int_big);
                x_big[1:S])
            @test all(iszero, int_x_big)
            @test start_big(ts[1]) == w₀
            int_x_big .= near
            @test start_big(ts[1]) == w₀
            @test start_big(ts[2]) == near
        end
    end

    @testset "extrapolation_substep, extrapolation_integrator and validation" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.5), timestep = 0.1, parameters = params)
        sol, _, _ = integrate(prob, vise_method(; extrapolation_substep = 2))
        qref = HarmonicOscillator.exact_solution_q(
            0.5, 0.5, 0.0, 0.0, HarmonicOscillator.default_parameters(Float64))
        @test abs(sol.q[end][1] - qref) < 1e-12

        # `extrapolation_substep` reaches the sub-step predictor. On the oscillator the implicit
        # midpoint rule is the Cayley map, which rotates `(q, p/ω)` by `2 atan(ωh/2)`, so `n`
        # sub-steps predict `p̃ = -ω q₀ sin(2n atan(ωh/(2n)))` exactly. Each sub-step is one
        # linear solve of a norm-preserving map, exact up to a few `eps` of `q₀ = 0.5`, so the
        # error stays below `10n eps`. The predictions for `n = 1` and `10` differ by 1.2e-3.
        prob_big = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.5), timestep = 0.5, parameters = params)
        st_big = (t = 0.5, q = [0.5], p = [0.0])
        for n in (1, 10)
            int_n = GeometricIntegrator(prob_big, vise_method(; extrapolation_substep = n))
            GeometricIntegratorsBase.initial_guess!(st_big, nothing, params, int_n)
            p̃_exact = -params.ω * 0.5 * sin(2n * atan(params.ω * 0.5 / (2n)))
            @test abs(GeometricIntegratorsBase.nlsolution(int_n)[end] - p̃_exact) ≤
                  10n * eps()
        end

        # `extrapolation_integrator` is stored, returned by `default_iguess_integrator`, and
        # used by the sub-step predictor (distinct from `ImplicitMidpoint()` on a nonlinear LODE).
        vise_cn = vise_method(;
            extrapolation_substep = 1, extrapolation_integrator = CrankNicolson())
        @test NI.default_iguess_integrator(vise_cn) === CrankNicolson()
        sol_cn, _, _ = integrate(prob, vise_cn)
        @test abs(sol_cn.q[end][1] - qref) < 1e-12

        k = 0.5
        ϑ(p, t, q, v, pms) = (p .= v)
        f(f, t, q, v, pms) = (f .= -pms.k .* sin.(q))
        ω(ω, t, q, v, pms) = (ω .= 0)
        l(t, q, v, pms) = v[1]^2 / 2 + pms.k * cos(q[1])
        v̄(v, t, q, p, pms) = (v .= p)
        pend = LODEProblem(ϑ, f, ω, l, (0.0, 0.5), 0.5, [1.0], [0.2];
            v̄ = v̄, parameters = (k = k,))
        st_pend = (t = 0.5, q = [1.0], p = [0.2])
        # With one sub-step, the predicted `p̃` is one step of the integrator itself, so the
        # reference is `integrate` with that integrator. Both solve the same step equations with
        # GeometricSolvers' `Newton`, from different starting guesses, and a converged solve stops
        # at the latest once its relative step falls below `x_reltol = sqrt(eps)`. So the two
        # agree to `sqrt(eps) |p|`. The two integrators differ by 5.7e-5 here, far above that.
        p_im = integrate(pend, ImplicitMidpoint()).p[end][1]
        p_cn = integrate(pend, CrankNicolson()).p[end][1]
        atol = sqrt(eps()) * abs(p_im)
        @test abs(p_im - p_cn) > atol
        vise_im = vise_method(;
            extrapolation_substep = 1, extrapolation_integrator = ImplicitMidpoint())
        for (vise_meth, p_ref) in ((vise_im, p_im), (vise_cn, p_cn))
            int_meth = GeometricIntegrator(pend, vise_meth)
            GeometricIntegratorsBase.initial_guess!(st_pend, nothing, (k = k,), int_meth)
            @test abs(GeometricIntegratorsBase.nlsolution(int_meth)[end] - p_ref) ≤ atol
        end

        @test_throws r"^ArgumentError: VISE: extrapolation_substep must be at least 1, got 0$" vise_method(;
            extrapolation_substep = 0)
        @test_throws r"^ArgumentError: VISE: reset_threshold must be non-negative \(or Inf\), got -1\.0$" vise_method(;
            reset_threshold = -1.0)
        @test_throws r"^ArgumentError: VISE: reset_threshold must be non-negative \(or Inf\), got NaN$" vise_method(;
            reset_threshold = NaN)
    end

    # the default solver: GeometricSolvers' `Newton` with the rank-revealing step of the network
    # integrators, an SVD cut at `eps(Float64)^(2/3)` and a backtracking line search, no shift, a
    # cap of 1000 steps and the `f_abstol` of 1e-13
    @testset "the default solver" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.1), timestep = 0.1, parameters = params)
        s = GeometricIntegratorsBase.solver(GeometricIntegrator(prob, vise_method()))
        @test s.method isa GeometricSolvers.Newton
        @test s.method.linsolve isa GeometricSolvers.SVDFactorization{Nothing}
        @test s.method.linsolve.rtol == cbrt(eps(Float64))^2
        @test s.method.globalization isa GeometricSolvers.Backtracking
        @test s.method.regularization == 0
        @test s.options.max_iterations == 1000
        @test s.options.f_abstol == 1e-13
    end

    # Every step solve of a long run converges with the default options. The single-cosine
    # ansatz on the perturbed pendulum, 50 steps of `h = 0.5`: with the SVD cut `√eps` the solves
    # keep rank 3 of 4 and steps 32, 33, 45 and 46 end `STALLED` at a residual norm of 1e-9 to
    # 5.5e-9; with the cut `eps^(2/3)` and GeometricIntegratorsBase's `f_abstol` of 8 `eps`, step
    # 48 ends `STALLED` at 2.2e-15, its residual floor. The bound is the default `f_abstol`.
    @testset "a long run on the perturbed pendulum converges at each step" begin
        @variables tp Wp[1:3]
        basis = NestedSymbolicBasis{Float64}([Wp[1] * cos(Wp[2] * tp + Wp[3])], [Wp], tp, 1)
        m = VISE(basis, gauss(Float64, 8), [-0.51941, -0.47405, 2.8713])
        prob = PerturbedPendulum.lodeproblem([0.5], [0.0]; timespan = (0.0, 25.0),
            timestep = 0.5, parameters = PerturbedPendulum.default_parameters())
        statuses = []
        sol = integrate(prob, m; callback = (run, n, st) -> push!(statuses, st))[1]
        @test length(statuses) == 50
        @test all(st -> st.code == GeometricSolvers.SUCCESS, statuses)
        @test maximum(st -> st.fnorm, statuses) ≤ 1e-13
        @test sol.retcode == ReturnCode.Success
        q = collect(sol.q[:, 1])
        @test all(isfinite, q)
        @test q[2] != q[1]
    end

    # These four used to be defined *unqualified*, which created a shadowing
    # `NonlinearIntegrators.isexplicit` instead of extending the framework generic — so the
    # framework answered `missing` for all of them, including where the intent was a definite
    # `false`/`true`. Asserted through `GeometricIntegratorsBase` precisely so that a bare
    # definition cannot pass.
    @testset "traits reach the framework" begin
        m = vise_method()
        @test GeometricIntegratorsBase.isexplicit(m) === false
        @test GeometricIntegratorsBase.isimplicit(m) === true
        @test GeometricIntegratorsBase.issymmetric(m) === missing
        @test GeometricIntegratorsBase.issymplectic(m) === missing
    end
end
