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

    # The start of the step solve: `init_w` on the first step and wherever the previous step's
    # θ lies more than 1 from `init_w` in norm, else the previous step's θ.
    @testset "the restart rule" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.3), timestep = 0.1, parameters = params)
        vise = vise_method()
        int = GeometricIntegrator(prob, vise)
        w₀ = vise.init_w
        S = length(w₀)
        x = GeometricIntegratorsBase.nlsolution(int)
        int_x = GeometricIntegratorsBase.cache(int).int_x
        state(t) = (t = t, q = [0.5 * cos(sqrt(0.5) * t)],
            p = [-0.5 * sqrt(0.5) * sin(sqrt(0.5) * t)])
        start(t) = (
            GeometricIntegratorsBase.initial_guess!(state(t), nothing, params, int);
            x[1:S])

        near, far = w₀ .+ [0.3, -0.2, 0.1], w₀ .+ [0.9, -0.6, 0.3]
        @test 0 < norm(near - w₀) < 1 < norm(far - w₀)
        for (t, previous, expected) in ((0.2, near, near), (0.2, far, w₀),
            (0.1, near, w₀), (0.1, far, w₀))
            int_x .= previous
            @test start(t) == expected
        end
    end

    # the default solver: GeometricSolvers' `Newton` with the rank-revealing step of the network
    # integrators, an SVD cut at `eps(Float64)^(2/3)` and a backtracking line search, no shift, a
    # cap of 1000 steps and the `f_abstol` of 450 `eps(Float64)`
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
        @test s.options.f_abstol == 450 * eps(Float64)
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
        @test maximum(st -> st.fnorm, statuses) ≤ 450 * eps(Float64)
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
