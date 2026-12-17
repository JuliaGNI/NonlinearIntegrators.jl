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

        # Explicit reset_threshold = 1.0 restores the bounded restart behaviour.
        vise_bounded = vise_method(; reset_threshold = 1.0)
        int_bounded = GeometricIntegrator(prob, vise_bounded)
        x_b = GeometricIntegratorsBase.nlsolution(int_bounded)
        int_x_b = GeometricIntegratorsBase.cache(int_bounded).int_x
        start_b(t) = (
            GeometricIntegratorsBase.initial_guess!(state(t), nothing, params, int_bounded);
            x_b[1:S])
        for (t, previous, expected) in ((0.2, near, near), (0.2, far, w₀), (0.1, near, w₀))
            int_x_b .= previous
            @test start_b(t) == expected
        end
    end

    @testset "extrapolation_substep and validation" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.5), timestep = 0.1, parameters = params)
        sol, _, _ = integrate(prob, vise_method(; extrapolation_substep = 2))
        qref = HarmonicOscillator.exact_solution_q(
            0.5, 0.5, 0.0, 0.0, HarmonicOscillator.default_parameters(Float64))
        @test abs(sol.q[end][1] - qref) < 1e-12
        @test_throws r"^ArgumentError: VISE: extrapolation_substep must be at least 1, got 0$" vise_method(;
            extrapolation_substep = 0)
        @test_throws r"^ArgumentError: VISE: reset_threshold must be non-negative \(or Inf\), got -1\.0$" vise_method(;
            reset_threshold = -1.0)
        @test_throws r"^ArgumentError: VISE: reset_threshold must be non-negative \(or Inf\), got NaN$" vise_method(;
            reset_threshold = NaN)
    end

    # the default solver: GeometricSolvers' `Newton` with the rank-revealing step of the network
    # integrators, an SVD cut at `√eps(Float64)` and a backtracking line search, no shift and a
    # cap of 1000 steps
    @testset "the default solver" begin
        prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
            timespan = (0.0, 0.1), timestep = 0.1, parameters = params)
        s = GeometricIntegratorsBase.solver(GeometricIntegrator(prob, vise_method()))
        @test s.method isa GeometricSolvers.Newton
        @test s.method.linsolve isa GeometricSolvers.SVDFactorization{Nothing}
        @test s.method.linsolve.rtol == sqrt(eps(Float64))
        @test s.method.globalization isa GeometricSolvers.Backtracking
        @test s.method.regularization == 0
        @test s.options.max_iterations == 1000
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
