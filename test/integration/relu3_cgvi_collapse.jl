# Equivalence of the minimal-width ReLU³ shallow-network variational integrator and the cubic
# polynomial Galerkin variational integrator (`CGVINodal` / `CGVI` on four nodes).
#
# Four `ReLU³` neurons whose knots fall outside the normalised step interval `[0, 1]` are four
# pure cubics on `[0, 1]`, so their span is `ℙ₃` — the exact trial space of cubic Galerkin
# integrators. Because the discrete action depends only on the ansatz space and not on its
# parametrisation, the discrete Euler–Lagrange equations have the same solution, independently of
# the Gauss–Legendre quadrature order `R ≥ 4` (which integrates the cubic-ansatz action exactly).
#
# Controls that break either hypothesis must fail the same trajectory-agreement bound:
# - increasing the width to `S = 5` widens the trial space beyond `ℙ₃` (with `R = 8` resolving
#   the interior kink);
# - replacing `ReLU³` with `tanh` at the same width `S = 4` leaves the polynomial space.

using Test
using NonlinearIntegrators
using GeometricIntegrators: CGVI, CGVINodal
include(joinpath(@__DIR__, "..", "helpers", "testsetup.jl"))

@testset "ReLU³ S = 4 collapses to cubic Galerkin (CGVINodal)" begin
    # Non-unit mass, stiffness and non-zero initial momentum, with `ω = √0.5` so `ω h ≈ 0.707`
    # lies in the converging range at `h = 1.0`.
    params = (m = 1.7, k = 0.85, ω = sqrt(0.85 / 1.7))
    q₀ = [0.6]
    p₀ = [0.35]
    h = 1.0
    nsteps = 20
    T = nsteps * h

    prob = HarmonicOscillator.lodeproblem(q₀, p₀;
        timespan = (0.0, T), timestep = h, parameters = params)

    quad4 = gauss(Float64, 4)
    lobatto4 = QuadratureRules.LobattoLegendreQuadrature(Float64, 4)
    cgvi_nodal = CGVINodal(Lagrange(QuadratureRules.nodes(lobatto4)), quad4)
    cgvi = CGVI(Lagrange(QuadratureRules.nodes(quad4)), quad4)

    sol_nodal = integrate(prob, cgvi_nodal)
    sol_cgvi = integrate(prob, cgvi)

    @test sol_nodal.retcode == ReturnCode.Success
    @test sol_nodal.stats.naccept == nsteps

    q_nodal = collect(sol_nodal.q[:, 1])
    p_nodal = collect(sol_nodal.p[:, 1])
    q_cgvi = collect(sol_cgvi.q[:, 1])
    p_cgvi = collect(sol_cgvi.p[:, 1])

    @test all(isfinite, q_nodal) && all(isfinite, p_nodal)
    @test q_nodal[end] != q_nodal[1]
    @test p_nodal[end] != p_nodal[1]

    # Collapse tolerance derived from the solver residual floor over `nsteps` steps: `ShallowNet`'s
    # default `f_abstol` in `Float64` is `6e-13` (and `ShallowNetReversible`'s is `5e-13`;
    # `CGVINodal`'s is `8 eps(Float64)`). Accumulated over `nsteps = 20` steps of a linear
    # oscillator, two methods solving the same discrete Euler–Lagrange equations agree within
    # `nsteps * 6e-13 = 1.2e-11`, far below the step discretisation error (`~5e-6`).
    tol = nsteps * 6e-13

    # Both polynomial Galerkin formulations share the same trial space and quadrature rule.
    @test maximum(abs, q_cgvi .- q_nodal) < tol
    @test maximum(abs, p_cgvi .- p_nodal) < tol

    # The discretisation error of `CGVINodal` against the exact flow sits orders of magnitude
    # above `tol`, so agreement within `tol` checks collapse to `CGVINodal` rather than proximity
    # to the analytic solution.
    ts = collect(0.0:h:T)
    q_exact = [HarmonicOscillator.exact_solution_q(t, q₀[1], p₀[1], 0.0, params)
               for t in ts]
    p_exact = [HarmonicOscillator.exact_solution_p(t, q₀[1], p₀[1], 0.0, params)
               for t in ts]
    @test maximum(abs, q_nodal .- q_exact) > tol
    @test maximum(abs, p_nodal .- p_exact) > tol

    net_s4 = build_shallownet_basis(Float64; S = 4)

    @testset "ShallowNet S = 4, ReLU³, R = $R" for R in (4, 8)
        method = ShallowNet(net_s4, gauss(Float64, R); shallow_kw(Float64)...)
        sol, _ = integrate(prob, method)

        @test sol.retcode == ReturnCode.Success
        assert_no_upcast(sol.q, Float64)
        assert_no_upcast(sol.p, Float64)

        q = collect(sol.q[:, 1])
        p = collect(sol.p[:, 1])
        @test maximum(abs, q .- q_nodal) < tol
        @test maximum(abs, p .- p_nodal) < tol
    end

    @testset "ShallowNetReversible S = 4, ReLU³, R = 8" begin
        method = ShallowNetReversible(net_s4, gauss(Float64, 8); shallow_kw(Float64)...)
        sol, _ = integrate(prob, method)

        @test sol.retcode == ReturnCode.Success
        assert_no_upcast(sol.q, Float64)
        assert_no_upcast(sol.p, Float64)

        q = collect(sol.q[:, 1])
        p = collect(sol.p[:, 1])
        @test maximum(abs, q .- q_nodal) < tol
        @test maximum(abs, p .- p_nodal) < tol
    end

    @testset "control: S = 5, ReLU³ departs from CGVINodal" begin
        net_s5 = build_shallownet_basis(Float64; S = 5)
        method = ShallowNet(net_s5, gauss(Float64, 8); shallow_kw(Float64)...)
        sol, _ = integrate(prob, method)

        @test sol.retcode == ReturnCode.Success
        assert_no_upcast(sol.q, Float64)
        assert_no_upcast(sol.p, Float64)

        q = collect(sol.q[:, 1])
        p = collect(sol.p[:, 1])
        @test all(isfinite, q) && all(isfinite, p)
        @test maximum(abs, q .- q_nodal) > tol
        @test maximum(abs, p .- p_nodal) > tol
    end

    @testset "control: S = 4, tanh departs from CGVINodal" begin
        net_tanh = ShallowNetBasis{Float64}(tanh, 4)
        method = ShallowNet(net_tanh, gauss(Float64, 8); shallow_kw(Float64)...)
        sol, _ = integrate(prob, method)

        assert_no_upcast(sol.q, Float64)
        assert_no_upcast(sol.p, Float64)

        q = collect(sol.q[:, 1])
        p = collect(sol.p[:, 1])
        @test all(isfinite, q) && all(isfinite, p)
        @test maximum(abs, q .- q_nodal) > tol
        @test maximum(abs, p .- p_nodal) > tol
    end
end
