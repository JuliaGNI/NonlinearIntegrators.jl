# An `EnsembleProblem` shares one integrator cache between its members. Each member must
# still be integrated with its own parameters: member 2 matches an independent run of the
# member-2 problem.

using Test
using NonlinearIntegrators
include(joinpath(@__DIR__, "..", "helpers", "testsetup.jl"))

using GeometricEquations: EnsembleProblem, equation

@testset "ensemble members keep their own parameters" begin
    T = Float64
    rows = Any[(r.name, r.make) for r in NETWORK_INTEGRATORS]
    push!(rows,
        ("VISE",
            T -> VISE(build_vise_basis(T), gauss(T, 8), T[-0.5, sqrt(T(0.5)), -T(pi) / 2])))

    tspan, h, q₀, p₀ = (0.0, 1.0), 0.1, [0.5], [0.0]
    p1 = (m = 1.0, k = 0.5, ω = sqrt(0.5))
    p2 = (m = 1.0, k = 4.0, ω = 2.0)
    prob1 = HarmonicOscillator.lodeproblem(q₀, p₀; timespan = tspan, timestep = h,
        parameters = p1)
    prob2 = HarmonicOscillator.lodeproblem(q₀, p₀; timespan = tspan, timestep = h,
        parameters = p2)
    ens = EnsembleProblem(equation(prob1), tspan, h,
        [(q = q₀, p = p₀), (q = q₀, p = p₀)], [p1, p2])

    qs(sol) = [x[1] for x in collect(sol.q[:, 1])]
    for (name, make) in rows
        @testset "$name" begin
            kw = (; regularization_factor = T(1e-5), max_iterations = MAX_NEWTON_ITERATIONS)
            sols = integrate(ens, make(T); kw...)
            ind = integrate(prob2, make(T); kw...)
            ind isa Tuple && (ind = first(ind))
            # The members differ, so a member that took the other's parameters is visible.
            @test !isapprox(qs(sols[1]), qs(sols[2]); rtol = 1e-3)
            # The same arithmetic on the same problem: equal up to a few ulps.
            @test isapprox(qs(sols[2]), qs(ind); rtol = 8 * eps(T))
        end
    end
end
