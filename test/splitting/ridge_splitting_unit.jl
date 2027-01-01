# `RidgeSplitting` on Tao's nonseparable Hamiltonian H(q, p) = (q² + 1)(p² + 1)/2 from
# (q, p) = (-3, 0), on the level set H = 5, with a decomposition into five ridges.

using NonlinearIntegrators
using GeometricBase: order
using GeometricEquations: HODEProblem
using GeometricIntegrators: Gauss, LieA, LieB, McLachlan4, Strang, StrangA, StrangB,
                            TripleJump,
                            integrate
using GeometricIntegratorsBase: GeometricIntegrator, integrate_step!, isexplicit,
                                isimplicit, issymplectic, ishodemethod
using LinearAlgebra: exp, norm
using Test

nso_hamiltonian(t, q, p, params) = (q[1]^2 + 1) * (p[1]^2 + 1) / 2
nso_v(v, t, q, p, params) = (v[1] = (q[1]^2 + 1) * p[1]; nothing)
nso_f(f, t, q, p, params) = (f[1] = -(p[1]^2 + 1) * q[1]; nothing)

function nso_problem(; timespan = (0.0, 10.0), timestep = 0.01, q₀ = [-3.0], p₀ = [0.0])
    HODEProblem(nso_v, nso_f, nso_hamiltonian, timespan, timestep, q₀, p₀)
end

# H = Σᵢ ϕᵢ(wᵢᵀ z) with wᵢ = (cos θᵢ, sin θᵢ), θᵢ = (i - 1)π/5 and ϕᵢ(u) = 1/10 + u²/5 + αᵢ u⁴:
# Σᵢ (wᵢᵀ z)² = 5|z|²/2 for these five directions, and the αᵢ solve the five equations for the
# coefficients of q⁴, q³p, q²p², qp³ and p⁴ in Σᵢ αᵢ (wᵢᵀ z)⁴ = q²p²/2.
const nso_θ = [(i - 1) * π / 5 for i in 1:5]
const nso_W = permutedims(hcat(cos.(nso_θ), sin.(nso_θ)))
const nso_α = [binomial(4, k) * cos(θ)^(4 - k) * sin(θ)^k for k in 0:4, θ in nso_θ] \
              [0.0, 0.0, 0.5, 0.0, 0.0]

nso_ridge(i, u) = 1 / 10 + u^2 / 5 + nso_α[i] * u^4
nso_dridge(i, u) = 2u / 5 + 4 * nso_α[i] * u^3

state(sol, n) = vcat(sol.q[n], sol.p[n])
final(sol) = state(sol, lastindex(sol.q))

# one step of `method` from z = (q, p) with the time step h
function onestep(method, z, h)
    state(
        integrate(
            nso_problem(; timespan = (0.0, h), timestep = h, q₀ = z[1:1], p₀ = z[2:2]), method), 1)
end

# Jacobian of one step by central differences
function jacobian(method, z, h; ε = 1e-6)
    reduce(hcat,
        [(onestep(method, z + ε * e, h) - onestep(method, z - ε * e, h)) / (2ε)
         for e in ([1.0, 0.0], [0.0, 1.0])])
end

const J = [0.0 1.0; -1.0 0.0]

symplecticity_defect(method, z, h) = (Dψ = jacobian(method, z, h); norm(Dψ' * J * Dψ - J))

@testset "RidgeSplitting" begin
    strang = RidgeSplitting(nso_W, nso_dridge)
    triplejump = RidgeSplitting(nso_W, nso_dridge, TripleJump())

    @testset "Traits" begin
        @test order(strang) == 2
        @test order(triplejump) == 4
        @test isexplicit(strang)
        @test !isimplicit(strang)
        @test ishodemethod(strang)
        @test issymplectic(strang)
        @test isexplicit(RidgeSplitting)
        @test !isimplicit(RidgeSplitting)
        @test issymplectic(RidgeSplitting)
    end

    @testset "Ridge decomposition of the test Hamiltonian" begin
        for z in ([-3.0, 0.0], [0.3, -1.7], [2.0, 1.5])
            @test sum(nso_ridge(i, nso_W[:, i]' * z) for i in 1:5) ≈
                  nso_hamiltonian(0.0, z[1:1], z[2:2], nothing) atol = 1e-12
        end
    end

    @testset "Argument checks" begin
        @test_throws r"^ArgumentError: the directions are the columns of W" RidgeSplitting(
            ones(3, 2), nso_dridge)
        @test_throws r"^ArgumentError: the directions are the columns of W" RidgeSplitting(
            zeros(0, 2), nso_dridge)
        @test_throws r"^ArgumentError: W needs at least one direction" RidgeSplitting(
            ones(2, 0), nso_dridge)
        @test_throws r"^DimensionMismatch: the directions have length 4, the phase space has dimension 2" integrate(
            nso_problem(), RidgeSplitting(ones(4, 2), nso_dridge))
        # StrangA and StrangB split into two pieces only
        @test_throws r"^ArgumentError: StrangA applies to exactly two directions" RidgeSplitting(
            nso_W, nso_dridge, StrangA())
        @test_throws r"^ArgumentError: StrangB applies to exactly two directions" RidgeSplitting(
            nso_W, nso_dridge, StrangB())
        @test RidgeSplitting(nso_W[:, 1:2], nso_dridge, StrangA()) isa RidgeSplitting
        @test RidgeSplitting(nso_W[:, 1:2], nso_dridge, StrangB()) isa RidgeSplitting
    end

    # adjacent stages of one ridge are merged and stages of weight zero dropped; each ridge keeps
    # its total weight 1, so the step is still a consistent composition
    @testset "Stages" begin
        for (splitting, nstages) in ((LieA(), 5), (LieB(), 5), (Strang(), 9),
            (McLachlan4(), 41), (TripleJump(), 25))
            m = RidgeSplitting(nso_W, nso_dridge, splitting)
            @test length(m.f) == nstages
            @test all(!iszero, m.c)
            @test all(m.f[1:(end - 1)] .≠ m.f[2:end])
            @test all(sum(m.c[m.f .== i]) ≈ 1 for i in 1:5)
        end
    end

    # the reference: Gauss(6) with Δt = 10⁻³ at T = 10
    zref = final(integrate(nso_problem(; timestep = 1e-3), Gauss(6)))

    # agreement with the implicit reference at Δt = 0.0025
    @testset "Agreement with Gauss(6)" begin
        prob = nso_problem(; timestep = 0.0025)
        @test norm(final(integrate(prob, strang)) - zref) < 2e-2
        @test norm(final(integrate(prob, triplejump)) - zref) < 4e-5
    end

    # the error of the final state at T = 10 falls by 2ᵖ per halving of Δt, p the order
    @testset "Order of convergence" begin
        timesteps = 10.0 ./ (1000 .* 2 .^ (0:3))
        for (method, p) in ((strang, 2), (triplejump, 4))
            errors = [norm(final(integrate(nso_problem(; timestep = Δt), method)) - zref)
                      for Δt in timesteps]
            @test all(isapprox.(log2.(errors[1:(end - 1)] ./ errors[2:end]), p; atol = 0.2))
        end
    end

    # the ridge splitting is symplectic in (q, p)
    @testset "Symplecticity of one step" begin
        for z in ([-3.0, 0.0], [0.5, 1.2], [1.0, -2.0])
            @test symplecticity_defect(strang, z, 0.1) < 1e-8
            @test symplecticity_defect(triplejump, z, 0.1) < 1e-8
        end
    end

    # the energy error stays bounded up to T = 1000, with no growth from the first half of the
    # run to the second, and its maximum falls as Δt², as for a symplectic method of order two;
    # the last check fails for a wrong flow, whose energy error does not fall with Δt
    @testset "Energy behaviour" begin
        H₀ = nso_hamiltonian(0.0, [-3.0], [0.0], nothing)
        function energy_errors(Δt)
            sol = integrate(nso_problem(; timespan = (0.0, 1000.0), timestep = Δt), strang)
            [abs(nso_hamiltonian(0.0, sol.q[n], sol.p[n], nothing) - H₀)
             for n in eachindex(sol.q)]
        end
        ΔH = energy_errors(0.025)
        n½ = length(ΔH) ÷ 2
        @test maximum(ΔH[(n½ + 1):end]) ≤ 1.01 * maximum(ΔH[1:n½])
        @test log2(maximum(ΔH) / maximum(energy_errors(0.0125))) ≈ 2 atol = 0.2
    end

    # multi-DOF phase space (d = 2): catches indexing errors between q and p components
    @testset "Multi-DOF (d = 2)" begin
        J₄ = [0.0 0.0 1.0 0.0;
              0.0 0.0 0.0 1.0;
              -1.0 0.0 0.0 0.0;
              0.0 -1.0 0.0 0.0]

        # single nonlinear ridge: the shear flow is exact for any step size h
        w₁ = [0.7, -1.3, 1.9, 0.5]
        W₁ = reshape(w₁, 4, 1)
        dϕ₁(i, u) = u + u^3
        v₁(v, t, q, p, params) = (v .= 0.0; nothing)
        f₁(f, t, q, p, params) = (f .= 0.0; nothing)
        h₁(t, q, p, params) = 0.0
        z₀ = [0.4, -0.8, 1.1, -0.3]
        h_step = 0.35
        prob₁ = HODEProblem(v₁, f₁, h₁, (0.0, h_step), h_step, z₀[1:2], z₀[3:4])
        sol₁ = integrate(prob₁, RidgeSplitting(W₁, dϕ₁))
        z_exact = z₀ + h_step * dϕ₁(1, w₁' * z₀) * (J₄ * w₁)
        @test vcat(sol₁.q[end], sol₁.p[end]) ≈ z_exact rtol = 8 * eps(Float64)

        # three nonseparable quadratic ridges: H(z) = 1/2 Σᵢ ωᵢ (wᵢᵀ z)² = 1/2 zᵀ A z
        W₃ = [0.7 -0.4 1.1;
              -1.2 0.8 0.3;
              0.5 1.3 -0.9;
              1.4 -0.6 0.7]
        ω = (0.7, 1.3, 2.1)
        A = sum(ω[i] * (W₃[:, i] * W₃[:, i]') for i in 1:3)
        dϕ₃(i, u) = ω[i] * u
        v₃(v, t, q, p, params) = (g = A * vcat(q, p); v .= g[3:4]; nothing)
        f₃(f, t, q, p, params) = (g = A * vcat(q, p); f .= -g[1:2]; nothing)
        h₃(t, q, p, params) = (z = vcat(q, p); 0.5 * (z' * A * z))
        T_end = 1.0
        z_ref = exp(T_end * J₄ * A) * z₀
        m₃ = RidgeSplitting(W₃, dϕ₃)
        dts = (0.1, 0.05, 0.025)
        errs = [let sol = integrate(
                        HODEProblem(v₃, f₃, h₃, (0.0, T_end), dt, z₀[1:2], z₀[3:4]), m₃)
                    norm(vcat(sol.q[end], sol.p[end]) - z_ref)
                end
                for dt in dts]
        @test all(isapprox.(log2.(errs[1:(end - 1)] ./ errs[2:end]), 2; atol = 0.05))
    end

    # mixed-precision W (Float64) with Float32 state keeps integrate_step! type-stable
    @testset "Mixed-precision type stability" begin
        prob32 = HODEProblem(nso_v, nso_f, nso_hamiltonian, (0.0f0, 0.1f0), 0.1f0,
            Float32[-3.0], Float32[0.0])
        int32 = GeometricIntegrator(prob32, strang)
        sol32 = (q = Float32[-3.0], p = Float32[0.0])
        @test (@inferred integrate_step!(sol32, nothing, nothing, int32)) === nothing
        ci = first(code_typed(integrate_step!,
            Tuple{typeof(sol32), Nothing, Nothing, typeof(int32)}))[1]
        @test isempty(filter(t -> t isa Union, ci.ssavaluetypes))
    end
end
