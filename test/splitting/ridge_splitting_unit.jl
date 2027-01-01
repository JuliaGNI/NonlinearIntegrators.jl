# `RidgeSplitting` on Tao's nonseparable Hamiltonian H(q, p) = (q² + 1)(p² + 1)/2 from
# (q, p) = (-3, 0), on the level set H = 5, with a decomposition into five ridges.

using NonlinearIntegrators
using ForwardDiff: ForwardDiff
using GeometricBase: GeometricBase, order
using GeometricEquations: HODEProblem
using GeometricIntegrators: Gauss, McLachlan4, StrangA, StrangB, TripleJump, integrate
using GeometricIntegratorsBase: AbstractSplittingMethod, LieA, LieB, NoExtrapolation,
                                Strang,
                                default_extrapolation, isexplicit, isimplicit, issymmetric,
                                issymplectic, ishodemethod, needs_vectorfields
using LinearAlgebra: norm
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
nso_angles(T) = [(i - 1) * T(π) / 5 for i in 1:5]
nso_directions(T) = (θ = nso_angles(T); permutedims(hcat(cos.(θ), sin.(θ))))
function nso_coefficients(T)
    [binomial(4, k) * cos(θ)^(4 - k) * sin(θ)^k for k in 0:4, θ in nso_angles(T)] \
    T[0, 0, 1 // 2, 0, 0]
end

const nso_W = nso_directions(Float64)
const nso_α = nso_coefficients(Float64)

nso_ridge(i, u) = 1 / 10 + u^2 / 5 + nso_α[i] * u^4
nso_dridge(i, u) = 2u / 5 + 4 * nso_α[i] * u^3

# the ridge splitting of the test Hamiltonian with its data in the type T
function nso_method(T, splitting)
    α = nso_coefficients(T)
    RidgeSplitting(nso_directions(T), (i, u) -> 2u / 5 + 4 * α[i] * u^3, splitting)
end

state(sol, n) = vcat(sol.q[n], sol.p[n])
final(sol) = state(sol, lastindex(sol.q))

# one step of `method` from z = (q, p) with the time step h
function onestep(method, z, h)
    state(
        integrate(
            nso_problem(; timespan = (zero(h), h), timestep = h, q₀ = z[1:1], p₀ = z[2:2]), method),
        1)
end

# Jacobian of one step by central differences
function jacobian(method, z, h; ε = 1e-6)
    reduce(hcat,
        [(onestep(method, z + ε * e, h) - onestep(method, z - ε * e, h)) / (2ε)
         for e in ([1.0, 0.0], [0.0, 1.0])])
end

const J = [0.0 1.0; -1.0 0.0]

symplecticity_defect(method, z, h) = (Dψ = jacobian(method, z, h); norm(Dψ' * J * Dψ - J))

# a splitting method that does not say whether it is symmetric
struct UnknownSymmetry <: AbstractSplittingMethod end
function GeometricBase.coefficients(::UnknownSymmetry, r::Int, ::Type{T} = Float64) where {T}
    collect(1:r), ones(T, r)
end

@testset "RidgeSplitting" begin
    strang = RidgeSplitting(nso_W, nso_dridge)
    triplejump = RidgeSplitting(nso_W, nso_dridge, TripleJump())

    @testset "Traits" begin
        @test strang.splitting === Strang()
        @test order(strang) == 2
        @test order(triplejump) == 4
        @test isexplicit(strang)
        @test !isimplicit(strang)
        @test ishodemethod(strang)
        @test issymplectic(strang)
        @test isexplicit(RidgeSplitting)
        @test issymplectic(RidgeSplitting)
        @test issymmetric(strang) === true
        @test issymmetric(triplejump) === true
        @test issymmetric(RidgeSplitting(nso_W, nso_dridge, LieA())) === false
        @test issymmetric(RidgeSplitting(nso_W, nso_dridge, UnknownSymmetry())) === missing
        @test default_extrapolation(strang) === NoExtrapolation()
        @test needs_vectorfields(strang) === false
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
        @test_throws r"^ArgumentError: W needs at least one direction" RidgeSplitting(
            ones(2, 0), nso_dridge)
        @test_throws DimensionMismatch integrate(nso_problem(), RidgeSplitting(ones(4, 2), nso_dridge))
        # StrangA and StrangB split into two pieces only
        @test_throws ArgumentError RidgeSplitting(nso_W, nso_dridge, StrangA())
        @test_throws ArgumentError RidgeSplitting(nso_W, nso_dridge, StrangB())
        @test RidgeSplitting(nso_W[:, 1:2], nso_dridge, StrangA()) isa RidgeSplitting
        # the weights have a real floating-point type
        @test_throws r"^ArgumentError: the type of the weights must be a concrete floating-point type" RidgeSplitting(
            complex(nso_W), nso_dridge)
    end

    # adjacent stages of one ridge are merged and stages of weight zero dropped; each ridge keeps
    # its total weight 1, so the step is still a consistent composition
    @testset "Stages in $T" for T in (Float32, Float64, BigFloat)
        for (splitting, nstages) in ((LieA(), 5), (LieB(), 5), (Strang(), 9),
            (McLachlan4(), 41), (TripleJump(), 25))
            m = nso_method(T, splitting)
            @test length(m.f) == length(m.c) == nstages
            @test eltype(m.c) === T
            @test all(!iszero, m.c)
            @test all(m.f[1:(end - 1)] .≠ m.f[2:end])
            @test all(abs(sum(m.c[m.f .== i]) - 1) ≤ 16 * eps(T) for i in 1:5)
        end
    end

    @testset "One direction and integer directions" begin
        for splitting in (LieA(), LieB(), Strang())
            m = RidgeSplitting(nso_W[:, 1:1], nso_dridge, splitting)
            @test m.f == [1]
            @test m.c == [1]
        end
        m = RidgeSplitting([1 0; 0 1], (i, u) -> u)
        @test eltype(m.c) === Float64
        @test m.f == [1, 2, 1]
        @test m.c == [0.5, 1.0, 0.5]
    end

    # the weights do not depend on the directions, so they carry no partial derivatives
    @testset "Directions of dual numbers over Float32" begin
        W = nso_directions(Float32)
        for splitting in (Strang(), TripleJump())
            m = RidgeSplitting(ForwardDiff.Dual.(W, one(Float32)), nso_dridge, splitting)
            @test eltype(m.c) === Float32
            @test m.c == RidgeSplitting(W, nso_dridge, splitting).c
        end
    end

    # the final state after ten steps as a function of the second entry of the third direction;
    # the central difference has a truncation error of order δ² = 10⁻⁴⁰ and a rounding error of
    # order eps(BigFloat) / δ ≈ 10⁻⁵⁷
    @testset "Derivative with respect to a direction in $T" for T in (Float64, BigFloat)
        function final_state(x::S, ::Type{R}) where {S, R}
            W = S.(nso_directions(R))
            W[2, 3] = x
            α = nso_coefficients(R)
            h = R(1) / 50
            problem = nso_problem(; timespan = (zero(h), 10h), timestep = h,
                q₀ = S[-3], p₀ = S[0])
            sol = integrate(problem,
                RidgeSplitting(W, (i, u) -> 2u / 5 + 4 * α[i] * u^3, Strang()))
            @test lastindex(sol.q) == 10
            final(sol)
        end

        derivative = ForwardDiff.derivative(x -> final_state(x, T), nso_directions(T)[2, 3])
        x = nso_directions(BigFloat)[2, 3]
        δ = big"1e-20"
        reference = (final_state(x + δ, BigFloat) - final_state(x - δ, BigFloat)) / (2δ)

        @test eltype(derivative) === T
        @test norm(derivative - reference) ≤ 1e-10 * norm(reference)
    end

    # a symmetric method undoes a step with h by a step with -h
    @testset "Reversed step in $T" for T in (Float32, Float64, BigFloat)
        z = T[-3, 0]
        h = T(1) / 50
        for splitting in (Strang(), TripleJump(), LieA())
            m = nso_method(T, splitting)
            z₁ = onestep(m, z, h)
            @test eltype(z₁) === T
            defect = norm(onestep(m, z₁, -h) - z)
            @test issymmetric(m) ? defect ≤ 64 * eps(T) : defect > 1e4 * eps(T)
        end
    end

    # H = (q² + p²)/2 with the coordinate axes as directions: each stage of weight c is a shear
    # matrix, and the weights of the triple jump follow from γ = 1 / (2 - ∛2)
    @testset "One step as a product of shears in $T" for T in (Float32, Float64, BigFloat)
        h = T(1) / 10
        z = [one(T), T(1) / 2]
        v(v, t, q, p, params) = (v[1] = p[1]; nothing)
        f(f, t, q, p, params) = (f[1] = -q[1]; nothing)
        hamiltonian(t, q, p, params) = (q[1]^2 + p[1]^2) / 2
        problem = HODEProblem(v, f, hamiltonian, (zero(T), h), h, z[1:1], z[2:2])
        sol = integrate(problem, RidgeSplitting(T[1 0; 0 1], (i, u) -> u, TripleJump()))

        kick(c) = [one(T) zero(T); -c*h one(T)]
        drift(c) = [one(T) c*h; zero(T) one(T)]
        γ = 1 / (2 - cbrt(T(2)))
        strang_step(c) = kick(c / 2) * drift(c) * kick(c / 2)
        reference = strang_step(γ) * strang_step(1 - 2γ) * strang_step(γ) * z

        @test eltype(sol.q[end]) === eltype(sol.p[end]) === T
        @test norm(final(sol) - reference) ≤ 16 * eps(T)
    end

    # the method reads the directions and the profiles only
    @testset "No evaluation of the vector fields" begin
        calls_v, calls_f = Ref(0), Ref(0)
        v(args...) = (calls_v[] += 1; nso_v(args...))
        f(args...) = (calls_f[] += 1; nso_f(args...))
        problem = HODEProblem(v, f, nso_hamiltonian, (0.0, 1.0), 0.01, [-3.0], [0.0])
        sol = integrate(problem, strang)
        @test lastindex(sol.q) == 100
        @test calls_v[] == 0
        @test calls_f[] == 0
        @test final(sol) == final(integrate(nso_problem(; timespan = (0.0, 1.0)), strang))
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
end
