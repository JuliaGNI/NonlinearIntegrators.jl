# `NestedSymbolicBasis` from one shared chain and from one chain per degree of freedom, and `VISE`
# on its one flat parameter vector `θ`.
#
# The oracle is `CoupledHarmonicOscillator` with the coupling `k = 0`: two independent oscillators
# with `ω₁ = √(k₁ / m₁) ≠ ω₂ = √(k₂ / m₂)` and the solution `q₀_d cos(ω_d t)` for `p₀ = 0`. The
# chain `t ↦ L cos(a t + b)` spans it at `a = ω`, `b = 0`, `L = Diagonal(q₀)`, so a run started
# there is exact up to the residual floor of the step solve. The action-gradient testset checks the
# residual away from the solution, on the coupled problem (`k = 1`), and one testset of the per-DOF
# chains solves the coupled problem and checks that each coordinate moves on each step.

using Test
using NonlinearIntegrators
include(joinpath(@__DIR__, "..", "helpers", "testsetup.jl"))
using LinearAlgebra: Diagonal, dot, norm
import NonlinearIntegrators: GeometricSolvers

const CHO = CoupledHarmonicOscillator

function shared_chain()
    AbstractNeuralNetworks.nested_symbolic_pr(1, (cos, cos); degree = 1,
        use_bias = true, out_dim = 2, readout_bias = false, channels = (1, 2))
end
function dof_chain()
    AbstractNeuralNetworks.nested_symbolic_pr(1, (cos,); degree = 1,
        use_bias = true, readout_bias = false)
end

# The parameters of `chain` at the element type `T`: a flat vector drawn untyped from a fixed
# seed, rounded to `T`, and put into the layout of `flatten`. The zero initializer gives the
# layout and draws no random number.
function chain_params(chain, ::Type{T}, seed) where {T}
    ps₀ = AbstractNeuralNetworks.NeuralNetwork(chain, T;
        initializer = AbstractNeuralNetworks.ZeroInitializer()).params
    _, layout = NeuralNetworkParameters.flatten(ps₀)
    θ = T.(randn(Random.Xoshiro(seed), AbstractNeuralNetworks.parameterlength(chain)))
    NeuralNetworkParameters.unflatten(layout, θ)
end

decoupled_parameters(::Type{T}) where {T} = merge(CHO.default_parameters(T), (k = zero(T),))
frequencies(params) = [sqrt(params.k₁ / params.m₁), sqrt(params.k₂ / params.m₂)]
const Q₀ = [1.0, 0.5]

# The exact start of the shared chain: `a = ω`, `b = 0`, `L = Diagonal(q₀)`, flattened in the
# order of `flatten(ps)`.
function shared_start(::Type{T}) where {T}
    ω = frequencies(decoupled_parameters(Float64))
    ps = chain_params(shared_chain(), T, 1)
    ps.L2.W .= reshape(ω, 2, 1)
    ps.L2.b .= 0
    ps.L4.W .= Diagonal(Q₀)
    first(NeuralNetworkParameters.flatten(ps))
end

# The exact start of the per-DOF chains: chain `d` at `a = ω_d`, `b = 0`, `L = q₀_d`.
function dof_start(::Type{T}) where {T}
    ω = frequencies(decoupled_parameters(Float64))
    blocks = map(1:2) do d
        ps = chain_params(dof_chain(), T, d)
        ps.L2.W .= ω[d]
        ps.L2.b .= 0
        ps.L4.W .= Q₀[d]
        first(NeuralNetworkParameters.flatten(ps))
    end
    reduce(vcat, blocks)
end

function decoupled_problem(::Type{T}, nsteps) where {T}
    CHO.lodeproblem(T.(Q₀), zeros(T, 2); timespan = (zero(T), T(0.1) * nsteps),
        timestep = T(0.1), parameters = decoupled_parameters(T))
end

function exact_decoupled(t)
    ω = frequencies(decoupled_parameters(Float64))
    Q₀ .* cos.(ω .* t)
end

# A record of statuses that no step has written: `STALLED` with `iterations = -1`, which no solve
# returns, as in `integration/step_outcome.jl`.
function unwritten_record(::Type{T}, n) where {T}
    S = GeometricSolvers.SolverStatus{T}
    fields = map(fieldnames(S)) do name
        name === :code ? GeometricSolvers.STALLED :
        name === :iterations ? Int32(-1) : zero(fieldtype(S, name))
    end
    fill(S(fields...), n)
end
written_success(s) = s.code == GeometricSolvers.SUCCESS && s.iterations >= 1

end_bound(::Type{Float64}) = 1e-12
end_bound(::Type{Float32}) = 1e-5

function run_decoupled(basis, init_w, ::Type{T}, nsteps) where {T}
    record = unwritten_record(T, nsteps)
    sol, _, _ = integrate(decoupled_problem(T, nsteps), VISE(basis, gauss(T, 4), init_w);
        record)
    sol, record
end

@testset "NestedSymbolicBasis from a shared chain ($T)" for T in TEST_TYPES
    chain = shared_chain()
    basis = NestedSymbolicBasis{T}(chain)
    @test basis isa CompactBasisFunctions.Basis{T}
    @test basis.D == 2
    @test basis.S == 8

    @testset "the decoupled oscillator over $nsteps step(s)" for nsteps in (1, 5)
        sol, record = run_decoupled(basis, shared_start(T), T, nsteps)
        qend = sol.q[end]
        @test eltype(qend) == T
        @test all(written_success, record)
        @test norm(Float64.(qend) - exact_decoupled(0.1 * nsteps), Inf) < end_bound(T)
    end

    @testset "θ follows the flat order of the chain's parameters" begin
        ps = chain_params(chain, T, 11)
        θ, _ = NeuralNetworkParameters.flatten(ps)
        rng = Random.Xoshiro(17)
        for t in T.((0.0, 0.3, -1.7))
            q = basis.oop.q(θ, t)
            @test eltype(q) == T
            @test isapprox(q, chain([t], ps); rtol = 8 * eps(T))
        end

        # The readout block enters `q` linearly, the inner affine block does not.
        part = AbstractNeuralNetworks.parameter_partition(chain, ps)
        @test part == (nonlinear = 1:4, linear = 5:8)
        t = T(0.7)
        function second_difference(block)
            e = zeros(T, length(θ))
            e[block] .= T.(rand(rng, length(block)) .+ 0.5)
            q₊, q₀, q₋ = basis.oop.q(θ + e, t), basis.oop.q(θ, t), basis.oop.q(θ - e, t)
            norm(q₊ + q₋ - 2q₀) / (norm(q₊) + norm(q₋) + 2norm(q₀))
        end
        @test second_difference(part.linear) ≤ 8 * eps(T)
        @test second_difference(part.nonlinear) > 1e-3
    end

    @testset "the compiled functions keep the element type" begin
        θ = T.(randn(Random.Xoshiro(3), basis.S))
        t = T(0.4)
        @test eltype(basis.oop.q(θ, t)) == T
        @test eltype(basis.oop.v(θ, t)) == T
        @test eltype(basis.oop.dqdθ(θ, t)) == T
        @test eltype(basis.oop.dvdθ(θ, t)) == T
        @test size(basis.oop.dqdθ(θ, t)) == (2, 8)
        @test size(basis.oop.dvdθ(θ, t)) == (2, 8)
        # the derivatives against ForwardDiff through the compiled `q`
        @test isapprox(
            basis.oop.v(θ, t), ForwardDiff.derivative(s -> basis.oop.q(θ, s), t);
            rtol = 100 * eps(T))
        @test isapprox(
            basis.oop.dqdθ(θ, t), ForwardDiff.jacobian(w -> basis.oop.q(w, t), θ);
            rtol = 100 * eps(T))
        @test isapprox(
            basis.oop.dvdθ(θ, t), ForwardDiff.jacobian(w -> basis.oop.v(w, t), θ);
            rtol = 100 * eps(T))
    end
end

# `b[1:S]` is the gradient of the discrete action
# `p̃ · q(θ, tₙ₊₁) − p̄ · q(θ, tₙ) − h Σ_j b_j L(Q_j(θ), V_j(θ))`, and `b[S + d] = q̄_d − q_d(θ, tₙ)`.
# Evaluated on the coupled problem, at a `θ` away from the solution with every entry nonzero.
@testset "the residual is the gradient of the discrete action ($T)" for T in TEST_TYPES
    basis = NestedSymbolicBasis{T}(shared_chain())
    S, D = basis.S, basis.D
    params = CHO.default_parameters(T)
    h = T(0.1)
    prob = CHO.lodeproblem(
        T[1.0, 0.5], T[0.2, -0.1]; timespan = (zero(T), h), timestep = h,
        parameters = params)
    method = VISE(basis, gauss(T, 4), shared_start(T))
    int = GeometricIntegrator(prob, method)

    rng = Random.Xoshiro(42)
    θ = T.(0.5 .+ rand(rng, S)) .* T.(rand(rng, (-1, 1), S))
    p̃ = T.(randn(rng, D))
    q̄ = T.(randn(rng, D))
    p̄ = T.(randn(rng, D))
    tₙ = T(0.3)
    x = [θ; p̃]
    b = similar(x)
    GeometricIntegratorsBase.residual!(b, x, (t = tₙ + h, q = q̄, p = p̄), params, int)

    bq, c = method.b, method.c
    function action(w)
        A = dot(p̃, basis.oop.q(w, tₙ + h)) - dot(p̄, basis.oop.q(w, tₙ))
        for j in eachindex(bq, c)
            tj = tₙ + c[j] * h
            A -= h * bq[j] *
                 CHO.lagrangian(tj, basis.oop.q(w, tj), basis.oop.v(w, tj), params)
        end
        A
    end
    g = ForwardDiff.gradient(action, θ)

    @test eltype(b) == T
    @test all(!iszero, θ)
    # Over the draws of `Xoshiro(1:200)` in place of `Xoshiro(42)`, Julia 1.13.5 with
    # `--check-bounds=auto`, the worst `‖b − g‖ / max(‖b‖, ‖g‖)` is 2.63 eps (Float64) and
    # 1.86 eps (Float32); the bound keeps a margin of 3.
    @test isapprox(b[1:S], g; rtol = 8 * eps(T))
    @test isapprox(b[(S + 1):(S + D)], q̄ - basis.oop.q(θ, tₙ); rtol = 8 * eps(T))
end

@testset "NestedSymbolicBasis from one chain per degree of freedom ($T)" for T in TEST_TYPES
    basis = NestedSymbolicBasis{T}(dof_chain(), dof_chain())
    @test basis.D == 2
    @test basis.S == 6
    shared = NestedSymbolicBasis{T}(shared_chain())

    @testset "the decoupled oscillator over $nsteps step(s)" for nsteps in (1, 5)
        sol, record = run_decoupled(basis, dof_start(T), T, nsteps)
        qend = sol.q[end]
        @test eltype(qend) == T
        @test all(written_success, record)
        @test norm(Float64.(qend) - exact_decoupled(0.1 * nsteps), Inf) < end_bound(T)
        if T == Float64
            sol_shared, _ = run_decoupled(shared, shared_start(T), T, nsteps)
            @test norm(qend - sol_shared.q[end], Inf) < 1e-12
        end
    end

    # The coupled problem (`k = 1`), whose exact flow moves both coordinates on every step. The
    # block of chain 2 goes to `a = b = 0`, where `∂q₂/∂a` and `∂q₂/∂b` vanish, and `q₂` stops.
    # Each coordinate follows the flow: on each step it lies within half of the exact
    # displacement of `q₂` on step 1, 1.07e-3, from the implicit midpoint rule of the step 1e-3,
    # whose error of at most 5e-9 lies far below. A `q₂` that stops, or that moves away from the
    # flow, is farther away.
    @testset "each coordinate of the coupled oscillator follows the flow on each step" begin
        nsteps = 2
        prob = CHO.lodeproblem(T.(Q₀), zeros(T, 2); timespan = (zero(T), T(0.1) * nsteps),
            timestep = T(0.1), parameters = CHO.default_parameters(T))
        sol, _, _ = integrate(prob, VISE(basis, gauss(T, 4), dof_start(T)))
        ref = integrate(
            CHO.lodeproblem(Q₀, zeros(2); timespan = (0.0, 0.1 * nsteps), timestep = 0.001,
                parameters = CHO.default_parameters(Float64)),
            GeometricIntegratorsBase.ImplicitMidpoint())
        qref(n) = ref.q[100n]
        bound = abs(qref(1)[2] - qref(0)[2]) / 2
        follows(d) = all(n -> abs(sol.q[n][d] - qref(n)[d]) < bound, 1:nsteps)
        @test follows(1)
        @test_broken follows(2)  # issue #157, KNOWN_ISSUES.md K53
    end

    @testset "θ is the concatenation of the chains' flat vectors" begin
        chains = (dof_chain(), dof_chain())
        pss = map((ch, seed) -> chain_params(ch, T, seed), chains, (12, 13))
        θ = reduce(vcat, map(ps -> first(NeuralNetworkParameters.flatten(ps)), pss))
        t = T(0.3)
        q = basis.oop.q(θ, t)
        @test eltype(q) == T
        @test isapprox(q[1], only(chains[1]([t], pss[1])); rtol = 8 * eps(T))
        @test isapprox(q[2], only(chains[2]([t], pss[2])); rtol = 8 * eps(T))
    end

    @testset "each output moves only with its own block" begin
        θ = T.(0.5 .+ rand(Random.Xoshiro(5), basis.S))
        t = T(0.3)
        for J in (basis.oop.dqdθ(θ, t), basis.oop.dvdθ(θ, t))
            @test eltype(J) == T
            @test all(iszero, J[1, 4:6])
            @test all(iszero, J[2, 1:3])
            @test all(!iszero, J[1, 1:3])
            @test all(!iszero, J[2, 4:6])
        end
    end
end

@testset "the bases and VISE refuse a wrong shape" begin
    T = Float64
    @test_throws r"^ArgumentError: NestedSymbolicBasis: the chain has input dimension 2" NestedSymbolicBasis{T}(
        AbstractNeuralNetworks.nested_symbolic_pr(2, (cos,)))
    @test_throws r"^ArgumentError: NestedSymbolicBasis: the basis has 0 parameters" NestedSymbolicBasis{T}(
        AbstractNeuralNetworks.Chain(AbstractNeuralNetworks.PolynomialLayer(1, 1)))
    @test_throws r"^ArgumentError: NestedSymbolicBasis: chain 1 has 0 parameters" NestedSymbolicBasis{T}(
        AbstractNeuralNetworks.Chain(AbstractNeuralNetworks.PolynomialLayer(1, 1)),
        AbstractNeuralNetworks.Chain(AbstractNeuralNetworks.PolynomialLayer(1, 1)))
    # one parameterless chain beside a normal one: θ cannot move that degree of freedom
    @test_throws r"^ArgumentError: NestedSymbolicBasis: chain 2 has 0 parameters" NestedSymbolicBasis{T}(
        dof_chain(),
        AbstractNeuralNetworks.Chain(AbstractNeuralNetworks.PolynomialLayer(1, 1)))
    @test_throws r"^ArgumentError: NestedSymbolicBasis: 0 chains given" NestedSymbolicBasis{T}()
    @test_throws r"^ArgumentError: NestedSymbolicBasis: chain 2 has input dimension 1 and output dimension 2" NestedSymbolicBasis{T}(
        dof_chain(), shared_chain())
    @test_throws r"^ArgumentError: NestedSymbolicBasis: chain 1 has input dimension 2 and output dimension 1" NestedSymbolicBasis{T}(
        AbstractNeuralNetworks.nested_symbolic_pr(2, (cos,)), dof_chain())

    @variables tvar
    @variables Wv[1:3]
    q_expr = Wv[1] * cos(Wv[2] * tvar + Wv[3])
    @test_throws r"^ArgumentError: NestedSymbolicBasis: 2 expressions for D = 1" NestedSymbolicBasis{T}(
        [q_expr, q_expr], [Wv], tvar, 1)
    @test_throws r"^ArgumentError: NestedSymbolicBasis: 1 weight arrays for D = 2" NestedSymbolicBasis{T}(
        [q_expr, q_expr], [Wv], tvar, 2)
    # one weight array for two degrees of freedom would make one block of θ serve both
    @test_throws r"^ArgumentError: NestedSymbolicBasis: the weight arrays share a symbol" NestedSymbolicBasis{T}(
        [q_expr, q_expr], [Wv, Wv], tvar, 2)

    basis = NestedSymbolicBasis{T}(shared_chain())
    @test_throws r"^ArgumentError: VISE: init_w has 7 entries; the basis has S = 8 parameters" VISE(
        basis, gauss(T, 4), zeros(T, 7))
    @test_throws r"^ArgumentError: VISE: init_w has 9 entries; the basis has S = 8 parameters" VISE(
        basis, gauss(T, 4), zeros(T, 9))

    # a basis of two outputs on a problem of one degree of freedom
    prob = HarmonicOscillator.lodeproblem(
        [0.5], [0.0]; timespan = (0.0, 0.1), timestep = 0.1,
        parameters = HarmonicOscillator.default_parameters(Float64))
    @test_throws r"^DimensionMismatch: VISECache: the problem has dimension 1; the basis has D = 2 outputs" GeometricIntegrator(
        prob, VISE(basis, gauss(T, 4), shared_start(T)))
end
