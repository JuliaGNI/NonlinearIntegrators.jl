# Exact variational-gradient verification for `ShallowNetReversible` and
# `ShallowNetAutodiffReversible` (and their non-reversible siblings).
#
# Both reversible integrators pair neurons via W[2i] = -W[2i-1] and b[2i] = W[2i-1] + b[2i-1].
# This file verifies that `residual!` equals the exact discrete-action gradient computed by
# `ForwardDiff.gradient` on a non-separable nonlinear Lagrangian (`PerturbedPendulum` with
# non-unit parameters) and, for the reversible pair, on the coupled two-dimensional
# `CoupledHarmonicOscillator`, and preserves canonical symplecticity on converged solves.

using Test
using ForwardDiff
using LinearAlgebra
using GeometricIntegratorsBase
using GeometricIntegratorsBase: solutionstep, nlsolution, current, components!, residual!
using GeometricProblems: PerturbedPendulum
import GeometricProblems.CoupledHarmonicOscillator
using GeometricSolutions: GeometricSolution, timesteps
using NonlinearIntegrators
using QuadratureRules

_silu(z) = z / (one(z) + exp(-z))

# The ansatz at the normalised time `t` for every dimension, from the unknowns `x_in` in the
# layout of `components!`: per dimension `k`, entry `D * (i - 1) + k` of each block.
function _eval_shallownet_qv(x_in, t, q0, S::Int, D::Int, σ; bubble::Bool, rev::Bool)
    T = promote_type(eltype(x_in), typeof(t))
    q = zeros(T, D)
    v = zeros(T, D)
    for k in 1:D
        W2 = [x_in[D * (i - 1) + k] for i in 1:S]
        if rev
            half = S ÷ 2
            W1_ind = [x_in[D * (S + 1) + D * (i - 1) + k] for i in 1:half]
            b1_ind = [x_in[D * (S + 1 + half) + D * (i - 1) + k] for i in 1:half]
            W1 = [isodd(i) ? W1_ind[(i + 1) ÷ 2] : -W1_ind[i ÷ 2] for i in 1:S]
            b1 = [isodd(i) ? b1_ind[(i + 1) ÷ 2] : W1_ind[i ÷ 2] + b1_ind[i ÷ 2]
                  for i in 1:S]
        else
            W1 = [x_in[D * (S + 1) + D * (i - 1) + k] for i in 1:S]
            b1 = [x_in[D * (2 * S + 1) + D * (i - 1) + k] for i in 1:S]
        end
        nn = sum(W2[i] * σ(W1[i] * t + b1[i]) for i in 1:S)
        dnn = sum(W2[i] * W1[i] * ForwardDiff.derivative(σ, W1[i] * t + b1[i]) for i in 1:S)
        if bubble
            q1 = x_in[D * S + k]
            q[k] = (one(t) - t) * q0[k] + t * q1 + t * (one(t) - t) * nn
            v[k] = (q1 - q0[k]) + (one(t) - 2 * t) * nn + t * (one(t) - t) * dnn
        else
            q[k] = nn
            v[k] = dnn
        end
    end
    return q, v
end

@testset "Reversible shallow-net exact variational gradient" begin
    h = 0.45
    pendulum_params = (ω = 0.7, ϵ = 0.6, ϕ = 0.9)
    coupled_params = (m₁ = 2.0, m₂ = 1.3, k₁ = 1.5, k₂ = 0.3, k = 0.4)
    problems = (
        ("PerturbedPendulum", [0.43], [0.27],
            PerturbedPendulum.lodeproblem([0.43], [0.27]; timespan = (0.0, h),
                timestep = h, parameters = pendulum_params),
            pendulum_params, false),
        # two dimensions, coupled, for the per-dimension indexing of the mirrored rows
        ("CoupledHarmonicOscillator", [0.5, -0.3], [0.1, 0.4],
            CoupledHarmonicOscillator.lodeproblem([0.5, -0.3], [0.1, 0.4];
                timespan = (0.0, h), timestep = h, parameters = coupled_params),
            coupled_params, true)
    )
    quad = GaussLegendreQuadrature(4)
    c_nodes = QuadratureRules.nodes(quad)
    b_weights = QuadratureRules.weights(quad)

    for (prob_name, q0, p0, prob, params, reversible_only) in problems,
        (act_name, σ) in (("tanh", tanh), ("silu", _silu))

        l_fn = prob.functions.l
        D = length(q0)
        b_sym = ShallowNetBasis{Float64}(σ, 4)
        b_ad = ShallowNetBasis{Float64}(σ, 4; symbolic = false)

        configs = (
            ("ShallowNet", ShallowNet(b_sym, quad; dict_amount = 200), false, false),
            ("ShallowNetReversible",
                ShallowNetReversible(b_sym, quad; dict_amount = 200), false, true),
            ("ShallowNetAutodiff",
                ShallowNetAutodiff(b_ad, quad; dict_amount = 200), true, false),
            ("ShallowNetAutodiffReversible",
                ShallowNetAutodiffReversible(b_ad, quad; dict_amount = 200), true, true)
        )

        @testset "$(prob_name), activation = $(act_name)" begin
            for (name, meth, bubble, rev) in configs
                reversible_only && !rev && continue
                @testset "$(name)" begin
                    int = GeometricIntegrator(prob, meth)
                    sol = GeometricSolution(prob)
                    solstep = solutionstep(int, sol[0])
                    GeometricIntegratorsBase.reset!(solstep, timesteps(sol)[1])
                    s = current(solstep)

                    # Deterministic non-degenerate parameter point with nonzero weights and biases
                    nx = length(nlsolution(int))
                    x = [0.31 * sin(1.7 * i + 0.4) + 0.19 * cos(0.9 * i) for i in 1:nx]
                    R = zeros(nx)
                    components!(x, s, params, int)
                    residual!(R, s, params, int)

                    S = meth.basis.S
                    qv(x_in, t) = _eval_shallownet_qv(x_in, t, q0, S, D, σ; bubble, rev)
                    G_action(x_in) = begin
                        A = sum(
                            h * b_weights[j] *
                            l_fn(h * c_nodes[j], qv(x_in, c_nodes[j])[1],
                                qv(x_in, c_nodes[j])[2] ./ h, params)
                        for j in eachindex(c_nodes))
                        bubble && return A
                        p1 = [x_in[D * S + k] for k in 1:D]
                        return dot(p1, qv(x_in, one(eltype(x_in)))[1]) -
                               dot(p0, qv(x_in, zero(eltype(x_in)))[1]) - A
                    end

                    # The rows of the endpoint unknown are not a parameter gradient.
                    g_exact = ForwardDiff.gradient(G_action, x)
                    idx = setdiff(1:nx, (D * S + 1):(D * S + D))
                    # Both sides evaluate the same sums over the 4 nodes, each entry about 40
                    # rounded operations, in different orders, so they differ by a few eps
                    # relative to the gradient (at most 7 eps measured). A residual without
                    # the mirrored chain-rule terms misses by 0.34 to 0.76 relative.
                    @test isapprox(R[idx], g_exact[idx]; rtol = 64 * eps(Float64))
                end
            end
        end
    end
end

@testset "ShallowNetAutodiffReversible symplecticity" begin
    params = (ω = 0.7, ϵ = 0.6, ϕ = 0.9)
    h = 0.4
    z0 = [0.43, 0.27]
    for (act_name, σ, tol) in (("silu", _silu, 1e-9), ("tanh", tanh, 1e-8))
        @testset "$(act_name)" begin
            b_ad = ShallowNetBasis{Float64}(σ, 4; symbolic = false)
            meth = ShallowNetAutodiffReversible(b_ad, GaussLegendreQuadrature(4); dict_amount = 200)

            function one_step(z)
                p_loc = PerturbedPendulum.lodeproblem(
                    [z[1]], [z[2]]; timespan = (0.0, h), timestep = h, parameters = params)
                sol, _ = integrate(p_loc, meth; max_iterations = 200)
                return [sol.q[end][1], sol.p[end][1]]
            end

            ε = 1e-6
            J = zeros(2, 2)
            for j in 1:2
                zp = copy(z0)
                zp[j] += ε
                zm = copy(z0)
                zm[j] -= ε
                J[:, j] = (one_step(zp) .- one_step(zm)) ./ (2 * ε)
            end
            Ω = [0.0 1.0; -1.0 0.0]
            @test maximum(abs.(J' * Ω * J .- Ω)) < tol
        end
    end
end
