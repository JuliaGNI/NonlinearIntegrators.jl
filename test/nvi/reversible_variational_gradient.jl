# Exact variational-gradient verification for `ShallowNetReversible` and
# `ShallowNetAutodiffReversible` (and their non-reversible siblings).
#
# Both reversible integrators pair neurons via W[2i] = -W[2i-1] and b[2i] = W[2i-1] + b[2i-1].
# This file verifies that `residual!` equals the exact discrete-action gradient computed by
# `ForwardDiff.gradient` on a non-separable nonlinear Lagrangian (`PerturbedPendulum` with
# non-unit parameters) and preserves canonical symplecticity on converged solves.

using Test
using ForwardDiff
using LinearAlgebra
using GeometricIntegratorsBase
using GeometricIntegratorsBase: solutionstep, nlsolution, current, components!, residual!
using GeometricProblems: PerturbedPendulum
using GeometricSolutions: GeometricSolution, timesteps
using NonlinearIntegrators
using QuadratureRules

_silu(z) = z / (one(z) + exp(-z))

function _eval_shallownet_qv(x_in, t, q0, S::Int, σ; bubble::Bool, rev::Bool)
    W2 = x_in[1:S]
    if rev
        half = S ÷ 2
        W1_ind = x_in[(S + 2):(S + 1 + half)]
        b1_ind = x_in[(S + 2 + half):(S + 1 + 2 * half)]
        W1 = [isodd(i) ? W1_ind[(i + 1) ÷ 2] : -W1_ind[i ÷ 2] for i in 1:S]
        b1 = [isodd(i) ? b1_ind[(i + 1) ÷ 2] : W1_ind[i ÷ 2] + b1_ind[i ÷ 2] for i in 1:S]
    else
        W1 = x_in[(S + 2):(2 * S + 1)]
        b1 = x_in[(2 * S + 2):(3 * S + 1)]
    end
    nn = sum(W2[i] * σ(W1[i] * t + b1[i]) for i in 1:S)
    dnn = sum(W2[i] * W1[i] * ForwardDiff.derivative(σ, W1[i] * t + b1[i]) for i in 1:S)
    if bubble
        q1 = x_in[S + 1]
        q = (one(t) - t) * q0 + t * q1 + t * (one(t) - t) * nn
        dq = (q1 - q0) + (one(t) - 2 * t) * nn + t * (one(t) - t) * dnn
        return q, dq
    else
        return nn, dnn
    end
end

@testset "Reversible shallow-net exact variational gradient" begin
    params = (ω = 0.7, ϵ = 0.6, ϕ = 0.9)
    q0_vec = [0.43]
    p0_vec = [0.27]
    h = 0.45
    prob = PerturbedPendulum.lodeproblem(
        q0_vec, p0_vec; timespan = (0.0, h), timestep = h, parameters = params)
    l_fn = prob.functions.l
    quad = GaussLegendreQuadrature(4)
    c_nodes = QuadratureRules.nodes(quad)
    b_weights = QuadratureRules.weights(quad)

    for (act_name, σ) in (("tanh", tanh), ("silu", _silu))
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

        @testset "activation = $(act_name)" begin
            for (name, meth, bubble, rev) in configs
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
                    q0, p0 = q0_vec[1], p0_vec[1]
                    G_action(x_in) = begin
                        A = sum(
                            h * b_weights[j] *
                            l_fn(
                                h * c_nodes[j],
                                [_eval_shallownet_qv(
                                    x_in, c_nodes[j], q0, S, σ; bubble, rev)[1]],
                                [_eval_shallownet_qv(
                                    x_in, c_nodes[j], q0, S, σ; bubble, rev)[2] / h],
                                params)
                        for j in eachindex(c_nodes))
                        if bubble
                            return A
                        else
                            p1 = x_in[S + 1]
                            q1_val = _eval_shallownet_qv(
                                x_in, one(eltype(x_in)), q0, S, σ; bubble, rev)[1]
                            q0_val = _eval_shallownet_qv(
                                x_in, zero(eltype(x_in)), q0, S, σ; bubble, rev)[1]
                            return p1 * q1_val - p0 * q0_val - A
                        end
                    end

                    g_exact = ForwardDiff.gradient(G_action, x)
                    idx = setdiff(1:nx, [S + 1])
                    @test isapprox(R[idx], g_exact[idx]; atol = 64 * eps(Float64), rtol = 64 *
                                                                                          eps(Float64))
                end
            end
        end
    end
end

@testset "ShallowNetAutodiffReversible symplecticity after mirror chain-rule fix" begin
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
