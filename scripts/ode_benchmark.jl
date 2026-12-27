# Comprehensive ODE Physics, Structure-Preservation, Activation, Hybrid VISE/NN,
# TemporalELM, and Allocation/Wall-Clock Benchmark Driver for `NonlinearIntegrators.jl`.
#
# Archives run records under `runs/ode-benchmark/` and Markdown summary tables / figures
# under `results/ode-benchmark/` by default (override with `runs_dir` and `results_dir`
# keyword arguments).
#
# Usage (from a warm Kaimon session or cold Julia with `--project=...`):
#   run_tag(:selfcheck)
#   run_tag(:core)
#   run_tag(:structure)
#   run_tag(:convergence)
#   run_tag(:activations)
#   run_tag(:hybrid)
#   run_tag(:perf)

using AbstractNeuralNetworks
using CompactBasisFunctions
using ForwardDiff
using GeometricEquations
using GeometricIntegrators
using GeometricIntegratorsBase
using GeometricProblems
using GeometricSolutions
import GeometricSolvers
using JLD2
using LinearAlgebra
using Logging
using NonlinearIntegrators
using Printf
using QuadratureRules
using Statistics
using Symbolics

include(joinpath(@__DIR__, "solver_outcome.jl"))
include(joinpath(@__DIR__, "ode_benchmark_problems.jl"))
include(joinpath(@__DIR__, "ode_benchmark_diagnostics.jl"))

const DEFAULT_ODE_RUNS = joinpath(@__DIR__, "..", "runs", "ode-benchmark")
const DEFAULT_ODE_RESULTS = joinpath(@__DIR__, "..", "results", "ode-benchmark")
const DEFAULT_ODE_FIGURES = joinpath(@__DIR__, "..", "results", "ode-benchmark", "figures")

# Versions and machine state, archived with every record and printed in every summary.
function ode_environment()
    return (;
        julia = string(VERSION),
        nonlinear_integrators = string(pkgversion(NonlinearIntegrators)),
        geometric_integrators = string(pkgversion(GeometricIntegrators)),
        geometric_integrators_base = string(pkgversion(GeometricIntegratorsBase)),
        geometric_solvers = string(pkgversion(GeometricSolvers)),
        julia_threads = Threads.nthreads(),
        blas_threads = BLAS.get_num_threads(),
        cpu = Sys.cpu_info()[1].model,
        loadavg = Tuple(Sys.loadavg())
    )
end

# One Markdown line with the versions at write time and the range of the 1-minute load
# average over the records that carry an environment.
function _env_line(recs)
    e = ode_environment()
    loads = [r.env.loadavg[1] for r in recs if hasproperty(r, :env)]
    load_s = isempty(loads) ? "not recorded" :
             @sprintf("%.1f–%.1f (1-minute, over the runs)", minimum(loads), maximum(loads))
    return "Conditions: Julia $(e.julia), NonlinearIntegrators $(e.nonlinear_integrators), " *
           "GeometricIntegrators $(e.geometric_integrators), GeometricIntegratorsBase " *
           "$(e.geometric_integrators_base), GeometricSolvers $(e.geometric_solvers); " *
           "$(e.julia_threads) Julia thread(s), $(e.cpu); load average $(load_s)."
end

# ---- Type-generic activation library (branch-free for Symbolics + ForwardDiff) ----

relu_k(k::Int) = x -> max(zero(x), x)^k
elu_act(x) = max(zero(x), x) + min(zero(x), exp(x) - one(x))
function gelu_act(x)
    x / 2 * (one(x) + tanh(sqrt(oftype(x, 2 / pi)) * (x + oftype(x, 0.044715) * x^3)))
end
silu_act(x) = x / (one(x) + exp(-x))
mish_act(x) = x * tanh(log1p(exp(x)))
snake_act(x) = x + sin(oftype(x, 0.8) * x)^2 / oftype(x, 0.8)
rat32_act(x) = x / (one(x) + x^2)

const ACTIVATION_CATALOG = [
    (:relu3, "ReLU³", relu_k(3), [-π, π]),
    (:relu5, "ReLU⁵", relu_k(5), [-π, π]),
    (:tanh, "tanh", tanh, [-π, π]),
    (:elu, "ELU", elu_act, [-π, π]),
    (:gelu, "GELU", gelu_act, [-π, π]),
    (:silu, "SiLU", silu_act, [-π, π]),
    (:mish, "Mish", mish_act, [-π, π]),
    (:sin, "sin", sin, [-π, π]),
    (:snake, "Snake", snake_act, [-π, π]),
    (:rational, "Rational", rat32_act, [-π, π])
]

const ACTIVATION_MAP = Dict(a[1] => a for a in ACTIVATION_CATALOG)

# Basis cache so symbolic compilation runs once per (kind, act, S, cse, inplace)
const _BASIS_CACHE = Dict{Any, Any}()

function get_shallownet_basis(
        act_key::Symbol,
        S::Int;
        symbolic::Bool = true,
        cse::Bool = true,
        inplace::Bool = true
)
    key = (:shallow, act_key, S, symbolic, cse, inplace)
    return get!(_BASIS_CACHE, key) do
        _, _, fn, _ = ACTIVATION_MAP[act_key]
        ShallowNetBasis{Float64}(fn, S; symbolic = symbolic, cse = cse, inplace = inplace)
    end
end

function get_densenet_basis(act_key::Symbol, S1::Int, S::Int)
    key = (:dense, act_key, S1, S)
    return get!(_BASIS_CACHE, key) do
        _, _, fn, _ = ACTIVATION_MAP[act_key]
        DenseNetBasis{Float64}(fn, S1, S)
    end
end

# ---- VISE & Hybrid VISE/NN Basis Builders ------------------------------------

"""
    build_vise_basis_and_init(problem_id, variant)

Build `(NestedSymbolicBasis{Float64}, init_θ)` for pure symbolic VISE and hybrid
VISE + neural network ansätze:
- `:paper_single` — exact single-cosine ansatz from the VISE paper
- `:multi_tone_2` — two-frequency trigonometric ansatz (1D or 2D)
- `:hybrid_raw_silu` — symbolic cosine backbone + 2-unit raw-time SiLU neural residual
- `:hybrid_fourier_silu` — symbolic cosine backbone + 2-unit phase-embedded SiLU residual
  `∑ a_j silu(u_j cos(ω t) + v_j sin(ω t) + b_j)` (stays bounded for all `t ∈ [0, ∞)`!)
- `:hybrid_fourier_tanh` — same phase-embedded residual with `tanh`
"""
function build_vise_basis_and_init(problem_id::Symbol, variant::Symbol)
    key = (:vise, problem_id, variant)
    return get!(_BASIS_CACHE, key) do
        @variables t
        if problem_id == :harmonic_oscillator
            if variant == :paper_single
                @variables W[1:3]
                q = [W[1] * sin(W[2] * t + W[3])]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1),
                [-0.5000433, 0.70535007, -1.567814033]
            elseif variant == :hybrid_fourier_silu
                @variables W[1:11]
                # Backbone + 2 phase-embedded SiLU units (bounded for all t)
                c1, s1 = cos(W[2] * t + W[3]), sin(W[2] * t + W[3])
                q = [W[1] * c1 +
                     W[4] * silu_act(W[6] * c1 + W[8] * s1 + W[10]) +
                     W[5] * silu_act(W[7] * c1 + W[9] * s1 + W[11])]
                init = [0.5, sqrt(0.5), 0.0, 1e-4, -1e-4, 0.7, -0.5, 0.4, 0.8, 0.2, -0.3]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1), init
            end
        elseif problem_id == :pendulum
            if variant == :paper_single
                @variables W[1:3]
                # Oscillates around q = π: q(t) = π + A cos(ω t + φ). The centre is fixed, as in
                # the oscillator and perturbed-pendulum variants: with a free offset the ansatz is
                # not identifiable on one step, and the iterate drifts to A → 0, ω → 0.
                q = [W[1] * cos(W[2] * t + W[3]) + π]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1),
                [acos(0.4) - π, 0.82, 0.0]
            elseif variant == :multi_tone_2
                @variables W[1:6]
                # Odd harmonics around π: c0 + A1 cos(ωt + φ) + A3 cos(3(ωt + φ))
                θ = W[2] * t + W[3]
                q = [W[4] + W[1] * cos(θ) + W[5] * cos(3 * θ) + W[6] * sin(θ)]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1),
                [acos(0.4) - π, 0.82, 0.0, π, 0.02, 0.0]
            elseif variant == :hybrid_fourier_silu
                @variables W[1:12]
                c1, s1 = cos(W[2] * t + W[3]), sin(W[2] * t + W[3])
                q = [W[4] + W[1] * c1 +
                     W[5] * silu_act(W[7] * c1 + W[9] * s1 + W[11]) +
                     W[6] * silu_act(W[8] * c1 + W[10] * s1 + W[12])]
                init = [acos(0.4) - π, 0.82, 0.0, π, 0.01,
                    -0.01, 0.8, -0.7, 0.5, 0.6, 0.2, -0.2]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1), init
            end
        elseif problem_id == :perturbed_pendulum
            if variant == :paper_single
                @variables W[1:3]
                q = [W[1] * cos(W[2] * t + W[3])]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1),
                [-0.51941, -0.47405, 2.8713]
            elseif variant == :multi_tone_2
                @variables W[1:6]
                θ = W[2] * t + W[3]
                q = [W[1] * cos(θ) + W[4] * sin(θ) + W[5] * cos(3 * θ) + W[6] * sin(3 * θ)]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1),
                [-0.51941, -0.47405, 2.8713, 0.0, 0.005, 0.0]
            elseif variant == :hybrid_raw_silu
                @variables W[1:9]
                # Raw-time neural residual (tests drift as t grows!)
                q = [W[1] * cos(W[2] * t + W[3]) +
                     W[4] * silu_act(W[6] * t + W[8]) +
                     W[5] * silu_act(W[7] * t + W[9])]
                init = [-0.51941, -0.47405, 2.8713, 1e-3, -1e-3, 0.3, -0.3, 0.2, -0.2]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1), init
            elseif variant == :hybrid_fourier_silu
                @variables W[1:11]
                c1, s1 = cos(W[2] * t + W[3]), sin(W[2] * t + W[3])
                q = [W[1] * c1 +
                     W[4] * silu_act(W[6] * c1 + W[8] * s1 + W[10]) +
                     W[5] * silu_act(W[7] * c1 + W[9] * s1 + W[11])]
                init = [
                    -0.51941, -0.47405, 2.8713, 0.01, -0.01, 0.8, -0.6, 0.5, 0.7, 0.2, -0.3]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1), init
            elseif variant == :hybrid_fourier_tanh
                @variables W[1:11]
                c1, s1 = cos(W[2] * t + W[3]), sin(W[2] * t + W[3])
                q = [W[1] * c1 +
                     W[4] * tanh(W[6] * c1 + W[8] * s1 + W[10]) +
                     W[5] * tanh(W[7] * c1 + W[9] * s1 + W[11])]
                init = [
                    -0.51941, -0.47405, 2.8713, 0.01, -0.01, 0.8, -0.6, 0.5, 0.7, 0.2, -0.3]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1), init
            end
        elseif problem_id == :morse_oscillator
            if variant == :paper_single
                @variables W[1:4]
                q = [W[1] * cos(W[2] * t + W[3]) + W[4]]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1), [-1.5, 0.55, 0.0, 0.85]
            elseif variant == :multi_tone_2
                @variables W[1:6]
                θ = W[2] * t + W[3]
                q = [W[4] + W[1] * cos(θ) + W[5] * cos(2 * θ) + W[6] * cos(3 * θ)]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1),
                [-1.4, 0.55, 0.0, 0.9, -0.25, 0.08]
            elseif variant == :hybrid_fourier_silu
                @variables W[1:12]
                c1, s1 = cos(W[2] * t + W[3]), sin(W[2] * t + W[3])
                q = [W[4] + W[1] * c1 +
                     W[5] * silu_act(W[7] * c1 + W[9] * s1 + W[11]) +
                     W[6] * silu_act(W[8] * c1 + W[10] * s1 + W[12])]
                init = [-1.4, 0.55, 0.0, 0.9, 0.1, -0.1, 1.0, -0.8, 0.5, 0.6, 0.3, -0.3]
                return NestedSymbolicBasis{Float64}(q, [W], t, 1), init
            end
        elseif problem_id == :henon_heiles_qp
            if variant == :paper_single
                @variables W1[1:4] W2[1:4]
                q = [W1[1] * cos(W1[2] * t + W1[3]) + W1[4],
                    W2[1] * cos(W2[2] * t + W2[3]) + W2[4]]
                init = [0.14831, 1.0005, -0.64812, -0.018712,
                    0.14298, -0.97215, 0.7615, -0.0013983]
                return NestedSymbolicBasis{Float64}(q, [W1, W2], t, 2), init
            elseif variant == :multi_tone_2
                @variables W1[1:7] W2[1:7]
                q = [
                    W1[1] * cos(W1[2] * t + W1[3]) + W1[4] * cos(W1[5] * t + W1[6]) + W1[7],
                    W2[1] * cos(W2[2] * t + W2[3]) + W2[4] * cos(W2[5] * t + W2[6]) + W2[7]]
                init = [0.14, 1.0, -0.78, 0.015, 2.0, 0.2, -0.01,
                    0.14, 1.0, -0.78, 0.015, 2.0, -0.2, 0.0]
                return NestedSymbolicBasis{Float64}(q, [W1, W2], t, 2), init
            elseif variant == :hybrid_fourier_silu
                @variables W1[1:12] W2[1:12]
                c1, s1 = cos(W1[2] * t + W1[3]), sin(W1[2] * t + W1[3])
                c2, s2 = cos(W2[2] * t + W2[3]), sin(W2[2] * t + W2[3])
                q = [
                    W1[4] + W1[1] * c1 +
                    W1[5] * silu_act(W1[7] * c1 + W1[9] * s1 + W1[11]) +
                    W1[6] * silu_act(W1[8] * c1 + W1[10] * s1 + W1[12]),
                    W2[4] + W2[1] * c2 +
                    W2[5] * silu_act(W2[7] * c2 + W2[9] * s2 + W2[11]) +
                    W2[6] * silu_act(W2[8] * c2 + W2[10] * s2 + W2[12])]
                init = [0.14831, 1.0005, -0.64812, -0.018712, 0.005,
                    -0.005, 0.8, -0.6, 0.5, 0.7, 0.2, -0.3,
                    0.14298, -0.97215, 0.7615, -0.0013983, 0.005,
                    -0.005, 0.8, -0.6, 0.5, 0.7, 0.2, -0.3]
                return NestedSymbolicBasis{Float64}(q, [W1, W2], t, 2), init
            end
        elseif problem_id == :kepler_e07
            if variant == :paper_single
                # Elliptic Fourier 1st harmonic: q1 = c1 + a1 cos(ωt+φ), q2 = b1 sin(ωt+φ)
                @variables W1[1:4] W2[1:4]
                q = [W1[1] * cos(W1[2] * t + W1[3]) + W1[4],
                    W2[1] * sin(W2[2] * t + W2[3]) + W2[4]]
                init = [1.0, 1.0, 0.0, -0.7, sqrt(1.0 - 0.49), 1.0, 0.0, 0.0]
                return NestedSymbolicBasis{Float64}(q, [W1, W2], t, 2), init
            elseif variant == :hybrid_fourier_silu
                @variables W1[1:12] W2[1:12]
                c1, s1 = cos(W1[2] * t + W1[3]), sin(W1[2] * t + W1[3])
                c2, s2 = cos(W2[2] * t + W2[3]), sin(W2[2] * t + W2[3])
                q = [
                    W1[4] + W1[1] * c1 +
                    W1[5] * silu_act(W1[7] * c1 + W1[9] * s1 + W1[11]) +
                    W1[6] * silu_act(W1[8] * c1 + W1[10] * s1 + W1[12]),
                    W2[4] + W2[1] * s2 +
                    W2[5] * silu_act(W2[7] * c2 + W2[9] * s2 + W2[11]) +
                    W2[6] * silu_act(W2[8] * c2 + W2[10] * s2 + W2[12])]
                init = [1.0, 1.0, 0.0, -0.7, 0.05, -0.05, 1.0, -0.8, 0.5, 0.6, 0.2, -0.2,
                    sqrt(0.51), 1.0, 0.0, 0.0, 0.05, -0.05, 1.0, -0.8, 0.5, 0.6, 0.2, -0.2]
                return NestedSymbolicBasis{Float64}(q, [W1, W2], t, 2), init
            end
        end
        throw(ArgumentError("Unsupported VISE/Hybrid (problem=$problem_id, variant=$variant)"))
    end
end

# The label of a `VISE` or hybrid row on `problem_id`. On the oscillator the ansatz holds the
# exact solution and `build_vise_basis_and_init` starts near its parameters, which are the
# amplitude 0.5, the frequency √0.5 and, for the sine, the phase −π/2, up to the sign.
function vise_label(problem_id::Symbol, label::String)
    problem_id == :harmonic_oscillator ? "$label, start near the exact solution" : label
end

# ---- Method DOF calculator ---------------------------------------------------

function method_unknowns_per_step(meth, D::Int)
    if meth isa GeometricIntegrators.VPRKGauss || hasproperty(meth, :s)
        return D * Int(meth.s)
    elseif meth isa GeometricIntegrators.Integrators.VPRKMethod
        return D * GeometricIntegrators.Integrators.nstages(meth)
    elseif meth isa GeometricIntegrators.CGVI
        return D * (CompactBasisFunctions.nbasis(meth.basis) + 1)
    elseif meth isa GeometricIntegrators.CGVINodal
        return D * (CompactBasisFunctions.nbasis(meth.basis) - 1)
    elseif meth isa ShallowNet || meth isa ShallowNetAutodiff
        return D * (3 * meth.basis.S + 1)
    elseif meth isa ShallowNetReversible || meth isa ShallowNetAutodiffReversible
        return D * (2 * meth.basis.S + 1)
    elseif meth isa DenseNet
        return D * (parameterlength(meth.basis.NN) + 1)
    elseif meth isa VISE
        return meth.basis.S + D
    elseif meth isa FreeKnotSpline
        return 4 * D + meth.S * D + meth.S + D
    elseif meth isa TemporalELM
        return D * (CompactBasisFunctions.nbasis(meth) + 1)
    else
        return 0
    end
end

# ---- Continuous intra-step trajectory evaluation for plotting ----------------

function _eval_momentum_from_qv(pr, t::Float64, q::Vector{Float64}, v::Vector{Float64})
    p = similar(q)
    GeometricEquations.functions(pr).ϑ(p, t, q, v, GeometricIntegratorsBase.parameters(pr))
    return p
end

function _intra_step_derivative_4th(Q::AbstractMatrix{<:Real}, h::Float64)
    G, D = size(Q)
    V = Matrix{Float64}(undef, G, D)
    Δt = h / (G - 1)
    if G >= 5
        inv12 = 1.0 / (12.0 * Δt)
        @inbounds for d in 1:D
            V[1, d] = (-25Q[1, d] + 48Q[2, d] - 36Q[3, d] + 16Q[4, d] - 3Q[5, d]) * inv12
            V[2, d] = (-3Q[1, d] - 10Q[2, d] + 18Q[3, d] - 6Q[4, d] + Q[5, d]) * inv12
            for i in 3:(G - 2)
                V[i, d] = (Q[i - 2, d] - 8Q[i - 1, d] + 8Q[i + 1, d] - Q[i + 2, d]) * inv12
            end
            V[G - 1, d] = (-Q[G - 4, d] + 6Q[G - 3, d] - 18Q[G - 2, d] +
                           10Q[G - 1, d] + 3Q[G, d]) * inv12
            V[G, d] = (3Q[G - 4, d] - 16Q[G - 3, d] + 36Q[G - 2, d] -
                       48Q[G - 1, d] + 25Q[G, d]) * inv12
        end
    else
        inv2 = 1.0 / (2.0 * Δt)
        @inbounds for d in 1:D
            V[1, d] = (Q[2, d] - Q[1, d]) / Δt
            for i in 2:(G - 1)
                V[i, d] = (Q[i + 1, d] - Q[i - 1, d]) * inv2
            end
            V[G, d] = (Q[G, d] - Q[G - 1, d]) / Δt
        end
    end
    return V
end

function _continuous_qp_from_stages(
        pr, stage_mats::AbstractVector{<:AbstractMatrix},
        ts::Vector{Float64}, h::Float64
)
    isempty(stage_mats) &&
        return Float64[], Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
    nsteps = length(stage_mats)
    G, D = size(stage_mats[1])
    G < 2 && return Float64[], Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
    n_fine = nsteps * (G - 1) + 1
    ts_fine = Vector{Float64}(undef, n_fine)
    qs_fine = Vector{Vector{Float64}}(undef, n_fine)
    ps_fine = Vector{Vector{Float64}}(undef, n_fine)
    Δt = h / (G - 1)
    idx = 0
    for n in 1:nsteps
        Q = stage_mats[n]
        V = _intra_step_derivative_4th(Q, h)
        t0 = ts[n]
        istart = n == 1 ? 1 : 2
        for i in istart:G
            idx += 1
            ti = t0 + (i - 1) * Δt
            qi = Float64[Q[i, d] for d in 1:D]
            vi = Float64[V[i, d] for d in 1:D]
            ts_fine[idx] = ti
            qs_fine[idx] = qi
            ps_fine[idx] = _eval_momentum_from_qv(pr, ti, qi, vi)
        end
    end
    return ts_fine, qs_fine, ps_fine
end

function _lagrange_collocation_tables(c_nodes::AbstractVector{Float64}, nplot::Int)
    s = length(c_nodes)
    τs = collect(range(0.0, 1.0; length = nplot))
    L_val = Matrix{Float64}(undef, nplot, s)
    L_int = Matrix{Float64}(undef, nplot, s)
    qr_rule = GaussLegendreQuadrature(max(s, 4))
    ξ = collect(Float64, QuadratureRules.nodes(qr_rule))
    w = collect(Float64, QuadratureRules.weights(qr_rule))
    function lagrange_j(u::Float64, j::Int)
        val = 1.0
        cj = c_nodes[j]
        @inbounds for m in 1:s
            m == j && continue
            val *= (u - c_nodes[m]) / (cj - c_nodes[m])
        end
        return val
    end
    for (i, τ) in enumerate(τs)
        for j in 1:s
            L_val[i, j] = lagrange_j(τ, j)
            acc = 0.0
            for q in eachindex(ξ)
                acc += w[q] * lagrange_j(τ * ξ[q], j)
            end
            L_int[i, j] = τ * acc
        end
    end
    return τs, L_val, L_int
end

function _continuous_qp_from_vprk(
        pr, c_nodes::AbstractVector{Float64},
        V_steps::Vector{Vector{Vector{Float64}}},
        ts::Vector{Float64}, qs::Vector{Vector{Float64}},
        h::Float64; nplot::Int = 41
)
    isempty(V_steps) &&
        return Float64[], Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
    nsteps = length(V_steps)
    D = length(qs[1])
    τs, L_val, L_int = _lagrange_collocation_tables(c_nodes, nplot)
    s = length(c_nodes)
    n_fine = nsteps * (nplot - 1) + 1
    ts_fine = Vector{Float64}(undef, n_fine)
    qs_fine = Vector{Vector{Float64}}(undef, n_fine)
    ps_fine = Vector{Vector{Float64}}(undef, n_fine)
    idx = 0
    for n in 1:nsteps
        q0 = qs[n]
        Vn = V_steps[n]
        t0 = ts[n]
        istart = n == 1 ? 1 : 2
        for i in istart:nplot
            idx += 1
            ti = t0 + τs[i] * h
            qi = copy(q0)
            vi = zeros(Float64, D)
            @inbounds for j in 1:s
                lij = L_int[i, j] * h
                lvj = L_val[i, j]
                Vj = Vn[j]
                for d in 1:D
                    qi[d] += lij * Vj[d]
                    vi[d] += lvj * Vj[d]
                end
            end
            ts_fine[idx] = ti
            qs_fine[idx] = qi
            ps_fine[idx] = _eval_momentum_from_qv(pr, ti, qi, vi)
        end
    end
    return ts_fine, qs_fine, ps_fine
end

function _continuous_qp_from_freeknot(
        pr, S::Int, D::Int,
        x_steps::Vector{Vector{Float64}},
        ts::Vector{Float64}, h::Float64; nplot::Int = 41
)
    isempty(x_steps) &&
        return Float64[], Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
    nsteps = length(x_steps)
    τs = collect(range(0.0, 1.0; length = nplot))
    n_fine = nsteps * (nplot - 1) + 1
    ts_fine = Vector{Float64}(undef, n_fine)
    qs_fine = Vector{Vector{Float64}}(undef, n_fine)
    ps_fine = Vector{Vector{Float64}}(undef, n_fine)
    idx = 0
    for n in 1:nsteps
        θ = @view x_steps[n][1:(end - D)]
        t0 = ts[n]
        istart = n == 1 ? 1 : 2
        for i in istart:nplot
            idx += 1
            τ = τs[i]
            ti = t0 + τ * h
            qi = collect(Float64, NonlinearIntegrators.spline_q(θ, S, D, τ))
            vi = collect(Float64, NonlinearIntegrators.spline_dq(θ, S, D, τ)) ./ h
            ts_fine[idx] = ti
            qs_fine[idx] = qi
            ps_fine[idx] = _eval_momentum_from_qv(pr, ti, qi, vi)
        end
    end
    return ts_fine, qs_fine, ps_fine
end

# ---- Single benchmark case runner --------------------------------------------

"""
    run_ode_case(spec, stem, family, label, method_builder;
                 T, h, solver_kwargs, ref_cache, runs_dir, expected_status,
                 expected_reason, expected_error, meta, skip_existing)

Run one `(problem, method, T, h)` case, compute all accuracy, energy, invariant,
kink/branch diagnostics, and archive the record to `joinpath(runs_dir, stem * ".jld2")`.
Never throws on solver failure; records exact `status` and error message. A row expected
`:failed` names the text that its error message contains in `expected_error`.

The record holds the outcome of the step solves: `retcode`, the failed solves `n_failed` of the
`n_solves` planned ones, and the largest absolute residual norm `max_residual`. A run that threw
has no solver statistics: its `n_failed` is `-1` and its `max_residual` is `NaN`.
`refinement_diff` is the difference in `q` that the check of the reference solution gives
(`compute_reference`).
"""
function run_ode_case(
        spec::ODEProblemSpec,
        stem::String,
        family::Symbol,
        label::String,
        method_builder;
        T::Float64 = spec.default_T,
        h::Float64 = spec.default_h,
        solver_kwargs = (;),
        ref_cache::Dict{Any, Any} = Dict{Any, Any}(),
        runs_dir::String = DEFAULT_ODE_RUNS,
        expected_status::Symbol = :ok,
        expected_reason::String = "",
        expected_error::String = "",
        meta = (;),
        skip_existing::Bool = false
)
    out_path = joinpath(runs_dir, stem * ".jld2")
    if skip_existing && isfile(out_path)
        return load(out_path, "rec")
    end
    nsteps = round(Int, T / h)
    T_exact = nsteps * h
    ts_grid = [k * h for k in 0:nsteps]

    # Reference oracle (cached per (problem, T_exact, h))
    ref_key = (spec.id, T_exact, h)
    ref = get!(ref_cache, ref_key) do
        compute_reference(spec, ts_grid; check_refinement = length(ts_grid) > 1)
    end

    status = :ok
    outcome = (; retcode = "Success", NO_SOLVER_STATS...)
    err_msg = ""
    dofs = 0
    qs = Vector{Vector{Float64}}()
    ps = Vector{Vector{Float64}}()
    ts = ts_grid
    ts_fine = Float64[]
    qs_fine = Vector{Vector{Float64}}()
    ps_fine = Vector{Vector{Float64}}()
    internal_vals = nothing
    wall_s = NaN

    try
        pr = spec.build_lode(spec.q0, spec.p0; timespan = (0.0, T_exact), timestep = h)
        meth = method_builder()
        dofs = method_unknowns_per_step(meth, spec.D)
        vprk_V_steps = Vector{Vector{Vector{Float64}}}()
        fk_x_steps = Vector{Vector{Float64}}()
        is_vprk = (meth isa GeometricIntegrators.VPRKMethod)
        is_fk = (meth isa FreeKnotSpline)
        cb = if is_vprk
            (run, n, st) -> push!(vprk_V_steps,
                [collect(Float64, v)
                 for v in GeometricIntegratorsBase.cache(run.integrator).V])
        elseif is_fk
            (run, n, st) -> push!(fk_x_steps,
                collect(Float64, GeometricIntegratorsBase.nlsolution(run.integrator)))
        else
            nothing
        end
        t0_wall = time()
        res = Logging.with_logger(Logging.ConsoleLogger(stderr, Logging.Error)) do
            cb === nothing ? integrate(pr, meth; solver_kwargs...) :
            integrate(pr, meth; callback = cb, solver_kwargs...)
        end
        wall_s = time() - t0_wall
        sol = _unpack_sol(res)
        stage_mats = nothing
        if res isa Tuple && length(res) >= 3
            stage_mats = res[2]
            internal_vals = res[3]
        elseif res isa Tuple && length(res) >= 2
            stage_mats = res[2]
            internal_vals = res[2]
        end
        outcome = solver_outcome(sol)
        ts, qs, ps = _extract_qp(sol)
        if any(q -> any(!isfinite, q), qs) || any(p -> any(!isfinite, p), ps)
            status = :diverged
        elseif outcome.retcode != "Success"
            status = :unconverged
        end
        if status != :diverged && !isempty(qs)
            if stage_mats isa AbstractVector{<:AbstractMatrix} && !isempty(stage_mats)
                ts_fine, qs_fine, ps_fine = _continuous_qp_from_stages(pr, stage_mats, ts, h)
            elseif is_vprk && !isempty(vprk_V_steps)
                c_nodes = collect(Float64, GeometricIntegratorsBase.tableau(meth).q.c)
                ts_fine, qs_fine, ps_fine = _continuous_qp_from_vprk(
                    pr, c_nodes, vprk_V_steps, ts, qs, h)
            elseif is_fk && !isempty(fk_x_steps)
                ts_fine, qs_fine, ps_fine = _continuous_qp_from_freeknot(
                    pr, NonlinearIntegrators.nknots(meth), spec.D, fk_x_steps, ts, h)
            end
        end
    catch e
        status = :failed
        outcome = (; retcode = string(typeof(e)), NO_SOLVER_STATS...)
        err_msg = sprint(showerror, e)
    end

    # Compute diagnostics if trajectory exists
    traj = (isempty(qs) || length(qs) != length(ref.qs)) ?
           (; max_abs_err = NaN, max_rel_err = NaN, l2_rel_err = NaN, final_abs_err = NaN) :
           trajectory_errors(qs, ref.qs)

    Hs = isempty(qs) ? Float64[] :
         [spec.hamiltonian(ts[k], qs[k], ps[k]) for k in eachindex(ts)]
    ed = energy_oscillation_and_drift(isempty(Hs) ? Float64[] : ts, Hs)

    # Problem-specific physics invariants
    rel_freq_err = NaN
    max_phase_err = NaN
    toda_lax_err = NaN
    kepler_Lz_err = NaN
    kepler_e_err = NaN
    kepler_prec = NaN
    kepler_prec_rate = NaN
    hh_q2_sec = Float64[]
    hh_p2_sec = Float64[]

    if !isempty(qs) && status != :diverged
        if spec.id == :harmonic_oscillator
            pf = phase_and_frequency_error(
                ts, qs, ps, ref.qs, ref.ps; q_center = 0.0, ω_scale = sqrt(0.5))
            rel_freq_err, max_phase_err = pf.rel_freq_err, pf.max_phase_err
        elseif spec.id == :pendulum
            pf = phase_and_frequency_error(
                ts, qs, ps, ref.qs, ref.ps; q_center = π, ω_scale = 1.0)
            rel_freq_err, max_phase_err = pf.rel_freq_err, pf.max_phase_err
        elseif spec.id == :perturbed_pendulum
            pf = phase_and_frequency_error(
                ts, qs, ps, ref.qs, ref.ps; q_center = 0.0, ω_scale = 0.5)
            rel_freq_err, max_phase_err = pf.rel_freq_err, pf.max_phase_err
        elseif spec.id == :toda_lattice_4 || spec.id == :toda_lattice_16
            toda_lax_err = toda_lax_drift(qs, ps; α = 0.64).max_invariants_err
        elseif spec.id == :kepler_e07 || spec.id == :kepler_e09
            kd = kepler_diagnostics(ts, qs, ps; μ = 1.0)
            kepler_Lz_err = kd.max_Lz_err
            kepler_e_err = kd.max_e_err
            kepler_prec = kd.max_precession
            kepler_prec_rate = kd.precession_rate
        elseif spec.id == :henon_heiles_qp || spec.id == :henon_heiles_chaotic
            hh_q2_sec, hh_p2_sec = poincare_section_hh(ts, qs, ps)
        end
    end

    bj = branch_jump_audit(internal_vals)

    rec = (;
        stem = stem,
        problem = spec.id,
        problem_label = spec.label,
        family = family,
        label = label,
        D = spec.D,
        T = T_exact,
        h = h,
        nsteps = nsteps,
        dofs = dofs,
        canonical_dofs = 2 * spec.D,
        status = status,
        expected_status = expected_status,
        expected_reason = expected_reason,
        expected_error = expected_error,
        outcome...,
        n_solves = nsteps,
        refinement_diff = ref.refinement_diff,
        err_msg = err_msg,
        wall_s = wall_s,
        max_abs_err = traj.max_abs_err,
        max_rel_err = traj.max_rel_err,
        l2_rel_err = traj.l2_rel_err,
        final_abs_err = traj.final_abs_err,
        H_max_rel_err = ed.max_rel_err,
        H_osc = ed.osc_amplitude,
        H_drift_slope = ed.drift_slope,
        H_total_drift = ed.total_drift,
        rel_freq_err = rel_freq_err,
        max_phase_err = max_phase_err,
        toda_lax_err = toda_lax_err,
        kepler_Lz_err = kepler_Lz_err,
        kepler_e_err = kepler_e_err,
        kepler_prec = kepler_prec,
        kepler_prec_rate = kepler_prec_rate,
        branch_max_jump = bj.max_jump,
        branch_jump_ratio = bj.jump_ratio,
        meta = meta,
        env = ode_environment()
    )

    jldsave(
        joinpath(runs_dir, stem * ".jld2");
        rec = rec,
        ts = ts,
        qs = qs,
        ps = ps,
        ts_fine = ts_fine,
        qs_fine = qs_fine,
        ps_fine = ps_fine,
        qs_ref = ref.qs,
        ps_ref = ref.ps,
        ts_ref_fine = ref.ts_fine,
        qs_ref_fine = ref.qs_fine,
        ps_ref_fine = ref.ps_fine,
        H_rel = ed.rel_series,
        hh_q2_sec = hh_q2_sec,
        hh_p2_sec = hh_p2_sec
    )
    return rec
end

# Run Predictor-IM10 or RK4 control with the exact same archive schema. The outcome of the
# predictor is that of its `VPRKGauss(1)` run; RK4 solves nothing, so its return code is its
# status and it has no solver statistics.
function run_control_case(
        spec::ODEProblemSpec,
        stem::String,
        kind::Symbol;
        T::Float64 = spec.default_T,
        h::Float64 = spec.default_h,
        ref_cache::Dict{Any, Any} = Dict{Any, Any}(),
        runs_dir::String = DEFAULT_ODE_RUNS,
        skip_existing::Bool = false
)
    out_path = joinpath(runs_dir, stem * ".jld2")
    if skip_existing && isfile(out_path)
        return load(out_path, "rec")
    end
    nsteps = round(Int, T / h)
    T_exact = nsteps * h
    ts_grid = [k * h for k in 0:nsteps]
    ref = get!(ref_cache, (spec.id, T_exact, h)) do
        compute_reference(spec, ts_grid; check_refinement = length(ts_grid) > 1)
    end
    t0 = time()
    ctrl = kind == :predictor_im10 ? predictor_control(spec, T_exact, h; substeps = 10) :
           rk4_control(spec, T_exact, h)
    wall_s = time() - t0
    ts, qs, ps = ctrl.ts, ctrl.qs, ctrl.ps
    is_pred = kind == :predictor_im10
    status = (any(q -> any(!isfinite, q), qs) || any(p -> any(!isfinite, p), ps)) ?
             :diverged : is_pred && ctrl.retcode != "Success" ? :unconverged : :ok
    outcome = is_pred ? (; ctrl.retcode, ctrl.n_failed, ctrl.max_residual, ctrl.n_solves) :
              (; retcode = string(status), NO_SOLVER_STATS..., n_solves = nsteps)
    traj = trajectory_errors(qs, ref.qs)
    Hs = [spec.hamiltonian(ts[k], qs[k], ps[k]) for k in eachindex(ts)]
    ed = energy_oscillation_and_drift(ts, Hs)

    rel_freq_err = NaN
    max_phase_err = NaN
    toda_lax_err = NaN
    kepler_Lz_err = NaN
    kepler_e_err = NaN
    kepler_prec = NaN
    kepler_prec_rate = NaN
    hh_q2_sec = Float64[]
    hh_p2_sec = Float64[]
    if status != :diverged
        if spec.id == :harmonic_oscillator
            pf = phase_and_frequency_error(
                ts, qs, ps, ref.qs, ref.ps; q_center = 0.0, ω_scale = sqrt(0.5))
            rel_freq_err, max_phase_err = pf.rel_freq_err, pf.max_phase_err
        elseif spec.id == :pendulum
            pf = phase_and_frequency_error(
                ts, qs, ps, ref.qs, ref.ps; q_center = π, ω_scale = 1.0)
            rel_freq_err, max_phase_err = pf.rel_freq_err, pf.max_phase_err
        elseif spec.id == :perturbed_pendulum
            pf = phase_and_frequency_error(
                ts, qs, ps, ref.qs, ref.ps; q_center = 0.0, ω_scale = 0.5)
            rel_freq_err, max_phase_err = pf.rel_freq_err, pf.max_phase_err
        elseif spec.id == :toda_lattice_4 || spec.id == :toda_lattice_16
            toda_lax_err = toda_lax_drift(qs, ps; α = 0.64).max_invariants_err
        elseif spec.id == :kepler_e07 || spec.id == :kepler_e09
            kd = kepler_diagnostics(ts, qs, ps; μ = 1.0)
            kepler_Lz_err, kepler_e_err, kepler_prec, kepler_prec_rate = kd.max_Lz_err,
            kd.max_e_err, kd.max_precession, kd.precession_rate
        elseif spec.id == :henon_heiles_qp || spec.id == :henon_heiles_chaotic
            hh_q2_sec, hh_p2_sec = poincare_section_hh(ts, qs, ps)
        end
    end

    lbl = kind == :predictor_im10 ? "Predictor IM(10 sub)" : "RK4 (non-symplectic)"
    rec = (;
        stem = stem, problem = spec.id, problem_label = spec.label,
        family = kind, label = lbl, D = spec.D, T = T_exact, h = h, nsteps = nsteps,
        dofs = spec.D, canonical_dofs = 2 * spec.D,
        status = status, expected_status = :ok, expected_reason = "",
        outcome..., refinement_diff = ref.refinement_diff, err_msg = "", wall_s = wall_s,
        max_abs_err = traj.max_abs_err, max_rel_err = traj.max_rel_err,
        l2_rel_err = traj.l2_rel_err, final_abs_err = traj.final_abs_err,
        H_max_rel_err = ed.max_rel_err, H_osc = ed.osc_amplitude,
        H_drift_slope = ed.drift_slope, H_total_drift = ed.total_drift,
        rel_freq_err = rel_freq_err, max_phase_err = max_phase_err,
        toda_lax_err = toda_lax_err,
        kepler_Lz_err = kepler_Lz_err, kepler_e_err = kepler_e_err,
        kepler_prec = kepler_prec, kepler_prec_rate = kepler_prec_rate,
        branch_max_jump = NaN, branch_jump_ratio = NaN, meta = (;),
        env = ode_environment()
    )
    jldsave(
        joinpath(runs_dir, stem * ".jld2");
        rec = rec, ts = ts, qs = qs, ps = ps,
        ts_fine = ctrl.ts_fine, qs_fine = ctrl.qs_fine, ps_fine = ctrl.ps_fine,
        qs_ref = ref.qs, ps_ref = ref.ps,
        ts_ref_fine = ref.ts_fine, qs_ref_fine = ref.qs_fine, ps_ref_fine = ref.ps_fine,
        H_rel = ed.rel_series, hh_q2_sec = hh_q2_sec, hh_p2_sec = hh_p2_sec
    )
    return rec
end

# ---- Markdown summary writer -------------------------------------------------

_fmt_e(x::Real) = isnan(x) ? "—" : isinf(x) ? "Inf" : @sprintf("%.2e", Float64(x))

# The cells of the failed solves and of the largest residual. Both are "—" for a run without
# solver statistics and for a record without these fields. A residual that is not a number in a
# run with statistics is a result, so it prints as `NaN`.
_has_solver_stats(r) = get(r, :n_failed, -1) >= 0
_fmt_failed(r) = _has_solver_stats(r) ? "$(r.n_failed)/$(r.n_solves)" : "—"
function _fmt_residual(r)
    _has_solver_stats(r) || return "—"
    return isnan(r.max_residual) ? "NaN" : _fmt_e(r.max_residual)
end

function write_summary_markdown(path::String, title::String, recs::Vector)
    open(path, "w") do io
        println(io, "# ", title)
        println(io)
        println(io, _env_line(recs))
        println(io)
        println(io,
            "Failed solves counts the step solves that did not converge, of all planned ones. Max residual is the largest absolute residual norm that a step solve returned. Both are \"—\" for a run without solver statistics. Ref. diff is the largest absolute difference in `q` between the reference and its check: a run with half the step, or, for an exact solution, a run of `VPRKGauss(8)` on the first grid times.")
        println(io)
        println(io,
            "| Stem | Problem | Method | DOFs | h | Status | Retcode | Failed solves | Max residual | Max q err | Ref. diff | H max rel | H osc | H drift slope | Extra inv |")
        println(io, "|:--|:--|:--|--:|--:|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|")
        for r in recs
            extra = if !isnan(r.toda_lax_err)
                "Lax=" * _fmt_e(r.toda_lax_err)
            elseif !isnan(r.kepler_Lz_err)
                "Lz=" * _fmt_e(r.kepler_Lz_err) * ",Δϖ=" * _fmt_e(r.kepler_prec)
            elseif !isnan(r.rel_freq_err)
                "Δω/ω=" * _fmt_e(r.rel_freq_err)
            else
                "—"
            end
            st_s = status_expected(r) ? string(r.status) :
                   string(r.status) * " (exp:" * string(r.expected_status) * ")"
            println(io, "| `", r.stem, "` | ", r.problem, " | ", r.label, " | ", r.dofs,
                " | ", r.h, " | ", st_s, " | ", r.retcode, " | ", _fmt_failed(r), " | ",
                _fmt_residual(r), " | ", _fmt_e(r.max_abs_err), " | ",
                _fmt_e(get(r, :refinement_diff, NaN)), " | ",
                _fmt_e(r.H_max_rel_err), " | ", _fmt_e(r.H_osc), " | ",
                _fmt_e(r.H_drift_slope), " | ", extra, " |")
        end
    end
    return path
end

# ---- Study 1: Core Cross-Method Suite across all 10 problems -----------------

function run_study_core(;
        runs_dir::String = DEFAULT_ODE_RUNS,
        results_dir::String = DEFAULT_ODE_RESULTS,
        ref_cache::Dict{Any, Any} = Dict{Any, Any}(),
        problems_subset::Union{Nothing, Vector{Symbol}} = nothing,
        append_recs::Vector{Any} = Any[],
        skip_existing::Bool = true
)
    mkpath(runs_dir)
    mkpath(results_dir)
    catalog, _ = build_ode_problem_catalog()
    recs = append_recs
    problems_core = something(problems_subset,
        [
            :harmonic_oscillator, :pendulum, :perturbed_pendulum,
            :henon_heiles_qp, :toda_lattice_4,
            :henon_heiles_chaotic, :kepler_e07, :kepler_e09,
            :double_pendulum, :morse_oscillator
        ])
    reg = (regularization_factor = 1e-5, max_iterations = 120)
    reg_ad_hd = (regularization_factor = 1e-5, max_iterations = 40)

    for pid in problems_core
        sp = catalog[pid]
        h = sp.default_h
        T_nl = if pid in (:harmonic_oscillator, :pendulum, :perturbed_pendulum)
            25.0
        elseif pid in (:henon_heiles_qp, :henon_heiles_chaotic)
            20.0
        elseif pid == :toda_lattice_4
            20.0
        elseif pid == :kepler_e07
            12.0
        elseif pid == :kepler_e09
            6.0
        elseif pid == :double_pendulum
            5.0
        else
            20.0
        end

        # Reference GLRK family + Predictor + RK4 controls
        push!(recs,
            run_ode_case(
                sp, "core-$(pid)-vprk2", :vprk, "VPRKGauss(2)", () -> VPRKGauss(2);
                T = T_nl, h = h, ref_cache, runs_dir, skip_existing))
        push!(recs,
            run_ode_case(
                sp, "core-$(pid)-vprk3", :vprk, "VPRKGauss(3)", () -> VPRKGauss(3);
                T = T_nl, h = h, ref_cache, runs_dir, skip_existing))
        push!(recs,
            run_ode_case(
                sp, "core-$(pid)-vprk4", :vprk, "VPRKGauss(4)", () -> VPRKGauss(4);
                T = T_nl, h = h, ref_cache, runs_dir, skip_existing))
        # polynomial degree 7, as TemporalELM ChebyKAN (r=6)
        push!(recs,
            run_ode_case(
                sp, "core-$(pid)-vprk7", :vprk, "VPRKGauss(7)", () -> VPRKGauss(7);
                T = T_nl, h = h, ref_cache, runs_dir, skip_existing))
        push!(recs,
            run_control_case(sp, "core-$(pid)-pred-im10", :predictor_im10;
                T = T_nl, h = h, ref_cache, runs_dir, skip_existing))
        push!(recs,
            run_control_case(sp, "core-$(pid)-rk4", :rk4;
                T = T_nl, h = h, ref_cache, runs_dir, skip_existing))

        # TemporalELM (ChebyKAN r=6, SiLU r=6 on Gauss-8)
        push!(recs,
            run_ode_case(sp, "core-$(pid)-elm-chebykan-r6",
                :temporal_elm, "TemporalELM ChebyKAN (r=6)",
                () -> TemporalELM(GaussLegendreQuadrature(8); features = :chebykan, nfeatures = 6);
                T = T_nl, h = h, ref_cache, runs_dir, skip_existing))
        push!(recs,
            run_ode_case(
                sp, "core-$(pid)-elm-silu-r6", :temporal_elm, "TemporalELM SiLU (r=6)",
                () -> TemporalELM(GaussLegendreQuadrature(8); features = :silu, nfeatures = 6);
                T = T_nl, h = h, ref_cache, runs_dir, skip_existing))

        # ShallowNet (ReLU^3 S=4, tanh S=6, SiLU S=6)
        b_r3 = get_shallownet_basis(:relu3, 4)
        b_th = get_shallownet_basis(:tanh, 6)
        b_si = get_shallownet_basis(:silu, 6)
        # the ReLU³ rows that end unconverged: the Toda lattice (#210), the double pendulum (#211)
        relu3_reason = pid == :toda_lattice_4 ? "#210" :
                       pid == :double_pendulum ? "#211" : ""
        relu3_exp = isempty(relu3_reason) ? :ok : :unconverged
        push!(recs,
            run_ode_case(
                sp, "core-$(pid)-sn-relu3-s4", :shallownet, "ShallowNet ReLU³ (S=4)",
                () -> ShallowNet(b_r3, GaussLegendreQuadrature(4); dict_amount = 400);
                T = T_nl, h = h, solver_kwargs = reg, ref_cache, runs_dir, skip_existing,
                expected_status = relu3_exp, expected_reason = relu3_reason))
        push!(recs,
            run_ode_case(
                sp, "core-$(pid)-sn-tanh-s6", :shallownet, "ShallowNet tanh (S=6)",
                () -> ShallowNet(b_th, GaussLegendreQuadrature(6); dict_amount = 400);
                T = T_nl, h = h, solver_kwargs = reg, ref_cache, runs_dir, skip_existing,
                expected_status = :unconverged, expected_reason = "Non-polynomial solver floor"))
        push!(recs,
            run_ode_case(
                sp, "core-$(pid)-sn-silu-s6", :shallownet, "ShallowNet SiLU (S=6)",
                () -> ShallowNet(b_si, GaussLegendreQuadrature(6); dict_amount = 400);
                T = T_nl, h = h, solver_kwargs = reg, ref_cache, runs_dir, skip_existing,
                expected_status = :unconverged, expected_reason = "Non-polynomial solver floor"))

        # ShallowNetReversible (ReLU^3 S=4, SiLU S=6)
        push!(recs,
            run_ode_case(sp, "core-$(pid)-snrev-relu3-s4",
                :shallownet_rev, "ShallowNetRev ReLU³ (S=4)",
                () -> ShallowNetReversible(b_r3, GaussLegendreQuadrature(4); dict_amount = 400);
                T = T_nl, h = h, solver_kwargs = reg, ref_cache, runs_dir, skip_existing,
                expected_status = pid == :double_pendulum ? :unconverged : :ok,
                expected_reason = pid == :double_pendulum ? "#211" : ""))
        push!(recs,
            run_ode_case(sp, "core-$(pid)-snrev-silu-s6",
                :shallownet_rev, "ShallowNetRev SiLU (S=6)",
                () -> ShallowNetReversible(b_si, GaussLegendreQuadrature(6); dict_amount = 400);
                T = T_nl, h = h, solver_kwargs = reg, ref_cache, runs_dir, skip_existing,
                expected_status = :unconverged, expected_reason = "Non-polynomial solver floor"))

        # ShallowNetAutodiff & ShallowNetAutodiffReversible (ReLU^3 S=4, SiLU S=6)
        b_r3_ad = get_shallownet_basis(:relu3, 4; symbolic = false)
        b_si_ad = get_shallownet_basis(:silu, 6; symbolic = false)
        reg_ad4 = sp.D >= 4 ? reg_ad_hd : reg
        reg_ad6 = sp.D >= 2 ? reg_ad_hd : reg
        # AD and ADRev ReLU³ with S = 4 run on Gauss-8, here and in every other study: on Gauss-4
        # their solves can stop at a residual above the solver tolerance. Round-off decides whether
        # the two rows on Kepler's problem with e = 0.9 converge (#208)
        ad_round_off = pid == :kepler_e09
        ad_reason = ad_round_off ? "#208" : pid == :double_pendulum ? "#211" : ""
        push!(recs,
            run_ode_case(
                sp, "core-$(pid)-snad-relu3-s4", :shallownet_ad, "ShallowNetAD ReLU³ (S=4)",
                () -> ShallowNetAutodiff(b_r3_ad, GaussLegendreQuadrature(8); dict_amount = 400);
                T = T_nl, h = h, solver_kwargs = reg_ad4, ref_cache, runs_dir, skip_existing,
                expected_status = ad_round_off ? :ok_or_unconverged :
                                  isempty(ad_reason) ? :ok : :unconverged,
                expected_reason = ad_reason))
        adrev_reason = ad_round_off || pid == :morse_oscillator ? "#208" : relu3_reason
        push!(recs,
            run_ode_case(sp, "core-$(pid)-snadrev-relu3-s4",
                :shallownet_ad_rev, "ShallowNetADRev ReLU³ (S=4)",
                () -> ShallowNetAutodiffReversible(b_r3_ad, GaussLegendreQuadrature(8); dict_amount = 400);
                T = T_nl, h = h, solver_kwargs = reg_ad4, ref_cache, runs_dir, skip_existing,
                expected_status = ad_round_off ? :ok_or_unconverged :
                                  isempty(adrev_reason) ? :ok : :unconverged,
                expected_reason = adrev_reason))
        push!(recs,
            run_ode_case(sp, "core-$(pid)-snadrev-silu-s6",
                :shallownet_ad_rev, "ShallowNetADRev SiLU (S=6)",
                () -> ShallowNetAutodiffReversible(b_si_ad, GaussLegendreQuadrature(6); dict_amount = 400);
                T = T_nl, h = h, solver_kwargs = reg_ad6, ref_cache, runs_dir, skip_existing,
                expected_status = :unconverged, expected_reason = "Non-polynomial solver floor"))

        # FreeKnotSpline (S=2 free knots, piecewise Gauss-4) on 1D problems
        # (2D FreeKnotSpline stalls >3 min in nested 4-stage Schur ForwardDiff compilation/solve)
        if sp.D == 1
            T_fk = min(T_nl, 10.0)
            # inner solves that end above their tolerance
            freeknot_unconverged = pid in (:perturbed_pendulum, :morse_oscillator)
            push!(recs,
                run_ode_case(
                    sp, "core-$(pid)-freeknot-s2", :free_knot, "FreeKnotSpline (S=2)",
                    () -> FreeKnotSpline(2; quadrature = GaussLegendreQuadrature(4));
                    T = T_fk, h = h, ref_cache, runs_dir, skip_existing,
                    expected_status = freeknot_unconverged ? :unconverged : :ok,
                    expected_reason = freeknot_unconverged ? "#216" : ""))
        end

        # VISE & Hybrid VISE/NN on supported problems
        if pid in (:harmonic_oscillator, :pendulum, :perturbed_pendulum,
            :morse_oscillator, :henon_heiles_qp, :kepler_e07)
            nb_v, init_v = build_vise_basis_and_init(pid, :paper_single)
            vise_reason = pid == :henon_heiles_qp ?
                          "Multi-DOF VISE / single-cosine expressivity limit" :
                          pid == :pendulum ? "#209" : ""
            push!(recs,
                run_ode_case(sp, "core-$(pid)-vise-single", :vise,
                    vise_label(pid, "VISE (single-term)"),
                    () -> VISE(nb_v, GaussLegendreQuadrature(8), init_v);
                    T = T_nl, h = h, solver_kwargs = (max_iterations = 120,), ref_cache,
                    runs_dir, skip_existing,
                    expected_status = isempty(vise_reason) ? :ok : :unconverged,
                    expected_reason = vise_reason))
            # the same run from two other starts: the outcome depends on the start
            if pid == :harmonic_oscillator
                for (tag, factor, status, reason) in (("x1p1", 1.1, :ok, ""),
                    ("x0p9", 0.9, :unconverged, "The outcome depends on the start"))
                    push!(recs,
                        run_ode_case(sp, "core-$(pid)-vise-single-$(tag)", :vise,
                            "VISE (single-term), start $(factor) × the one near the exact solution",
                            () -> VISE(nb_v, GaussLegendreQuadrature(8), factor .* init_v);
                            T = T_nl, h = h, solver_kwargs = (max_iterations = 120,), ref_cache,
                            runs_dir, skip_existing, expected_status = status,
                            expected_reason = reason))
                end
            end

            # the hybrid ends every step `Success` on the oscillator only
            nb_h, init_h = build_vise_basis_and_init(pid, :hybrid_fourier_silu)
            hybrid_ok = pid == :harmonic_oscillator
            push!(recs,
                run_ode_case(sp, "core-$(pid)-hybrid-fourier-silu",
                    :hybrid_vise_nn, vise_label(pid, "Hybrid VISE+SiLU (Fourier)"),
                    () -> VISE(nb_h, GaussLegendreQuadrature(8), init_h);
                    T = T_nl, h = h, solver_kwargs = (max_iterations = 120,), ref_cache,
                    runs_dir, skip_existing,
                    expected_status = hybrid_ok ? :ok : :unconverged,
                    expected_reason = hybrid_ok ? "" : "Hybrid prototype"))
        end

        # DenseNet (#197 audit on HO, Pendulum, PerturbedPendulum — 10 steps)
        if pid in (:harmonic_oscillator, :pendulum, :perturbed_pendulum)
            b_dn = get_densenet_basis(:tanh, 3, 3)
            push!(recs,
                run_ode_case(
                    sp, "core-$(pid)-densenet-tanh", :densenet, "DenseNet tanh (3×3)",
                    () -> DenseNet(b_dn, GaussLegendreQuadrature(4); training_epochs = 100);
                    T = 10 * h, h = h, solver_kwargs = reg, ref_cache, runs_dir, skip_existing,
                    expected_status = :unconverged, expected_reason = "#197 DenseNet default non-convergence"))
        end
    end

    write_summary_markdown(joinpath(results_dir, "summary_core.md"),
        "Core ODE Benchmark Summary (All Paper & Stress-Test Problems)", recs)
    jldsave(joinpath(runs_dir, "index_core.jld2"); recs = recs)
    return recs
end

# ---- Study 2: Canonical Symplecticity, Time-Reversibility, Jacobian Rank & Long-Time Drift ----

# `problems_subset` selects among the problems of the study, and `longtime = false` leaves out
# the long-time runs and keeps their summary file as it is.
function run_study_structure(;
        runs_dir::String = DEFAULT_ODE_RUNS,
        results_dir::String = DEFAULT_ODE_RESULTS,
        ref_cache::Dict{Any, Any} = Dict{Any, Any}(),
        problems_subset::Union{Nothing, Vector{Symbol}} = nothing,
        longtime::Bool = true
)
    selected(pid) = problems_subset === nothing || pid in problems_subset
    mkpath(runs_dir)
    mkpath(results_dir)
    catalog, _ = build_ode_problem_catalog()
    reg = (regularization_factor = 1e-5, max_iterations = 150)
    b_r3 = get_shallownet_basis(:relu3, 4)
    b_th = get_shallownet_basis(:tanh, 4)
    b_si = get_shallownet_basis(:silu, 4)
    b_r3_ad = get_shallownet_basis(:relu3, 4; symbolic = false)
    b_th_ad = get_shallownet_basis(:tanh, 4; symbolic = false)

    struct_rows = Any[]

    # The rows of which at least one audited solve ends unconverged. In the row of
    # `FreeKnotSpline`, 2 of the 8 solves end above the tolerance (#216).
    expected_unconverged = Set([
        "struct-perturbed_pendulum-hybrid", "struct-perturbed_pendulum-freeknot"])
    for pid in (:harmonic_oscillator, :perturbed_pendulum, :henon_heiles_qp, :kepler_e07),
        tag in ("sn-tanh", "sn-silu", "snrev-tanh", "snadrev-tanh")

        push!(expected_unconverged, "struct-$(pid)-$(tag)")
    end
    # The row whose status round-off decides: in some runs 1 or 2 of its 12 solves stall, at a
    # residual just above the tolerance of 1.2e-14 (#208)
    round_off = "struct-kepler_e07-snadrev-relu3"

    # `structure_status` gives the status of a row, whose `err_msg` holds the messages of the
    # diagnostics that threw. `n_unconverged` counts the solves of the symplecticity and
    # reversibility audits whose `retcode` is not `Success`, `retcode` is that of the first of
    # them, or `Success`, and `n_failed` and `max_residual` are the largest of one audited solve.
    # The kink audit applies to ReLU^k networks only.
    function audit_one(
            pid::Symbol, stem::String, family::Symbol, label::String, meth_fn, h::Float64;
            sk = (;), do_rank::Bool = true, do_kink::Bool = occursin("ReLU", label),
            eps_fd::Float64 = 1e-6)
        sp = catalog[pid]
        outcomes = Any[]
        errs = String[]
        s_def = NaN
        det_e = NaN
        rev4 = NaN
        rev20 = NaN
        rk_n = 0
        rk_r = 0
        rk_null = 0
        cond_raw = NaN
        cond_eq = NaN
        gap = NaN
        rnorm = NaN
        kink_int = -1
        kink_ext = -1
        kink_dead = -1
        try
            sm = canonical_step_map(sp, meth_fn, h; solver_kwargs = sk, outcomes)
            sd = symplecticity_defect(sm, sp.q0, sp.p0; eps_fd = eps_fd)
            s_def, det_e = sd.defect, sd.det_err
        catch e
            s_def = Inf
            det_e = Inf
            push!(errs, "symplecticity: " * sprint(showerror, e))
        end
        try
            rev4 = time_reversibility_defect(
                sp, meth_fn, h; nsteps = 4, solver_kwargs = sk, outcomes)
        catch e
            rev4 = Inf
            push!(errs, "rev4: " * sprint(showerror, e))
        end
        try
            rev20 = time_reversibility_defect(
                sp, meth_fn, h; nsteps = 20, solver_kwargs = sk, outcomes)
        catch e
            rev20 = Inf
            push!(errs, "rev20: " * sprint(showerror, e))
        end
        if do_rank
            try
                ja = jacobian_rank_audit(sp, meth_fn, h; nsteps = 2, solver_kwargs = sk)
                rk_n, rk_r, rk_null = ja.n_unknowns, ja.rank, ja.nullity
                cond_raw, cond_eq, gap, rnorm = ja.cond_raw, ja.cond_eq, ja.gap_orders,
                ja.res_norm
                m_tmp = meth_fn()
                if do_kink && m_tmp isa NonlinearIntegrators.ShallowNetMethod &&
                   !isempty(ja.x_sol)
                    ka = active_kink_audit(m_tmp, ja.x_sol, sp.D)
                    kink_int, kink_ext, kink_dead = ka.n_interior, ka.n_active_ext,
                    ka.n_dead_ext
                end
            catch e
                push!(errs, "rank: " * sprint(showerror, e))
            end
        end
        worst = worst_outcome(outcomes)
        row = (;
            stem, problem = pid, family, label, h, symp_defect = s_def, det_err = det_e,
            rev4, rev20, n_unknowns = rk_n, rank = rk_r, nullity = rk_null,
            cond_raw, cond_eq, gap_orders = gap, res_norm = rnorm,
            kink_int, kink_ext, kink_dead, worst...,
            status = structure_status(errs, worst.n_unconverged),
            expected_status = stem == round_off ? :ok_or_unconverged :
                              stem in expected_unconverged ? :unconverged : :ok,
            err_msg = join(errs, "; "))
        push!(struct_rows, row)
        return row
    end

    # Audit on Harmonic Oscillator (h=0.5), Perturbed Pendulum (h=0.5), Hénon–Heiles QP (h=0.5), Kepler e=0.7 (h=0.1)
    for (pid, h) in ((:harmonic_oscillator, 0.5), (:perturbed_pendulum, 0.5),
        (:henon_heiles_qp, 0.5), (:kepler_e07, 0.1))
        selected(pid) || continue
        audit_one(pid, "struct-$(pid)-vprk2", :vprk, "VPRKGauss(2)", () -> VPRKGauss(2), h)
        audit_one(pid, "struct-$(pid)-vprk3", :vprk, "VPRKGauss(3)", () -> VPRKGauss(3), h)
        audit_one(
            pid, "struct-$(pid)-elm-chebykan", :temporal_elm, "TemporalELM ChebyKAN (r=6)",
            () -> TemporalELM(GaussLegendreQuadrature(8); features = :chebykan, nfeatures = 6), h)
        audit_one(pid, "struct-$(pid)-elm-silu", :temporal_elm, "TemporalELM SiLU (r=6)",
            () -> TemporalELM(GaussLegendreQuadrature(8); features = :silu, nfeatures = 6), h)
        audit_one(pid, "struct-$(pid)-sn-relu3", :shallownet, "ShallowNet ReLU³ (S=4)",
            () -> ShallowNet(b_r3, GaussLegendreQuadrature(4); dict_amount = 400), h; sk = reg)
        audit_one(pid, "struct-$(pid)-sn-tanh", :shallownet, "ShallowNet tanh (S=4)",
            () -> ShallowNet(b_th, GaussLegendreQuadrature(4); dict_amount = 400), h; sk = reg)
        audit_one(pid, "struct-$(pid)-sn-silu", :shallownet, "ShallowNet SiLU (S=4)",
            () -> ShallowNet(b_si, GaussLegendreQuadrature(4); dict_amount = 400), h; sk = reg)
        audit_one(
            pid, "struct-$(pid)-snrev-relu3", :shallownet_rev, "ShallowNetRev ReLU³ (S=4)",
            () -> ShallowNetReversible(b_r3, GaussLegendreQuadrature(4); dict_amount = 400), h; sk = reg)
        audit_one(
            pid, "struct-$(pid)-snrev-tanh", :shallownet_rev, "ShallowNetRev tanh (S=4)",
            () -> ShallowNetReversible(b_th, GaussLegendreQuadrature(4); dict_amount = 400), h; sk = reg)
        audit_one(
            pid, "struct-$(pid)-snad-relu3", :shallownet_ad, "ShallowNetAD ReLU³ (S=4)",
            # Gauss-8 for AD and ADRev ReLU³, for the reason that study 1 gives
            () -> ShallowNetAutodiff(b_r3_ad, GaussLegendreQuadrature(8); dict_amount = 400), h; sk = reg)
        audit_one(pid, "struct-$(pid)-snadrev-relu3",
            :shallownet_ad_rev, "ShallowNetADRev ReLU³ (S=4)",
            () -> ShallowNetAutodiffReversible(b_r3_ad, GaussLegendreQuadrature(8); dict_amount = 400), h; sk = reg)
        audit_one(pid, "struct-$(pid)-snadrev-tanh",
            :shallownet_ad_rev, "ShallowNetADRev tanh (S=4)",
            () -> ShallowNetAutodiffReversible(b_th_ad, GaussLegendreQuadrature(4); dict_amount = 400), h; sk = reg)
        if pid in (:harmonic_oscillator, :perturbed_pendulum)
            nb_v, init_v = build_vise_basis_and_init(pid, :paper_single)
            audit_one(
                pid, "struct-$(pid)-vise", :vise, vise_label(pid, "VISE (single-term)"),
                () -> VISE(nb_v, GaussLegendreQuadrature(8), init_v), h)
            nb_h, init_h = build_vise_basis_and_init(pid, :hybrid_fourier_silu)
            audit_one(pid, "struct-$(pid)-hybrid", :hybrid_vise_nn,
                vise_label(pid, "Hybrid VISE+SiLU"),
                () -> VISE(nb_h, GaussLegendreQuadrature(8), init_h), h)
            audit_one(pid, "struct-$(pid)-freeknot", :free_knot, "FreeKnotSpline (S=2)",
                () -> FreeKnotSpline(2; quadrature = GaussLegendreQuadrature(4)), h; do_rank = false)
        end
        # Non-symplectic RK4 negative control
        sp = catalog[pid]
        sd_rk = symplecticity_defect(rk4_step_map(sp, h), sp.q0, sp.p0)
        push!(struct_rows,
            (; stem = "struct-$(pid)-rk4", problem = pid, family = :rk4,
                label = "RK4 (control)", h, symp_defect = sd_rk.defect, det_err = sd_rk.det_err,
                rev4 = NaN, rev20 = NaN, n_unknowns = 0, rank = 0, nullity = 0,
                cond_raw = NaN, cond_eq = NaN, gap_orders = NaN, res_norm = NaN,
                kink_int = -1, kink_ext = -1, kink_dead = -1, worst_outcome([])...,
                status = :ok, expected_status = :ok, err_msg = ""))
    end

    # Long-time secular drift audit (T = 250 -> 500 steps on PerturbedPendulum; T = 150 -> 300 steps on Hénon–Heiles QP)
    longtime_recs = Any[]
    for (pid, T_lt, h_lt) in ((:perturbed_pendulum, 250.0, 0.5), (
        :henon_heiles_qp, 150.0, 0.5))
        longtime && selected(pid) || continue
        sp = catalog[pid]
        push!(longtime_recs,
            run_ode_case(sp, "lt-$(pid)-vprk2", :vprk, "VPRKGauss(2)", () -> VPRKGauss(2);
                T = T_lt, h = h_lt, ref_cache, runs_dir))
        push!(longtime_recs,
            run_ode_case(sp, "lt-$(pid)-vprk3", :vprk, "VPRKGauss(3)", () -> VPRKGauss(3);
                T = T_lt, h = h_lt, ref_cache, runs_dir))
        push!(longtime_recs,
            run_ode_case(sp, "lt-$(pid)-vprk7", :vprk, "VPRKGauss(7)", () -> VPRKGauss(7);
                T = T_lt, h = h_lt, ref_cache, runs_dir))
        push!(longtime_recs,
            run_ode_case(
                sp, "lt-$(pid)-elm-chebykan", :temporal_elm, "TemporalELM ChebyKAN (r=6)",
                () -> TemporalELM(GaussLegendreQuadrature(8); features = :chebykan, nfeatures = 6);
                T = T_lt, h = h_lt, ref_cache, runs_dir))
        push!(longtime_recs,
            run_ode_case(sp, "lt-$(pid)-elm-silu", :temporal_elm, "TemporalELM SiLU (r=6)",
                () -> TemporalELM(GaussLegendreQuadrature(8); features = :silu, nfeatures = 6);
                T = T_lt, h = h_lt, ref_cache, runs_dir))
        push!(longtime_recs,
            run_ode_case(sp, "lt-$(pid)-sn-relu3", :shallownet, "ShallowNet ReLU³ (S=4)",
                () -> ShallowNet(b_r3, GaussLegendreQuadrature(4); dict_amount = 400);
                T = T_lt, h = h_lt, solver_kwargs = reg, ref_cache, runs_dir,
                expected_status = pid == :henon_heiles_qp ? :unconverged : :ok,
                expected_reason = pid == :henon_heiles_qp ? "#203" : ""))
        push!(longtime_recs,
            run_ode_case(sp, "lt-$(pid)-sn-silu", :shallownet, "ShallowNet SiLU (S=4)",
                () -> ShallowNet(b_si, GaussLegendreQuadrature(4); dict_amount = 400);
                T = T_lt, h = h_lt, solver_kwargs = reg, ref_cache, runs_dir,
                expected_status = :unconverged))
        push!(longtime_recs,
            run_ode_case(
                sp, "lt-$(pid)-snrev-tanh", :shallownet_rev, "ShallowNetRev tanh (S=4)",
                () -> ShallowNetReversible(b_th, GaussLegendreQuadrature(4); dict_amount = 400);
                T = T_lt, h = h_lt, solver_kwargs = reg, ref_cache, runs_dir,
                expected_status = :unconverged))
        push!(longtime_recs,
            run_ode_case(sp, "lt-$(pid)-snadrev-relu3", :shallownet_ad_rev,
                "ShallowNetADRev ReLU³ (S=4)",
                # Gauss-8: on Gauss-4 every step solve of both long runs fails (#201)
                () -> ShallowNetAutodiffReversible(b_r3_ad, GaussLegendreQuadrature(8); dict_amount = 400);
                T = T_lt, h = h_lt, solver_kwargs = reg, ref_cache, runs_dir))
        if pid == :perturbed_pendulum
            nb_v, init_v = build_vise_basis_and_init(pid, :paper_single)
            push!(longtime_recs,
                run_ode_case(sp, "lt-$(pid)-vise", :vise, "VISE (single-term)",
                    () -> VISE(nb_v, GaussLegendreQuadrature(8), init_v);
                    T = T_lt, h = h_lt, ref_cache, runs_dir,
                    expected_status = :unconverged, expected_reason = "#202"))
            nb_h, init_h = build_vise_basis_and_init(pid, :hybrid_fourier_silu)
            push!(longtime_recs,
                run_ode_case(sp, "lt-$(pid)-hybrid", :hybrid_vise_nn, "Hybrid VISE+SiLU",
                    () -> VISE(nb_h, GaussLegendreQuadrature(8), init_h);
                    T = T_lt, h = h_lt, ref_cache, runs_dir, expected_status = :unconverged))
        end
        push!(longtime_recs,
            run_control_case(sp, "lt-$(pid)-rk4", :rk4;
                T = T_lt, h = h_lt, ref_cache, runs_dir))
    end

    # Write Markdown summary
    open(joinpath(results_dir, "summary_structure.md"), "w") do io
        println(io, "# Structure-Preservation, Reversibility, and Jacobian Rank Audits")
        println(io)
        println(io, _env_line(longtime_recs))
        println(io)
        println(io,
            "Unconv. counts the solves of the symplecticity and reversibility audits whose `retcode` is not `Success`; their defects include the solver residual. First retcode is that of the first of them, \"—\" where there is none. Max residual is the largest absolute residual norm of all audited solves, \"—\" for a row without an audited solve.")
        println(io)
        println(io,
            "| Problem | Method | h | Status | Unconv. | First retcode | Max residual | Symp defect | |det-1| | Rev(4) | Rev(20) | Rank/N | Gap (dec) | Cond(eq) | Res norm | Kinks (int/ext/dead) |")
        println(io, "|:--|:--|--:|:--|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|")
        for r in struct_rows
            ks = r.kink_int >= 0 ? "$(r.kink_int)/$(r.kink_ext)/$(r.kink_dead)" : "—"
            rks = r.n_unknowns > 0 ? "$(r.rank)/$(r.n_unknowns)" : "—"
            st_s = status_expected(r) ? string(r.status) :
                   string(r.status) * " (exp:" * string(r.expected_status) * ")"
            println(io, "| ", r.problem, " | ", r.label,
                " | ", r.h, " | ", st_s, " | ", r.n_unconverged,
                " | ", r.n_unconverged == 0 ? "—" : r.retcode, " | ", _fmt_residual(r),
                " | ", _fmt_e(r.symp_defect),
                " | ", _fmt_e(r.det_err), " | ", _fmt_e(r.rev4), " | ", _fmt_e(r.rev20),
                " | ", rks, " | ", _fmt_e(r.gap_orders), " | ", _fmt_e(r.cond_eq),
                " | ", _fmt_e(r.res_norm), " | ", ks, " |")
        end
    end
    longtime && write_summary_markdown(joinpath(results_dir, "summary_longtime.md"),
        "Long-Time Energy Oscillation vs Secular Drift (T=150–250)", longtime_recs)
    jldsave(joinpath(runs_dir, "index_structure.jld2");
        struct_rows = struct_rows, longtime_recs = longtime_recs)
    return (; struct_rows, longtime_recs)
end

# ---- Study 3: h-Refinement Convergence & Large-Step Stability Cliff ----------

# `problems_subset` selects among the problems of the ladder.
function run_study_convergence(;
        runs_dir::String = DEFAULT_ODE_RUNS,
        results_dir::String = DEFAULT_ODE_RESULTS,
        ref_cache::Dict{Any, Any} = Dict{Any, Any}(),
        problems_subset::Union{Nothing, Vector{Symbol}} = nothing
)
    mkpath(runs_dir)
    mkpath(results_dir)
    catalog, _ = build_ode_problem_catalog()
    reg = (regularization_factor = 1e-5, max_iterations = 120)
    b_r3 = get_shallownet_basis(:relu3, 4)
    b_r3_6 = get_shallownet_basis(:relu3, 6)
    b_th = get_shallownet_basis(:tanh, 6)
    b_si = get_shallownet_basis(:silu, 6)
    b_r3_ad = get_shallownet_basis(:relu3, 4; symbolic = false)
    recs = Any[]
    # the steps h of each problem at which the ShallowNet ReLU³ S=6 rows end every step `Success`
    # (the others end unconverged, #207), at which the ADRev ReLU³ rows end unconverged and at which
    # round-off decides whether they do (#208), and at which the hybrid rows end every step
    # `Success`
    sn6_ok = Dict(:harmonic_oscillator => (0.25, 0.5, 1.0),
        :perturbed_pendulum => (0.25, 0.5, 1.0), :morse_oscillator => (0.25,),
        :henon_heiles_qp => (0.5,))
    adrev_unconverged = Dict(:harmonic_oscillator => (5.0,), :perturbed_pendulum => (5.0,),
        :morse_oscillator => (0.5, 1.0, 2.0), :henon_heiles_qp => (1.0, 2.0, 5.0),
        :kepler_e07 => (0.2, 0.4))
    adrev_round_off = Dict(:kepler_e07 => (0.025,))
    hybrid_ok = Dict(:harmonic_oscillator => (0.25, 0.5, 1.0, 2.0),
        :perturbed_pendulum => (2.0,), :morse_oscillator => (0.0625,))
    # the steps h at which inner solves of the FreeKnotSpline rows end above their tolerance (#216),
    # and those at which round-off decides whether one does
    freeknot_unconverged = Dict(:perturbed_pendulum => (0.25, 0.5, 2.0),
        :morse_oscillator => (0.25, 0.5))
    freeknot_round_off = Dict(:harmonic_oscillator => (0.25,),
        :perturbed_pendulum => (1.0,), :morse_oscillator => (0.125,))

    ladders = [
        (:harmonic_oscillator, 10.0, [0.125, 0.25, 0.5, 1.0, 2.0, 5.0]),
        (:perturbed_pendulum, 10.0, [0.125, 0.25, 0.5, 1.0, 2.0, 5.0]),
        (:morse_oscillator, 10.0, [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0]),
        (:henon_heiles_qp, 10.0, [0.125, 0.25, 0.5, 1.0, 2.0, 5.0]),
        (:kepler_e07, 2π, [0.025, 0.05, 0.1, 0.2, 0.4])
    ]

    for (pid, T_c, hs) in ladders
        problems_subset === nothing || pid in problems_subset || continue
        sp = catalog[pid]
        for h in hs
            hs_tag = replace(@sprintf("%.4g", h), "." => "p")
            sn6_conv = h in get(sn6_ok, pid, ())
            adrev_status = h in get(adrev_round_off, pid, ()) ? :ok_or_unconverged :
                           h in get(adrev_unconverged, pid, ()) ? :unconverged : :ok
            hybrid_conv = h in get(hybrid_ok, pid, ())
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-vprk2-h$(hs_tag)", :vprk,
                    "VPRKGauss(2)", () -> VPRKGauss(2);
                    T = T_c, h = h, ref_cache, runs_dir))
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-vprk3-h$(hs_tag)", :vprk,
                    "VPRKGauss(3)", () -> VPRKGauss(3);
                    T = T_c, h = h, ref_cache, runs_dir))
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-vprk4-h$(hs_tag)", :vprk,
                    "VPRKGauss(4)", () -> VPRKGauss(4);
                    T = T_c, h = h, ref_cache, runs_dir))
            # one of the two steps of h = 5 on Hénon–Heiles ends at the iteration cap
            vprk7_unconverged = pid == :henon_heiles_qp && h == 5.0
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-vprk7-h$(hs_tag)", :vprk,
                    "VPRKGauss(7)", () -> VPRKGauss(7);
                    T = T_c, h = h, ref_cache, runs_dir,
                    expected_status = vprk7_unconverged ? :unconverged : :ok,
                    expected_reason = vprk7_unconverged ? "Step beyond the solver's range" :
                                      ""))
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-elm-chebykan-h$(hs_tag)",
                    :temporal_elm, "TemporalELM ChebyKAN (r=6)",
                    () -> TemporalELM(GaussLegendreQuadrature(8); features = :chebykan, nfeatures = 6);
                    T = T_c, h = h, ref_cache, runs_dir))
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-elm-silu-h$(hs_tag)",
                    :temporal_elm, "TemporalELM SiLU (r=6)",
                    () -> TemporalELM(GaussLegendreQuadrature(8); features = :silu, nfeatures = 6);
                    T = T_c, h = h, ref_cache, runs_dir))
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-sn-relu3-s4-h$(hs_tag)",
                    :shallownet, "ShallowNet ReLU³ (S=4)",
                    () -> ShallowNet(b_r3, GaussLegendreQuadrature(4); dict_amount = 400);
                    T = T_c, h = h, solver_kwargs = reg, ref_cache, runs_dir))
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-sn-relu3-s6-h$(hs_tag)",
                    :shallownet, "ShallowNet ReLU³ (S=6)",
                    () -> ShallowNet(b_r3_6, GaussLegendreQuadrature(6); dict_amount = 400);
                    # no shift: λ = 1e-5 ends every row at the iteration cap
                    T = T_c, h = h, solver_kwargs = (max_iterations = 120,), ref_cache, runs_dir,
                    expected_status = sn6_conv ? :ok : :unconverged,
                    expected_reason = sn6_conv ? "" : "#207"))
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-sn-tanh-s6-h$(hs_tag)",
                    :shallownet, "ShallowNet tanh (S=6)",
                    () -> ShallowNet(b_th, GaussLegendreQuadrature(6); dict_amount = 400);
                    T = T_c, h = h, solver_kwargs = reg, ref_cache,
                    runs_dir, expected_status = :unconverged))
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-sn-silu-s6-h$(hs_tag)",
                    :shallownet, "ShallowNet SiLU (S=6)",
                    () -> ShallowNet(b_si, GaussLegendreQuadrature(6); dict_amount = 400);
                    T = T_c, h = h, solver_kwargs = reg, ref_cache,
                    runs_dir, expected_status = :unconverged))
            push!(recs,
                run_ode_case(sp, "conv-$(pid)-snadrev-relu3-h$(hs_tag)",
                    :shallownet_ad_rev, "ShallowNetADRev ReLU³ (S=4)",
                    # Gauss-8, for the reason that study 1 gives
                    () -> ShallowNetAutodiffReversible(b_r3_ad, GaussLegendreQuadrature(8); dict_amount = 400);
                    T = T_c, h = h, solver_kwargs = reg, ref_cache, runs_dir,
                    expected_status = adrev_status,
                    expected_reason = adrev_status == :ok ? "" : "#208"))
            if pid in (:harmonic_oscillator, :perturbed_pendulum, :morse_oscillator)
                nb_v, init_v = build_vise_basis_and_init(pid, :paper_single)
                vise_unconverged = pid == :morse_oscillator && h == 2.0
                push!(recs,
                    run_ode_case(
                        sp, "conv-$(pid)-vise-h$(hs_tag)", :vise,
                        vise_label(pid, "VISE (single-term)"),
                        () -> VISE(nb_v, GaussLegendreQuadrature(8), init_v);
                        T = T_c, h = h, ref_cache, runs_dir,
                        expected_status = vise_unconverged ? :unconverged : :ok,
                        expected_reason = vise_unconverged ? "#209" : ""))
                nb_h, init_h = build_vise_basis_and_init(pid, :hybrid_fourier_silu)
                push!(recs,
                    run_ode_case(sp, "conv-$(pid)-hybrid-h$(hs_tag)",
                        :hybrid_vise_nn, vise_label(pid, "Hybrid VISE+SiLU"),
                        () -> VISE(nb_h, GaussLegendreQuadrature(8), init_h);
                        T = T_c, h = h, ref_cache, runs_dir,
                        expected_status = hybrid_conv ? :ok : :unconverged))
                if h >= 0.125
                    freeknot_failed = pid == :morse_oscillator && h == 2.0
                    freeknot_status = freeknot_failed ? :failed :
                                      h in get(freeknot_round_off, pid, ()) ?
                                      :ok_or_unconverged :
                                      h in get(freeknot_unconverged, pid, ()) ?
                                      :unconverged : :ok
                    push!(recs,
                        run_ode_case(sp, "conv-$(pid)-freeknot-h$(hs_tag)",
                            :free_knot, "FreeKnotSpline (S=2)",
                            () -> FreeKnotSpline(2; quadrature = GaussLegendreQuadrature(4));
                            T = min(T_c, 10.0), h = h, ref_cache, runs_dir,
                            expected_status = freeknot_status,
                            expected_reason = freeknot_failed ? "#204" :
                                              freeknot_status == :ok ? "" : "#216",
                            expected_error = freeknot_failed ?
                                             "the reduced action has no minimum in z" : ""))
                end
            end
        end
    end

    write_summary_markdown(joinpath(results_dir, "summary_convergence.md"),
        "Step-Size Convergence Ladder & Large-Step Stability Audit", recs)
    jldsave(joinpath(runs_dir, "index_convergence.jld2"); recs = recs)
    return recs
end

# ---- Study 4: 10-Activation Comparison + OGA Seed & Regularization Ablation ----

function run_study_activations(;
        runs_dir::String = DEFAULT_ODE_RUNS,
        results_dir::String = DEFAULT_ODE_RESULTS,
        ref_cache::Dict{Any, Any} = Dict{Any, Any}()
)
    mkpath(runs_dir)
    mkpath(results_dir)
    catalog, _ = build_ode_problem_catalog()
    reg = (regularization_factor = 1e-5, max_iterations = 120)
    recs = Any[]

    # 4A: 10 activations on ShallowNet (S=6, R=6) across 4 problems
    shootout_problems = [
        (:harmonic_oscillator, 10.0, 0.5),
        (:perturbed_pendulum, 10.0, 0.5),
        (:morse_oscillator, 10.0, 0.25),
        (:henon_heiles_qp, 10.0, 0.5)
    ]
    for (pid, T_a, h_a) in shootout_problems
        sp = catalog[pid]
        for (akey, aname, _, bint) in ACTIVATION_CATALOG
            # ReLU³ converges every step on the oscillator (both variants), and on every problem
            # but the Morse oscillator (ADRev); every other row ends at least one step unconverged
            relu3_ok = akey == :relu3 && pid == :harmonic_oscillator
            relu3_ok_ad = akey == :relu3 && pid != :morse_oscillator
            b = get_shallownet_basis(akey, 6)
            push!(recs,
                run_ode_case(
                    sp, "act-$(pid)-sn-$(akey)-s6", :act_shootout, "SN $(aname) (S=6)",
                    () -> ShallowNet(b, GaussLegendreQuadrature(6); dict_amount = 400, bias_interval = bint);
                    T = T_a, h = h_a, solver_kwargs = reg, ref_cache, runs_dir,
                    expected_status = relu3_ok ? :ok : :unconverged, meta = (;
                        activation = akey, S = 6, variant = :shallownet)))

            b_ad = get_shallownet_basis(akey, 6; symbolic = false)
            push!(recs,
                run_ode_case(sp, "act-$(pid)-snadrev-$(akey)-s6",
                    :act_shootout_adrev, "SN-ADRev $(aname) (S=6)",
                    () -> ShallowNetAutodiffReversible(b_ad, GaussLegendreQuadrature(6);
                        dict_amount = 400, bias_interval = bint);
                    T = T_a, h = h_a, solver_kwargs = reg, ref_cache, runs_dir,
                    expected_status = relu3_ok_ad ? :ok : :unconverged, meta = (;
                        activation = akey, S = 6, variant = :snadrev)))
        end
    end

    # 4B: OGA seed & regularization λ ablation on Perturbed Pendulum (ReLU^3 S=4 vs SiLU S=6)
    sp_pp = catalog[:perturbed_pendulum]
    b_r3 = get_shallownet_basis(:relu3, 4)
    b_si = get_shallownet_basis(:silu, 6)
    seeds = [
        (:oga1d, "OGA1d", OGA1d()),
        (:oga1d_norm, "OGA1dNormalized", OGA1dNormalized()),
        (:oga1d_stable, "OGA1dStable", OGA1dStable()),
        (:oga2d, "OGA2d", OGA2d())
    ]
    for (skey, sname, sobj) in seeds
        push!(recs,
            run_ode_case(
                sp_pp, "ablate-seed-relu3-$(skey)", :ablation_seed, "ReLU³ + $(sname)",
                () -> ShallowNet(b_r3, GaussLegendreQuadrature(4);
                    initial_guess_method = sobj, dict_amount = 400);
                # no shift: the λ ablation below converges at λ = 0. The default seed OGA1d
                # converges every step; the other seeds do not.
                T = 20.0, h = 0.5, solver_kwargs = (max_iterations = 120,), ref_cache, runs_dir,
                expected_status = skey == :oga1d ? :ok : :unconverged,
                meta = (; seed = skey, activation = :relu3)))
        push!(recs,
            run_ode_case(
                sp_pp, "ablate-seed-silu-$(skey)", :ablation_seed, "SiLU + $(sname)",
                () -> ShallowNet(b_si, GaussLegendreQuadrature(6);
                    initial_guess_method = sobj, dict_amount = 400);
                T = 20.0, h = 0.5, solver_kwargs = reg, ref_cache, runs_dir,
                expected_status = :unconverged, meta = (; seed = skey, activation = :silu)))
    end

    for (ltag, λ) in (("0", 0.0), ("1e-7", 1e-7), ("1e-5", 1e-5), ("1e-3", 1e-3))
        push!(recs,
            run_ode_case(
                sp_pp, "ablate-lam-relu3-$(ltag)", :ablation_lambda, "ReLU³ λ=$(ltag)",
                () -> ShallowNet(b_r3, GaussLegendreQuadrature(4); dict_amount = 400);
                T = 20.0, h = 0.5, solver_kwargs = (
                    regularization_factor = λ, max_iterations = 200),
                # every λ of the ablation, 0 included, converges every step
                ref_cache, runs_dir, meta = (; lambda = λ, activation = :relu3)))
        push!(recs,
            run_ode_case(
                sp_pp, "ablate-lam-silu-$(ltag)", :ablation_lambda, "SiLU λ=$(ltag)",
                () -> ShallowNet(b_si, GaussLegendreQuadrature(6); dict_amount = 400);
                T = 20.0, h = 0.5, solver_kwargs = (
                    regularization_factor = λ, max_iterations = 200),
                ref_cache, runs_dir,
                expected_status = :unconverged, meta = (; lambda = λ, activation = :silu)))
    end

    write_summary_markdown(joinpath(results_dir, "summary_activations.md"),
        "10-Activation Comparison & OGA Seed / Regularization Ablation", recs)
    jldsave(joinpath(runs_dir, "index_activations.jld2"); recs = recs)
    return recs
end

# ---- Study 5: Hybrid VISE / Network Deep Dive --------------------------------

function run_study_hybrid(;
        runs_dir::String = DEFAULT_ODE_RUNS,
        results_dir::String = DEFAULT_ODE_RESULTS,
        ref_cache::Dict{Any, Any} = Dict{Any, Any}()
)
    mkpath(runs_dir)
    mkpath(results_dir)
    catalog, _ = build_ode_problem_catalog()
    recs = Any[]
    cases = [
        (:perturbed_pendulum,
            50.0,
            1.0,
            [:paper_single, :multi_tone_2, :hybrid_raw_silu,
                :hybrid_fourier_silu, :hybrid_fourier_tanh]),
        (:perturbed_pendulum,
            50.0,
            2.0,
            [:paper_single, :multi_tone_2, :hybrid_raw_silu,
                :hybrid_fourier_silu, :hybrid_fourier_tanh]),
        (:pendulum, 50.0, 1.0, [:paper_single, :multi_tone_2, :hybrid_fourier_silu]),
        (:morse_oscillator, 40.0, 0.5,
            [:paper_single, :multi_tone_2, :hybrid_fourier_silu]),
        (:henon_heiles_qp, 40.0, 1.0, [:paper_single, :multi_tone_2, :hybrid_fourier_silu]),
        (:kepler_e07, 20.0, 0.2, [:paper_single, :hybrid_fourier_silu])
    ]

    # the variants that end every step `Success`; every other variant ends unconverged
    converged = Set([
        (:perturbed_pendulum, 1.0, :paper_single),
        (:perturbed_pendulum, 2.0, :paper_single),
        (:perturbed_pendulum, 2.0, :hybrid_fourier_silu),
        (:morse_oscillator, 0.5, :paper_single),
        (:kepler_e07, 0.2, :paper_single)
    ])

    for (pid, T_h, h_h, variants) in cases
        sp = catalog[pid]
        htag = replace(@sprintf("%.3g", h_h), "." => "p")
        # GLRK references at the same (T, h)
        push!(recs,
            run_ode_case(
                sp, "hyb-$(pid)-h$(htag)-vprk2", :vprk, "VPRKGauss(2)", () -> VPRKGauss(2);
                T = T_h, h = h_h, ref_cache, runs_dir))
        push!(recs,
            run_ode_case(
                sp, "hyb-$(pid)-h$(htag)-vprk4", :vprk, "VPRKGauss(4)", () -> VPRKGauss(4);
                T = T_h, h = h_h, ref_cache, runs_dir))
        for v in variants
            nb, init = build_vise_basis_and_init(pid, v)
            lbl = v == :paper_single ? "VISE single-term" :
                  v == :multi_tone_2 ? "VISE 2-tone" :
                  v == :hybrid_raw_silu ? "Hybrid VISE+raw-t SiLU" :
                  v == :hybrid_fourier_silu ? "Hybrid VISE+Fourier-SiLU" :
                  "Hybrid VISE+Fourier-tanh"
            push!(recs,
                run_ode_case(sp, "hyb-$(pid)-h$(htag)-$(v)", :hybrid_study, lbl,
                    () -> VISE(nb, GaussLegendreQuadrature(12), init);
                    T = T_h, h = h_h, solver_kwargs = (max_iterations = 200,), ref_cache, runs_dir,
                    expected_status = (pid, h_h, v) in converged ? :ok : :unconverged,
                    meta = (; variant = v)))
        end
    end

    write_summary_markdown(joinpath(results_dir, "summary_hybrid.md"),
        "Hybrid VISE / Neural Network Ansatz Deep Dive", recs)
    jldsave(joinpath(runs_dir, "index_hybrid.jld2"); recs = recs)
    return recs
end

# ---- Study 6: Wall-Clock Time, Allocations, and Scaling Audit ----------------

function run_study_perf(;
        runs_dir::String = DEFAULT_ODE_RUNS,
        results_dir::String = DEFAULT_ODE_RESULTS
)
    mkpath(runs_dir)
    mkpath(results_dir)
    BLAS.set_num_threads(1)
    catalog, _ = build_ode_problem_catalog()
    perf_rows = Any[]

    function bench_one(
            pid::Symbol, stem::String, family::Symbol, label::String, meth_fn, h::Float64;
            nsteps::Int = 10, nrepeats::Int = 5, sk = (;))
        sp = catalog[pid]
        meth = meth_fn()
        dofs = method_unknowns_per_step(meth, sp.D)
        row = try
            p = measure_step_performance(
                sp, meth_fn, h; nsteps = nsteps, nrepeats = nrepeats, solver_kwargs = sk)
            (; stem, problem = pid, D = sp.D, family, label, dofs, h, nsteps,
                median_ms = p.median_ms_per_step, min_ms = p.min_ms_per_step,
                bytes_per_step = p.min_bytes_per_step, residual_bytes = p.residual_bytes,
                iters_last = p.iters_last, retcode = p.retcode, n_failed = p.n_failed,
                n_solves = nsteps, max_residual = p.max_residual, status = :ok,
                expected_status = :ok, err_msg = "", env = ode_environment())
        catch e
            (; stem, problem = pid, D = sp.D, family, label, dofs, h, nsteps,
                median_ms = NaN, min_ms = NaN, bytes_per_step = NaN, residual_bytes = -1,
                iters_last = -1, retcode = string(typeof(e)), NO_SOLVER_STATS...,
                n_solves = nsteps, status = :failed,
                expected_status = :ok, err_msg = sprint(showerror, e),
                env = ode_environment())
        end
        push!(perf_rows, row)
        return row
    end

    # 6A: All method families on D=1 (HO), D=2 (HH QP), D=4 (Toda 4), D=16 (Toda 16), at
    # one step count, so the per-run share of each per-step figure is equal across D
    b_r3 = get_shallownet_basis(:relu3, 4)
    b_r3_plain = get_shallownet_basis(:relu3, 4; cse = false, inplace = false)
    b_si = get_shallownet_basis(:silu, 4)
    b_r3_ad = get_shallownet_basis(:relu3, 4; symbolic = false)
    b_dn = get_densenet_basis(:tanh, 3, 3)

    for (pid, h, ns, nr) in ((:harmonic_oscillator, 0.5, 10, 5), (
        :henon_heiles_qp, 0.5, 10, 5),
        (:toda_lattice_4, 0.5, 10, 3), (:toda_lattice_16, 0.25, 10, 3))
        sk_fast = pid == :toda_lattice_16 ?
                  (regularization_factor = 1e-5, max_iterations = 15) :
                  pid == :toda_lattice_4 ?
                  (regularization_factor = 1e-5, max_iterations = 50) :
                  (regularization_factor = 1e-5, max_iterations = 100)
        bench_one(pid, "perf-$(pid)-vprk2", :vprk, "VPRKGauss(2)",
            () -> VPRKGauss(2), h; nsteps = ns, nrepeats = nr)
        bench_one(pid, "perf-$(pid)-vprk3", :vprk, "VPRKGauss(3)",
            () -> VPRKGauss(3), h; nsteps = ns, nrepeats = nr)
        bench_one(pid, "perf-$(pid)-vprk4", :vprk, "VPRKGauss(4)",
            () -> VPRKGauss(4), h; nsteps = ns, nrepeats = nr)
        Q4 = GaussLegendreQuadrature(4)
        Q8 = GaussLegendreQuadrature(8)
        B4 = Lagrange(QuadratureRules.nodes(LobattoLegendreQuadrature(4)))
        bench_one(pid, "perf-$(pid)-cgvinodal4", :cgvi, "CGVINodal(4)",
            () -> CGVINodal(B4, Q4), h; nsteps = ns, nrepeats = nr)
        bench_one(
            pid, "perf-$(pid)-elm-chebykan", :temporal_elm, "TemporalELM ChebyKAN (r=6)",
            () -> TemporalELM(Q8; features = :chebykan, nfeatures = 6), h; nsteps = ns, nrepeats = nr)
        bench_one(pid, "perf-$(pid)-elm-silu", :temporal_elm, "TemporalELM SiLU (r=6)",
            () -> TemporalELM(Q8; features = :silu, nfeatures = 6), h; nsteps = ns, nrepeats = nr)
        bench_one(
            pid, "perf-$(pid)-sn-relu3-cse", :shallownet, "ShallowNet ReLU³ (CSE+iip)",
            () -> ShallowNet(b_r3, Q4; dict_amount = 400), h; nsteps = ns, nrepeats = nr, sk = sk_fast)
        bench_one(pid, "perf-$(pid)-sn-relu3-plain",
            :shallownet_plain, "ShallowNet ReLU³ (plain)",
            () -> ShallowNet(b_r3_plain, Q4; dict_amount = 400), h; nsteps = ns, nrepeats = nr, sk = sk_fast)
        bench_one(pid, "perf-$(pid)-snrev-relu3", :shallownet_rev, "ShallowNetRev ReLU³",
            () -> ShallowNetReversible(b_r3, Q4; dict_amount = 400), h; nsteps = ns, nrepeats = nr, sk = sk_fast)
        if pid != :toda_lattice_16
            bench_one(pid, "perf-$(pid)-sn-silu", :shallownet, "ShallowNet SiLU (CSE+iip)",
                () -> ShallowNet(b_si, Q4; dict_amount = 400), h; nsteps = ns, nrepeats = nr, sk = sk_fast)
            bench_one(pid, "perf-$(pid)-snad-relu3", :shallownet_ad, "ShallowNetAD ReLU³",
                () -> ShallowNetAutodiff(b_r3_ad, Q8; dict_amount = 400), h; nsteps = ns, nrepeats = nr, sk = sk_fast)
            # on the Toda lattice some of the timed steps do not converge (#210)
            bench_one(pid, "perf-$(pid)-snadrev-relu3",
                :shallownet_ad_rev, "ShallowNetADRev ReLU³",
                () -> ShallowNetAutodiffReversible(b_r3_ad, Q8; dict_amount = 400), h; nsteps = ns, nrepeats = nr, sk = sk_fast)
        end
        if pid == :harmonic_oscillator
            nb_v, init_v = build_vise_basis_and_init(pid, :paper_single)
            bench_one(
                pid, "perf-$(pid)-vise", :vise, vise_label(pid, "VISE (single-term)"),
                () -> VISE(nb_v, GaussLegendreQuadrature(8), init_v), h; nsteps = ns, nrepeats = nr, sk = (max_iterations = 100,))
            bench_one(pid, "perf-$(pid)-vise-vprk2", :vise,
                vise_label(pid, "VISE (VPRKGauss(2)x2)"),
                () -> VISE(nb_v, GaussLegendreQuadrature(8), init_v;
                    extrapolation_integrator = VPRKGauss(2), extrapolation_substep = 2),
                h; nsteps = ns, nrepeats = nr, sk = (max_iterations = 100,))
            nb_h, init_h = build_vise_basis_and_init(pid, :hybrid_fourier_silu)
            bench_one(pid, "perf-$(pid)-hybrid", :hybrid_vise_nn,
                vise_label(pid, "Hybrid VISE+SiLU"),
                () -> VISE(nb_h, GaussLegendreQuadrature(8), init_h), h; nsteps = ns, nrepeats = nr, sk = (max_iterations = 100,))
            bench_one(pid, "perf-$(pid)-freeknot", :free_knot, "FreeKnotSpline (S=2)",
                () -> FreeKnotSpline(2; quadrature = Q4), h; nsteps = 3, nrepeats = 3)
            bench_one(pid, "perf-$(pid)-densenet", :densenet, "DenseNet tanh (3×3)",
                () -> DenseNet(b_dn, Q4; training_epochs = 20), h; nsteps = 2, nrepeats = 3,
                sk = (regularization_factor = 1e-5, max_iterations = 30))
        end
    end

    # 6B: Warm basis build time comparison
    basis_timings = Any[]
    for (lbl, fn) in [
        ("ShallowNetBasis ReLU³ S=4 (CSE+iip)",
            () -> ShallowNetBasis{Float64}(relu_k(3), 4; cse = true, inplace = true)),
        ("ShallowNetBasis ReLU³ S=4 (plain)",
            () -> ShallowNetBasis{Float64}(relu_k(3), 4; cse = false, inplace = false)),
        ("ShallowNetBasis SiLU S=6 (CSE+iip)",
            () -> ShallowNetBasis{Float64}(silu_act, 6; cse = true, inplace = true)),
        ("ShallowNetBasis ReLU³ S=4 (symbolic=false)",
            () -> ShallowNetBasis{Float64}(relu_k(3), 4; symbolic = false)),
        ("DenseNetBasis tanh (3×3)", () -> DenseNetBasis{Float64}(tanh, 3, 3)),
        ("TemporalELMBasis ChebyKAN (r=6, R=8)",
            () -> TemporalELMBasis{Float64}(:chebykan, 6, GaussLegendreQuadrature(8))),
        ("TemporalELMBasis SiLU (r=6, R=8)",
            () -> TemporalELMBasis{Float64}(:silu, 6, GaussLegendreQuadrature(8)))
    ]
        _PERF_SINK[] = fn()  # warm
        ts = [1e3 * (@elapsed _PERF_SINK[] = fn()) for _ in 1:3]
        bs = minimum(@allocated(_PERF_SINK[] = fn()) for _ in 1:3)
        push!(basis_timings, (; label = lbl, median_ms = median(ts), bytes = bs))
    end

    # Write Markdown summary
    open(joinpath(results_dir, "summary_perf.md"), "w") do io
        println(io, "# Wall-Clock Time, Allocation, and Hot-Path `residual!` Audit")
        println(io)
        println(io, _env_line(perf_rows))
        println(io)
        println(io,
            "Method: `BLAS.set_num_threads(1)`, one prebuilt integrator per row, warmed before timing. Per-step figures are one N-step run divided by N (median ms and minimum bytes over repeats); they include the per-run cost of solution storage and run setup, so rows compare per step only at equal N. A retcode other than `Success` means the timed runs contain unconverged steps. Failed steps and Max residual are the largest number of failed steps and the largest absolute residual norm of one timed run; both are \"—\" for a run that raised.")
        println(io)
        println(io,
            "| Problem | D | Method | DOFs | N | Retcode | Failed steps | Max residual | Median ms/step | Min ms/step | Bytes/step | `residual!` bytes | Last iters |")
        println(io, "|:--|--:|:--|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|")
        for r in perf_rows
            println(io, "| ", r.problem, " | ", r.D, " | ", r.label, " | ", r.dofs, " | ",
                r.nsteps, " | ", r.retcode, " | ", _fmt_failed(r), " | ",
                _fmt_residual(r), " | ",
                isnan(r.median_ms) ? "—" : @sprintf("%.3f", r.median_ms), " | ",
                isnan(r.min_ms) ? "—" : @sprintf("%.3f", r.min_ms), " | ",
                isnan(r.bytes_per_step) ? "—" : @sprintf("%.0f", r.bytes_per_step), " | ",
                r.residual_bytes < 0 ? "—" : string(r.residual_bytes), " | ",
                r.iters_last < 0 ? "—" : string(r.iters_last), " |")
        end
        println(io)
        println(io, "## Warm Basis Construction")
        println(io)
        println(io, "| Basis | Median ms | Bytes |")
        println(io, "|:--|--:|--:|")
        for b in basis_timings
            println(io, "| ", b.label, " | ",
                @sprintf("%.3f", b.median_ms), " | ", b.bytes, " |")
        end
    end
    jldsave(joinpath(runs_dir, "index_perf.jld2"); perf_rows = perf_rows, basis_timings = basis_timings)
    return (; perf_rows, basis_timings)
end

# Whether a row ends with its `expected_status`. The value `:ok_or_unconverged` marks a row whose
# status round-off decides, and stands for `:ok` and `:unconverged`.
function status_expected(r)
    return r.status == r.expected_status ||
           (r.expected_status == :ok_or_unconverged && r.status in (:ok, :unconverged))
end

"""
    ode_unexpected(rows)

Return the rows whose `status` differs from their `expected_status`, in both directions: a row
expected `:ok` that does not converge, and a row expected `:unconverged` or `:failed` that ends
`:ok`, whose marking is then stale. A row expected `:ok_or_unconverged`, whose status round-off
decides, is returned unless it ends `:ok` or `:unconverged`. A row that ends `:failed` as
expected is returned too when its `err_msg` does not contain its `expected_error`, so another
error does not pass as the expected one. A row without `expected_error` matches any error
message.
"""
function ode_unexpected(rows)
    return filter(rows) do r
        !status_expected(r) ||
            (r.status == :failed && !occursin(get(r, :expected_error, ""), r.err_msg))
    end
end

function run_tag(tag::Symbol; kwargs...)
    if tag == :selfcheck
        return run_ode_diagnostics_selfchecks()
    elseif tag == :core
        return run_study_core(; kwargs...)
    elseif tag == :structure
        return run_study_structure(; kwargs...)
    elseif tag == :convergence
        return run_study_convergence(; kwargs...)
    elseif tag == :activations
        return run_study_activations(; kwargs...)
    elseif tag == :hybrid
        return run_study_hybrid(; kwargs...)
    elseif tag == :perf
        return run_study_perf(; kwargs...)
    else
        throw(ArgumentError("Unknown tag: $tag"))
    end
end
