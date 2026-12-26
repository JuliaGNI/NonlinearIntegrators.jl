# One Galerkin variational step with three dictionaries of trial functions: a polynomial, frozen
# features, and moving features.
#
# On a step from t to t + h, with τ = (s - t) / h ∈ [0, 1] and z = 2τ - 1, each degree of freedom
# follows
#
#   q(τ) = q₀ + τ δ + Σⱼ yⱼ φⱼ(τ) + τ(1 - τ) Σₙ cₙ σ(wₙ z + bₙ),
#
# where every φⱼ vanishes at both ends. The φⱼ span the polynomials up to a degree and, for frozen
# features, also the functions τ(1 - τ) σ(wₙ z + bₙ) with given wₙ and bₙ. Only the moving
# dictionary has the last sum. The unknowns of a degree of freedom are [δ; y; c; w; b], and
# 1 + length(y) + 3S is their number. A converged step makes the discrete action
# h Σⱼ bⱼ L(t + cⱼh, q(cⱼ), q̇(cⱼ)) stationary, with the momentum p₀ = -∂S/∂q₀ at the start, and
# returns p₁ = ∂S/∂q₁.
#
# Include `ode_benchmark_problems.jl` and `ode_benchmark_diagnostics.jl` before this file.

using ForwardDiff
using GeometricEquations: LODEProblem, functions, initialguess
using GeometricIntegratorsBase
using GeometricIntegratorsBase: LODEMethod
using GeometricSolutions
using LinearAlgebra
using Random

# ---- 1. Activations: σ, σ′ and σ″ ---------------------------------------------

struct Activation{F, G, H}
    name::Symbol
    σ::F
    dσ::G
    ddσ::H
end

const FEATURE_ACTIVATIONS = (
    tanh = Activation(:tanh, tanh, z -> 1 - tanh(z)^2, z -> -2 * tanh(z) * (1 - tanh(z)^2)),
    sin = Activation(:sin, sin, cos, z -> -sin(z)),
    relu3 = Activation(:relu3, z -> max(z, zero(z))^3, z -> 3 * max(z, zero(z))^2,
        z -> 6 * max(z, zero(z)))
)

function feature_activation(name::Symbol)
    haskey(FEATURE_ACTIVATIONS, name) && return FEATURE_ACTIVATIONS[name]
    throw(ArgumentError("the activation $(repr(name)) is not one of " *
                        "$(join(keys(FEATURE_ACTIVATIONS), ", "))"))
end

# ---- 2. The method -------------------------------------------------------------

# The tolerance of the relative residual in units of eps(T), for every dictionary.
const FEATURE_TOLERANCE = 32.0

"""
    FeatureGalerkin

One step method with a dictionary of trial functions. Build it with [`polynomial_galerkin`](@ref),
[`frozen_galerkin`](@ref), [`fitted_galerkin`](@ref) or [`moving_galerkin`](@ref). Each of them takes
the keywords

- `nodes`: the number R of nodes of the Gauss rule of a step, more than the unknowns per degree of
  freedom and at most 80. The default is 32 for up to 24 unknowns N, else N + 8. The kinks of
  `:relu3` cut the step into m intervals, and for m > 1 each has a rule of max(8, ⌈R/m⌉) nodes;
- `tolerance`: the largest relative residual of a converged step, in units of eps(T). A step refuses
  one that T rounds to 0 or to infinity;
- `max_iterations`: of Newton's method.
"""
struct FeatureGalerkin{A <: Activation} <: LODEMethod
    kind::Symbol                 # :polynomial, :frozen, :fitted or :moving
    degree::Int                  # of the polynomial part
    activation::A                # not used by a polynomial
    neurons::Int                 # features per degree of freedom
    w::Matrix{Float64}           # given slopes and biases, neurons × D; empty for a draw
    b::Matrix{Float64}
    seed::Int
    starts::Int                  # of the fit in each step
    nodes::Int
    tolerance::Float64
    max_iterations::Int

    function FeatureGalerkin(kind, degree, activation, neurons, w, b, seed, starts;
            nodes = nothing, tolerance = FEATURE_TOLERANCE, max_iterations = 100)
        degree >= 1 ||
            throw(ArgumentError("the polynomial degree must be at least 1, got $degree"))
        neurons >= 0 || throw(ArgumentError("the number of features is negative: $neurons"))
        starts >= 1 || throw(ArgumentError("a fit needs at least 1 start, got $starts"))
        max_iterations >= 1 ||
            throw(ArgumentError("max_iterations must be at least 1, got $max_iterations"))
        isfinite(tolerance) && tolerance > 0 ||
            throw(ArgumentError("the tolerance must be positive and finite, got $tolerance"))
        # in a wider type, because the product of a large count wraps
        N = degree + widemul(kind === :moving ? 3 : 1, neurons)
        R = something(nodes, max(N + 8, 32))
        R > N ||
            throw(ArgumentError("$R nodes for $N unknowns: a step needs more nodes than " *
                                "unknowns per degree of freedom"))
        # above 90 nodes the weights of the Gauss rule of QuadratureRules lose their accuracy
        R <= 80 || throw(ArgumentError("$R nodes: the rule of a step has at most 80"))
        new{typeof(activation)}(kind, degree, activation, neurons, w, b, seed, starts, R,
            tolerance, max_iterations)
    end
end

const NO_WEIGHTS = zeros(0, 0)

"""
    polynomial_galerkin(N)

The polynomial of degree `N`, with `N` unknowns per degree of freedom.
"""
function polynomial_galerkin(N::Integer; kwargs...)
    FeatureGalerkin(
        :polynomial, Int(N), feature_activation(:tanh), 0, NO_WEIGHTS, NO_WEIGHTS,
        1, 1; kwargs...)
end

"""
    frozen_galerkin(σ, S; seed = 1)
    frozen_galerkin(σ, w, b; degree = 3)

A polynomial and features that no step changes, with the activation `σ`: `:tanh`, `:sin` or
`:relu3`. The first form draws `S` features beside the polynomial of degree 3; the second takes the
slopes `w` and biases `b`, one column per degree of freedom.
"""
function frozen_galerkin(σ::Symbol, S::Integer; seed::Integer = 1, kwargs...)
    FeatureGalerkin(:frozen, 3, feature_activation(σ), Int(S), NO_WEIGHTS, NO_WEIGHTS,
        Int(seed), 1; kwargs...)
end

function frozen_galerkin(σ::Symbol, w::AbstractMatrix{<:Real}, b::AbstractMatrix{<:Real};
        degree::Integer = 3, kwargs...)
    size(w) == size(b) && !isempty(w) ||
        throw(ArgumentError("w and b need one size with an entry, got $(size(w)) and $(size(b))"))
    W, B = Matrix{Float64}(w), Matrix{Float64}(b)
    all(isfinite, W) && all(isfinite, B) ||
        throw(ArgumentError("w or b holds a number that is not finite in Float64"))
    FeatureGalerkin(
        :frozen, Int(degree), feature_activation(σ), size(W, 1), W, B, 1, 1; kwargs...)
end

"""
    fitted_galerkin(σ, S; seed = 1, starts = 4)

The control of the moving dictionary: before each step the features are fitted to the polynomial
step, as the start of a moving step is, and then held fixed. The features depend on the state at
the start of the step, so the step is not symplectic.
"""
function fitted_galerkin(
        σ::Symbol, S::Integer; seed::Integer = 1, starts::Integer = 4, kwargs...)
    FeatureGalerkin(:fitted, 3, moving_activation(σ, S), Int(S), NO_WEIGHTS, NO_WEIGHTS,
        Int(seed), Int(starts); kwargs...)
end

"""
    moving_galerkin(σ, S; seed = 1, starts = 4)

The polynomial of degree 3 and `S` features whose slopes and biases the step solves for, with the
activation `σ`: `:tanh` or `:sin`. The solve starts at the best of `starts` fits of the features to
the step of the polynomial of degree 3 + 3S, which has the same number of unknowns. That first
step has at least min(80, 3 + 3S + 8) nodes, also where `nodes` is smaller.

The solve can end `:stalled` or `:maxiters` with a residual far above round-off, on some problems of
the catalogue in most steps. Only a step whose record has `converged = true` makes the discrete
action stationary to the tolerance. Any other step need not be symplectic. A run keeps the other
steps, so give the share of converged steps beside each error of a run.
"""
function moving_galerkin(
        σ::Symbol, S::Integer; seed::Integer = 1, starts::Integer = 4, kwargs...)
    FeatureGalerkin(:moving, 3, moving_activation(σ, S), Int(S), NO_WEIGHTS, NO_WEIGHTS,
        Int(seed), Int(starts); kwargs...)
end

function moving_activation(σ, S)
    S >= 1 || throw(ArgumentError("a fit needs at least 1 feature, got $S"))
    σ === :relu3 &&
        throw(ArgumentError("relu3 has no moving or fitted form here: use `FreeKnotSpline`"))
    return feature_activation(σ)
end

"""The number of unknowns per degree of freedom."""
unknowns(m::FeatureGalerkin) = m.degree + (m.kind === :moving ? 3 : 1) * m.neurons

"""
    draw_features(S, D, seed) -> (w, b)

`S` features for each of `D` degrees of freedom: slopes of the magnitude 0.6 to 3.2 with
alternating signs, and centres -b/w uniform in z ∈ [-1, 1], the whole step.
"""
function draw_features(S::Integer, D::Integer, seed::Integer)
    rng = Xoshiro(seed)
    w, b = zeros(S, D), zeros(S, D)
    for k in 1:D
        for i in 1:S
            w[i, k] = (isodd(i) ? 1 : -1) * (0.6 + 2.6 * rand(rng))
        end
        for i in 1:S
            b[i, k] = -w[i, k] * (2 * rand(rng) - 1)
        end
    end
    return w, b
end

# ---- 3. The trial space --------------------------------------------------------

# The functions φⱼ are orthonormal in ∫₀¹ φ′ψ′ dτ. They are formed in `BigFloat`, so that the
# features stay independent where their Gram matrix is singular in the working precision.
struct TrialSpace{A <: Activation}
    degree::Int
    activation::A
    w::Matrix{Float64}                      # the frozen features, neurons × D
    b::Matrix{Float64}
    moving::Int                             # moving features per degree of freedom
    transform::Vector{Matrix{BigFloat}}     # from the raw functions to the φⱼ
end

# The unknowns [δ; y; c; w; b] of the degree of freedom k are `range_of(space, k)`; `fixed` counts y.
fixed(space::TrialSpace, k) = size(space.transform[k], 2)
block(space::TrialSpace, k) = 1 + fixed(space, k) + 3 * space.moving
dimension(space::TrialSpace) = length(space.transform)
offset(space::TrialSpace, k) = sum(l -> block(space, l), 1:(k - 1); init = 0)
range_of(space::TrialSpace, k) = offset(space, k) .+ (1:block(space, k))
total(space::TrialSpace) = offset(space, dimension(space) + 1)

# The raw functions τ(1 - τ) Pⱼ(z), with the Legendre polynomials Pⱼ of the degrees 0 to
# `degree - 2`, and τ(1 - τ) σ(wz + b), with their τ-derivatives.
function raw_functions(degree, act, w, b, τs)
    m = degree - 1
    A = zeros(BigFloat, length(τs), m + length(w))
    dA = zero(A)
    for (i, x) in enumerate(τs)
        τ = big(x)
        z, e, de = 2τ - 1, τ * (1 - τ), 1 - 2τ
        P, Pm, dP, dPm = big(1.0), big(0.0), big(0.0), big(0.0)
        for j in 1:m
            A[i, j], dA[i, j] = e * P, de * P + 2e * dP
            Pn = ((2j - 1) * z * P - (j - 1) * Pm) / j
            dPn = ((2j - 1) * (P + z * dP) - (j - 1) * dPm) / j
            P, Pm, dP, dPm = Pn, P, dPn, dP
        end
        for n in eachindex(w)
            y = big(w[n]) * z + big(b[n])
            A[i, m + n] = e * act.σ(y)
            dA[i, m + n] = de * act.σ(y) + 2e * big(w[n]) * act.dσ(y)
        end
    end
    return A, dA
end

# Gram–Schmidt, twice, in the inner product with the weights `W`. A function that depends on the
# ones before it is dropped.
function orthonormal_transform(dA, W)
    n = size(dA, 2)
    T = zeros(BigFloat, n, 0)
    Q = zeros(BigFloat, size(dA, 1), 0)
    dot_W(x, y) = sum(W .* x .* y)
    for j in 1:n
        x, t = dA[:, j], BigFloat[i == j for i in 1:n]
        full = sqrt(dot_W(x, x))
        for _ in 1:2, l in axes(Q, 2)

            r = dot_W(Q[:, l], x)
            x -= r * Q[:, l]
            t -= r * T[:, l]
        end
        left = sqrt(dot_W(x, x))
        left > big"1e-30" * full || continue
        Q, T = hcat(Q, x / left), hcat(T, t / left)
    end
    return T
end

# The kinks of `:relu3` features in τ, at which a composite rule is cut. A slope of zero gives a
# number that is not finite, which `composite_rule` skips.
function feature_kinks(act, w, b)
    act.name === :relu3 ? vec((1 .- b ./ w) ./ 2) : Float64[]
end

# The nodes of the Gauss rule of the transform, on each interval between the kinks: the fewest that
# are exact for φ′ψ′ of each polynomial degree N < 80 that a step takes.
const TRANSFORM_NODES = 79

function TrialSpace(m::FeatureGalerkin, D::Integer, w = m.w, b = m.b)
    if m.kind === :frozen && isempty(w) && m.neurons > 0
        w, b = draw_features(m.neurons, D, m.seed)
    end
    moving = m.kind === :moving ? m.neurons : 0
    (moving > 0 || m.neurons == 0) && ((w, b) = (zeros(0, D), zeros(0, D)))
    size(w, 2) == D || throw(ArgumentError("the features have $(size(w, 2)) columns for " *
                        "$D degrees of freedom"))
    transform = map(1:D) do k
        wₖ, bₖ = w[:, k], b[:, k]
        rule = composite_rule(feature_kinks(m.activation, wₖ, bₖ), 1, TRANSFORM_NODES)
        dA = raw_functions(m.degree, m.activation, wₖ, bₖ, rule.τ)[2]
        orthonormal_transform(dA, big.(rule.w))
    end
    return TrialSpace(m.degree, m.activation, w, b, moving, transform)
end

# The trial functions φⱼ at the points `τ` with the weights `w`, for each degree of freedom.
struct Tables{T}
    τ::Vector{T}
    w::Vector{T}
    Φ::Vector{Matrix{T}}
    dΦ::Vector{Matrix{T}}
end

function Tables{T}(space::TrialSpace, τ, w) where {T}
    raw = [raw_functions(space.degree, space.activation, space.w[:, k], space.b[:, k], τ)
           for k in 1:dimension(space)]
    return Tables{T}(
        T.(τ), T.(w), [Matrix{T}(A * space.transform[k]) for (k, (A, _)) in enumerate(raw)],
        [Matrix{T}(dA * space.transform[k]) for (k, (_, dA)) in enumerate(raw)])
end

# The tangents ∂q/∂xᵢ and ∂q′/∂xᵢ of one degree of freedom at the point j, and the values q and q′.
function curve!(g, dg, space::TrialSpace, tab::Tables{T}, k, x, q₀, j) where {T}
    τ = tab.τ[j]
    r, S = fixed(space, k), space.moving
    g[1], dg[1] = τ, one(T)
    q, dq = q₀ + τ * x[1], x[1]
    for i in 1:r
        g[1 + i], dg[1 + i] = tab.Φ[k][j, i], tab.dΦ[k][j, i]
        q += x[1 + i] * g[1 + i]
        dq += x[1 + i] * dg[1 + i]
    end
    z, e, de = 2τ - 1, τ * (1 - τ), 1 - 2τ
    act = space.activation
    for n in 1:S
        c, w, b = x[1 + r + n], x[1 + r + S + n], x[1 + r + 2S + n]
        y = w * z + b
        s, s1, s2 = act.σ(y), act.dσ(y), act.ddσ(y)
        i = 1 + r + n
        g[i], dg[i] = e * s, de * s + 2e * w * s1
        g[i + S], dg[i + S] = c * e * z * s1, c * (de * z * s1 + 2e * (s1 + w * z * s2))
        g[i + 2S], dg[i + 2S] = c * e * s1, c * (de * s1 + 2e * w * s2)
        q += c * g[i]
        dq += c * dg[i]
    end
    return q, dq
end

# ---- 4. The discrete equations --------------------------------------------------

# What a step holds fixed: the functions of the problem, the time, the step and the state.
struct StepData{T, TH, TF, TP}
    ϑ::TH
    f::TF
    params::TP
    t::T
    h::T
    q::Vector{T}
    p::Vector{T}
end

"""
    discrete_equations(space, tab, data, x) -> (; F, p, momentum, length)

The gradient `F` of the discrete action in the unknowns `x`, with `p₀ + ∂S/∂q₀` in the place of
the derivative in δ; the momentum `p` at the end; and the scales of the step: the largest of |p₀|,
|∂L/∂q̇| and |h ∂L/∂q| at the nodes, and the largest displacement from q₀ at the nodes.
"""
function discrete_equations(space::TrialSpace, tab::Tables{T}, data::StepData{T},
        x::AbstractVector{X}) where {T, X}
    D, h = dimension(space), data.h
    F = zeros(X, length(x))
    p₁ = zeros(X, D)
    g = [zeros(X, block(space, k)) for k in 1:D]
    dg = [zeros(X, block(space, k)) for k in 1:D]
    Q, V, P, E = zeros(X, D), zeros(X, D), zeros(X, D), zeros(X, D)
    momentum, len = X(maximum(abs, data.p)), zero(X)
    for k in 1:D
        F[offset(space, k) + 1] = data.p[k]
    end
    for j in eachindex(tab.τ)
        τ, w = tab.τ[j], tab.w[j]
        for k in 1:D
            q, dq = curve!(
                g[k], dg[k], space, tab, k, view(x, range_of(space, k)), data.q[k], j)
            Q[k], V[k] = q, dq / h
            len = max(len, abs(q - data.q[k]))
        end
        t = data.t + τ * h
        data.ϑ(P, t, Q, V, data.params)
        data.f(E, t, Q, V, data.params)
        for k in 1:D
            o = offset(space, k)
            momentum = max(momentum, abs(P[k]), abs(h * E[k]))
            F[o + 1] += w * ((1 - τ) * h * E[k] - P[k])
            for i in 2:block(space, k)
                F[o + i] += w * (P[k] * dg[k][i] + h * E[k] * g[k][i])
            end
            p₁[k] += w * (P[k] + τ * h * E[k])
        end
    end
    return (; F, p = p₁, momentum, length = len)
end

# `true` for the slopes and biases, whose equations have the unit of an action.
function inner_unknowns(space::TrialSpace)
    reduce(vcat,
        [[i > 1 + fixed(space, k) + space.moving for i in 1:block(space, k)]
         for k in 1:dimension(space)])
end

# The scale of each equation: the momentum, times the length for a slope or a bias. The scale 1
# replaces a zero, which occurs only where every term of the equation is zero.
function equation_scales(e)
    s = iszero(e.momentum) ? one(e.momentum) : e.momentum
    l = iszero(e.length) ? one(e.length) : e.length
    return s, l
end

function relative_equations(F, inner, s, l)
    [inner[i] ? F[i] / s / l : F[i] / s for i in eachindex(F)]
end

function relative_residual(inner, e)
    maximum(abs, relative_equations(e.F, inner, equation_scales(e)...))
end

# ---- 5. The solver --------------------------------------------------------------

# Newton's method with a pseudo-inverse and backtracking, on the relative equations. Singular values
# below eps^(7/10) of the largest are cut: a zero output weight, or two equal features, leaves
# directions in which the action does not change. `start_p` is the end momentum of the start.
function solve_equations(
        equations, inner, x::Vector{T}; tolerance, max_iterations) where {T}
    e = equations(x)
    start_p = e.p
    iterations = 0
    chunk = ForwardDiff.Chunk(min(length(x), 4))
    config = ForwardDiff.JacobianConfig(y -> equations(y).F, x, chunk)
    # the state is an argument: a closure over a variable that the loop assigns does not infer
    result(status, x, e, iterations) = (; x, e, start_p, iterations, status)
    while true
        all(isfinite, e.F) && all(isfinite, e.p) && isfinite(e.momentum) &&
        isfinite(e.length) || return result(:nonfinite, x, e, iterations)
        s, l = equation_scales(e)
        # the equations of the slopes are products of a momentum and a length, which need their digits
        any(inner) && !(floatmin(T) / eps(T) < s * l < floatmax(T) * eps(T)) &&
            return result(:nonfinite, x, e, iterations)
        relative_residual(inner, e) <= tolerance &&
            return result(:converged, x, e, iterations)
        iterations == max_iterations && return result(:maxiters, x, e, iterations)
        # the chunk size is a value, so the type of the result does not infer
        J = ForwardDiff.jacobian(y -> equations(y).F, x, config, Val(false))::Matrix{T}
        columns = [inner[i] ? one(T) : l for i in eachindex(x)]
        G = reduce(hcat, [relative_equations(view(J, :, i), inner, s, l) .* columns[i]
                          for i in eachindex(x)])
        all(isfinite, G) || return result(:nonfinite, x, e, iterations)
        r = relative_equations(e.F, inner, s, l)
        U = svd(G)
        rank = count(>(eps(T)^T(7 // 10) * U.S[1]), U.S)
        dx = -columns .* (U.V[:, 1:rank] * ((U.U[:, 1:rank]' * r) ./ U.S[1:rank]))
        iterations += 1
        α, accepted = one(T), false
        for _ in 1:12
            y = x .+ α .* dx
            trial = equations(y)
            # `false` for a trial that is not finite
            if norm(relative_equations(trial.F, inner, s, l)) < (1 - α / 10000) * norm(r)
                x, e, accepted = y, trial, true
                break
            end
            α /= 2
        end
        accepted || return result(:stalled, x, e, iterations)
    end
end

# ---- 6. The fit of the features --------------------------------------------------

# The largest slope and bias of a fitted feature.
const LARGEST_SLOPE = 100.0

# The velocities of the features, d/dτ [τ(1 - τ) σ(wz + b)], and their derivatives in w and b.
function feature_velocities(act, w, b, τs)
    A, Aw, Ab = (zeros(length(τs), length(w)) for _ in 1:3)
    for n in eachindex(w), (i, τ) in enumerate(τs)

        z, e, de = 2τ - 1, τ * (1 - τ), 1 - 2τ
        y = w[n] * z + b[n]
        s, s1, s2 = act.σ(y), act.dσ(y), act.ddσ(y)
        A[i, n] = de * s + 2e * w[n] * s1
        Aw[i, n] = de * z * s1 + 2e * (s1 + w[n] * z * s2)
        Ab[i, n] = de * s1 + 2e * w[n] * s2
    end
    return A, Aw, Ab
end

# Fit `target` ≈ [B A(w, b)] c in the 2-norm by variable projection: Levenberg–Marquardt in (w, b)
# with the Jacobian of G. H. Golub and V. Pereyra, The Differentiation of Pseudo-Inverses and
# Nonlinear Least Squares Problems Whose Variables Separate, SIAM Journal on Numerical Analysis 10
# (1973), 413–432, doi:10.1137/0710036. `B` holds the velocities of the fixed functions; `sw` is
# the weight of each row, which `B` and `target` already have.
function fit_features(act, B, sw, τs, target, w, b; iterations = 60)
    S, r = length(w), size(B, 2)
    function project(z)
        A, Aw, Ab = feature_velocities(act, z[1:S], z[(S + 1):(2S)], τs)
        M = hcat(B, sw .* A)
        Mp = pinv(M; rtol = 1e-12)
        c = Mp * target
        return (; residual = target - M * c, c, M, Mp, Aw = sw .* Aw, Ab = sw .* Ab)
    end
    z = vcat(w, b)
    fit = project(z)
    μ = 1e-2
    for _ in 1:iterations
        J = zeros(length(target), 2S)
        for i in 1:(2S)
            n = i <= S ? i : i - S
            a = i <= S ? fit.Aw[:, n] : fit.Ab[:, n]
            J[:, i] = -(a - fit.M * (fit.Mp * a)) * fit.c[r + n] -
                      fit.Mp[r + n, :] * dot(a, fit.residual)
        end
        damping = [max(sum(abs2, view(J, :, i)), 1e-14) for i in 1:(2S)]
        progress = false
        for _ in 1:12
            y = z - vcat(J, Diagonal(sqrt.(μ .* damping))) \ vcat(fit.residual, zeros(2S))
            if maximum(abs, y) <= LARGEST_SLOPE      # `false` for a NaN
                trial = project(y)
                if norm(trial.residual) < norm(fit.residual)
                    progress = norm(trial.residual) < (1 - 1e-6) * norm(fit.residual)
                    z, fit, μ = y, trial, max(μ / 5, 1e-15)
                    break
                end
            end
            μ *= 4
        end
        progress || break
    end
    return (; w = z[1:S], b = z[(S + 1):(2S)], c = fit.c, error = norm(fit.residual))
end

# The best of `m.starts` fits for the degree of freedom k. The number of the start sets the seed and
# the factor 1 to 4 on the drawn slopes and biases. The smallest fit error wins, and the first start
# wins a tie.
function best_fit(m::FeatureGalerkin, k, D, B, fine, target)
    best = nothing
    sw = sqrt.(fine.w)
    # the fit sees a target of the size 1, because its damping has an absolute floor
    scale = maximum(abs, target)
    iszero(scale) && (scale = one(scale))
    for i in 1:m.starts
        w, b = draw_features(m.neurons, D, 1000 * m.seed + i)
        factor = i % 4 + 1
        fit = fit_features(m.activation, sw .* B, sw, fine.τ, sw .* (target ./ scale),
            factor * w[:, k], factor * b[:, k])
        (best === nothing || fit.error < best.error) && (best = fit)
    end
    return (; best.w, best.b, c = scale .* best.c, error = scale * best.error)
end

# ---- 7. One step -----------------------------------------------------------------

struct FeatureStepper{T, M <: FeatureGalerkin, SP <: TrialSpace, NP}
    method::M
    space::SP
    step::Tables{T}              # the nodes of the step
    fine::Tables{T}              # the nodes of the diagnostics and of the fit
    primitive::Matrix{T}         # the integrals from 0 to each of these nodes
    start::NP                    # the stepper of the polynomial start, or nothing
end

# The nodes per panel of the diagnostics and of the fit. They grow with the unknowns, for a moving or
# fitted dictionary with those of its polynomial start, so that the three share one rule.
function diagnostic_order(m::FeatureGalerkin)
    max(8, cld(m.degree + (m.kind === :frozen ? 1 : 3) * m.neurons, 2))
end

function FeatureStepper{T}(m::FeatureGalerkin, D::Integer, w = m.w, b = m.b) where {T}
    # a fitted dictionary gets its space in each step, and holds that of the polynomial until then
    space = m.kind === :fitted && isempty(w) ?
            TrialSpace(polynomial_galerkin(m.degree), D) : TrialSpace(m, D, w, b)
    # a kink lies on an edge between two Gauss rules
    kinks = feature_kinks(m.activation, space.w, space.b)
    fine = fine_rule(Float64; breaks = kinks, order = diagnostic_order(m))
    pieces = length(composite_rule(kinks, 1, 1).lengths)
    rule = composite_rule(kinks, 1, pieces == 1 ? m.nodes : max(8, cld(m.nodes, pieces)))
    N = m.degree + 3 * m.neurons
    start = m.kind in (:moving, :fitted) && isempty(w) ?
            FeatureStepper{T}(
        polynomial_galerkin(
            N; nodes = min(80, max(m.nodes, N + 8)), tolerance = m.tolerance,
            max_iterations = m.max_iterations),
        D) : nothing
    return FeatureStepper(m, space, Tables{T}(space, rule.τ, rule.w),
        Tables{T}(space, fine.τ, fine.w), Matrix{T}(fine.primitive), start)
end

function solve_step(s::FeatureStepper{T}, data::StepData{T}, x₀::Vector{T}) where {T}
    tolerance = T(s.method.tolerance) * eps(T)
    isfinite(tolerance) && tolerance > 0 || throw(ArgumentError(
        "the tolerance of $(s.method.tolerance) eps is $tolerance in $T"))
    inner = inner_unknowns(s.space)
    r = solve_equations(x -> discrete_equations(s.space, s.step, data, x), inner, x₀;
        tolerance, max_iterations = s.method.max_iterations)
    return (; r..., residual = relative_residual(inner, r.e))
end

function displacement(s::FeatureStepper, x)
    [x[offset(s.space, k) + 1] for k in 1:dimension(s.space)]
end

# The chord with the slope v̄(t, q, p), the start of a linear dictionary.
function chord_start(s::FeatureStepper{T}, data::StepData{T}, v̄) where {T}
    x = zeros(T, total(s.space))
    v = zeros(T, length(data.q))
    v̄(v, data.t, data.q, data.p, data.params)
    for k in eachindex(v)
        x[offset(s.space, k) + 1] = data.h * v[k]
    end
    return x
end

# The start from the polynomial step with the unknowns `x`: its end point, and the fit of the
# features to its velocity. Returns the stepper of the step, its start and the L² error of the fit.
function fitted_start(s::FeatureStepper{T, FeatureGalerkin{A}}, polynomial,
        x) where {T, A <: Activation}
    m, D = s.method, dimension(s.space)
    fine = fine_rule(Float64; order = diagnostic_order(m))
    δ = displacement(polynomial, x)
    # the velocity dq/dτ of the polynomial step minus δ, for each degree of freedom
    targets = map(1:D) do k
        y = Float64.(x[range_of(polynomial.space, k)[2:end]])
        Float64.(polynomial.fine.dΦ[k]) * y
    end
    fits = [best_fit(m, k, D, Float64.(s.fine.dΦ[k]), fine, targets[k]) for k in 1:D]
    error = sqrt(sum(fit -> fit.error^2, fits))
    if m.kind === :moving
        x₀ = reduce(vcat, [T.(vcat(δ[k], fits[k].c, fits[k].w, fits[k].b)) for k in 1:D])
        return s, x₀, error
    end
    w, b = reduce(hcat, [fit.w for fit in fits]), reduce(hcat, [fit.b for fit in fits])
    # the constructor chooses its type from the kind, which the compiler does not see
    fitted = FeatureStepper{T}(m, D, w, b)::FeatureStepper{
        T, FeatureGalerkin{A}, TrialSpace{A}, Nothing}
    # least squares, because the φⱼ′ are not orthonormal on the nodes of `fine`
    sw = sqrt.(fine.w)
    x₀ = reduce(vcat,
        [vcat(δ[k], T.((sw .* Float64.(fitted.fine.dΦ[k])) \ (sw .* targets[k])))
         for k in 1:D])
    return fitted, x₀, error
end

"""
    feature_step(stepper, data, v̄; start = nothing)

One step. `start` replaces the start of the solve, a vector of unknowns in the layout of the head
of this file; a fitted dictionary takes none. A curve that overflows, from `start` or from `data`,
can throw the `DomainError` of `sin(Inf)`, where the problem or the activation calls `sin`. Returns
the record of the step without its diagnostics:

- `stepper` that solved it, and its unknowns `x`;
- `q` and `p` at the end of the step;
- `status`, one of `:converged`, `:maxiters`, `:stalled` and `:nonfinite`; `converged`; and
  `iterations`;
- `residual`, the largest relative equation, with the scales `momentum` and `length`;
- `start_status`, that of the polynomial step before the fit, `:chord` for a linear dictionary or
  `:given`; the end `start_q`, `start_p` of the start; and `fit_error`, the L² error of dq/dτ of
  the fit, `NaN` where there is none.

A step from an equilibrium away from zero, such as a pendulum that hangs at rest on its stretched
spring, can end `:stalled` although its end point is exact to round-off. The residual is relative to
the momentum and to h ∂L/∂q, which vanish there up to round-off.
"""
function feature_step(s::FeatureStepper{T}, data::StepData{T}, v̄; start = nothing) where {T}
    if start !== nothing
        s.method.kind === :fitted && throw(ArgumentError(
            "a fitted dictionary takes no start: its features come from a fit"))
        return solve_from(s, data, start, :given, T(NaN))
    end
    s.start === nothing &&
        return solve_from(s, data, chord_start(s, data, v̄), :chord, T(NaN))
    first_solve = solve_step(s.start, data, chord_start(s.start, data, v̄))
    first_solve.status === :nonfinite && return failed_step(s, data, first_solve.status)
    fitted, x₀, fit_error = fitted_start(s, s.start, first_solve.x)
    return solve_from(fitted, data, x₀, first_solve.status, fit_error)
end

# The step of `s` from the unknowns `start`, and its record. A function of its own, because the
# stepper of a fitted dictionary has another type than the one that `feature_step` gets.
function solve_from(s::FeatureStepper{T}, data::StepData{T}, start, start_status,
        fit_error) where {T}
    length(start) == total(s.space) || throw(DimensionMismatch(
        "the start has $(length(start)) unknowns, and the step has $(total(s.space))"))
    x₀ = Vector{T}(start)
    r = solve_step(s, data, x₀)
    r.status === :nonfinite && return failed_step(s, data, start_status)
    return (;
        stepper = s, r.x, q = data.q .+ displacement(s, r.x), r.e.p, r.status,
        converged = r.status === :converged, r.iterations, r.residual, r.e.momentum,
        r.e.length, start_status, start_q = data.q .+ displacement(s, x₀), r.start_p,
        fit_error = T(fit_error))
end

function failed_step(s::FeatureStepper{T}, data, start_status) where {T}
    nan = fill(T(NaN), length(data.q))
    return (;
        stepper = s, x = T[], q = nan, p = nan, status = :nonfinite, converged = false,
        iterations = 0, residual = T(NaN), momentum = T(NaN), length = T(NaN), start_status,
        start_q = nan, start_p = nan, fit_error = T(NaN))
end

"""
    step_features(step) -> (w, b)

The slopes and biases of the features of a step, neurons × D.
"""
function step_features(step)
    space = step.stepper.space
    S = space.moving
    S == 0 && return copy(space.w), copy(space.b)
    ends = [last(range_of(space, k)) for k in 1:dimension(space)]
    return [step.x[e - 2S + n] for n in 1:S, e in ends],
    [step.x[e - S + n] for n in 1:S, e in ends]
end

# The values q and the velocities dq/dt of a step at the points of `tab`, each D × length(tab.τ).
function sample_curve(step, data::StepData{T}, tab::Tables{T}) where {T}
    space = step.stepper.space
    D, M = dimension(space), length(tab.τ)
    Q, V = zeros(T, D, M), zeros(T, D, M)
    for k in 1:D
        g, dg = zeros(T, block(space, k)), zeros(T, block(space, k))
        for j in 1:M
            Q[k, j], dq = curve!(
                g, dg, space, tab, k, view(step.x, range_of(space, k)), data.q[k], j)
            V[k, j] = dq / data.h
        end
    end
    return Q, V
end

"""
    step_curve(step, data, τ) -> (q, v)

The trial curve of a step and its velocity dq/dt at `τ ∈ [0, 1]`.
"""
function step_curve(step, data::StepData{T}, τ::Real) where {T}
    Q, V = sample_curve(step, data, Tables{T}(step.stepper.space, [τ], [one(T)]))
    return vec(Q), vec(V)
end

# The largest residual on more nodes of a resolved step, relative to its dual residual.
const LARGEST_QUADRATURE_SHARE = 0.1

"""
    step_diagnostics(step, data, problem) ->
        (; dual_residual, dual_relative, refined_residual, resolved)

The residuals of a step on the nodes of a [`fine_rule`](@ref): the two numbers of
[`dual_residual`](@ref), and the relative residual of the equations of the step with that rule in
the place of its own. `resolved` says that the quadrature rule of the step does not decide its
result: the last number is at most `LARGEST_QUADRATURE_SHARE` of `dual_relative`, or at most
100 eps.

The rule has 8 panels, cut at the kinks of `:relu3`, with max(8, ⌈n/2⌉) nodes on each. Here n is the
number of unknowns per degree of freedom, and 3 + 3S for `S` moving or fitted features. With the
default `nodes` it has more nodes than the rule of the step, except where n ≤ 16 and the kinks
include the seven edges between the panels: there both rules are the same. With 64 or more given
`nodes` it can be another rule and not a larger one, such as 64 nodes against 80 for n ≤ 16 and no
kink.
"""
function step_diagnostics(step, data::StepData{T}, problem) where {T}
    isempty(step.x) && return (; dual_residual = T(NaN), dual_relative = T(NaN),
        refined_residual = T(NaN), resolved = false)
    space, tab = step.stepper.space, step.stepper.fine
    r = dual_residual(problem, data.t, data.h, sample_curve(step, data, tab)...;
        rule = (; tab.τ, tab.w, step.stepper.primitive))
    refined = relative_residual(
        inner_unknowns(space), discrete_equations(space, tab, data, step.x))
    return (;
        dual_residual = r.dual, dual_relative = r.relative, refined_residual = refined,
        resolved = refined <= max(T(LARGEST_QUADRATURE_SHARE) * r.relative, 100 * eps(T)))
end

# ---- 8. A run ---------------------------------------------------------------------

const FEATURE_RETCODES = (
    converged = GeometricSolutions.ReturnCode.Success,
    maxiters = GeometricSolutions.ReturnCode.MaxIters,
    stalled = GeometricSolutions.ReturnCode.Stalled,
    nonfinite = GeometricSolutions.ReturnCode.Unstable)

function check_feature_run(problem, T)
    T === Float32 || T === Float64 ||
        throw(ArgumentError("the step runs in Float32 or Float64, and the problem holds $T"))
    h = T(timestep(problem))
    isfinite(h) && !iszero(h) ||
        throw(ArgumentError("the time step must be finite and not zero in $T, got $h"))
    s = initial_conditions(problem)
    all(isfinite, s.q) && all(isfinite, s.p) && all(isfinite, timespan(problem)) ||
        throw(ArgumentError("the initial data hold a number that is not finite"))
end

"""
    integrate(problem::LODEProblem, method::FeatureGalerkin; diagnostics = true) -> (solution, steps)

Run the method. `steps` holds one record per step: its number `n`, its `data`, the entries of
[`feature_step`](@ref), the calls of the force as `evaluations` and `partials` (see
`EvaluationCounter`), and with `diagnostics` the entries of [`step_diagnostics`](@ref), whose own
calls are not counted.

A step that does not converge stays in the run with its last iterate; a step that is not finite
ends the run, and the solution is `NaN` from that step on. A step that throws, as
[`feature_step`](@ref) can for a curve that overflows, gives no solution. `solution.retcode` is that
of the first step that did not converge, or `Unstable` for a run that ended early.
"""
function GeometricIntegratorsBase.integrate(problem::LODEProblem, m::FeatureGalerkin;
        diagnostics::Bool = true)
    T = GeometricIntegratorsBase.datatype(problem)
    check_feature_run(problem, T)
    counted, counter = counted_problem(problem)
    fs, v̄ = functions(counted), initialguess(counted).v
    solution = GeometricSolution(problem)
    h, params = T(timestep(problem)), GeometricIntegratorsBase.parameters(problem)
    q, p = Vector{T}(vec(solution.q[0])), Vector{T}(vec(solution.p[0]))
    stepper = FeatureStepper{T}(m, length(q))
    steps = NamedTuple[]
    for n in 1:ntime(solution)
        data = StepData(fs.ϑ, fs.f, params, T(solution.t[n - 1]), h, q, p)
        counter.values, counter.partials = 0, 0
        step = feature_step(stepper, data, v̄)
        cost = (; evaluations = counter.values, partials = counter.partials)
        extra = diagnostics ? step_diagnostics(step, data, problem) : (;)
        push!(steps, (; n, data, step..., cost..., extra...))
        step.status === :nonfinite && break
        q, p = step.q, step.p
        solution.q[n] = copy(q)
        solution.p[n] = copy(p)
    end
    ended = !isempty(steps) && last(steps).status === :nonfinite
    for n in (length(steps) + !ended):ntime(solution)
        solution.q[n] = fill(T(NaN), length(q))
        solution.p[n] = fill(T(NaN), length(p))
    end
    write_outcome!(solution, steps, ended)
    return solution, identity.(steps)
end

function write_outcome!(solution, steps, ended)
    failed = filter(s -> !s.converged, steps)
    n_status(code) = count(s -> s.status === code, steps)
    R = GeometricIntegratorsBase.datatype(solution)
    solution.retcode = ended ? FEATURE_RETCODES.nonfinite :
                       isempty(failed) ? FEATURE_RETCODES.converged :
                       FEATURE_RETCODES[first(failed).status]
    solution.stats = GeometricSolutions.IntegrationStats{R}(length(steps) - ended,
        sum(s -> s.iterations, steps; init = 0), length(failed), n_status(:maxiters),
        n_status(:stalled), 0, 0, n_status(:nonfinite), 0,
        maximum(s -> s.residual * s.momentum, steps; init = zero(R)))
end

# ---- 9. The best approximation of a curve --------------------------------------------

"""
    best_approximation(method, velocity) -> (; error, w, b)

The error of the best trial curve of `method` for a curve on [0, 1] with the given end points:
the L² norm of the difference of the velocities, relative to that of the velocity minus its mean,
over all degrees of freedom together; and the features of the best curve. A constant velocity gives
the error 0. `velocity` is a D × M matrix of dq/dτ at the nodes of `fine_rule(Float64)`. For the
moving and fitted dictionaries the error is that of the best of `method.starts` fits, an upper
bound.

The norm and the best curve are those of the 64 nodes of `fine_rule(Float64)`, so for a polynomial of
high degree the error lies below the L² error. For the velocity P₁ + … + P_N in the Legendre
polynomials of z and the degree N it is lower by 1e-8 of the L² error at N = 12, 6e-5 at N = 16,
1 % at N = 20, 14 % at N = 24 and 90 % at N = 36, and by more for a velocity that holds more of the
degrees above N.
"""
function best_approximation(m::FeatureGalerkin, velocity::AbstractMatrix{<:Real})
    fine = fine_rule(Float64)
    D = size(velocity, 1)
    size(velocity, 2) == length(fine.τ) || throw(DimensionMismatch(
        "the velocity has $(size(velocity, 2)) columns for $(length(fine.τ)) nodes"))
    all(isfinite, velocity) || throw(ArgumentError("the velocity is not finite"))
    fits = m.kind in (:moving, :fitted)
    space = fits ? TrialSpace(polynomial_galerkin(m.degree), D) : TrialSpace(m, D)
    tab = Tables{Float64}(space, fine.τ, fine.w)
    w, b = fits ? (zeros(m.neurons, D), zeros(m.neurons, D)) :
           (copy(space.w), copy(space.b))
    # one factor for all entries, so that no square leaves the range of the numbers
    scale = maximum(abs, velocity)
    iszero(scale) && (scale = one(scale))
    left, whole = 0.0, 0.0
    for k in 1:D
        v = Float64.(velocity[k, :] ./ scale)
        v .-= sum(fine.w .* v)
        whole += sum(fine.w .* v .^ 2)
        if fits
            fit = best_fit(m, k, D, tab.dΦ[k], fine, v)
            w[:, k], b[:, k] = fit.w, fit.b
            left += fit.error^2
        else
            # least squares, because the φⱼ′ are not orthonormal on the nodes of `fine`
            A, y = sqrt.(fine.w) .* tab.dΦ[k], sqrt.(fine.w) .* v
            left += sum(abs2, y - A * (A \ y))
        end
    end
    # the entries are at most 1, so a smaller norm is the round-off of the mean
    constant = sqrt(whole) <= 16 * eps()
    return (; error = constant ? 0.0 : sqrt(left / whole), w, b)
end
