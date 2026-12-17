"""The built-in feature families of [`TemporalELMBasis`](@ref)."""
const TEMPORAL_ELM_FEATURES = (
    :chebykan, :silu, :mish, :gelu, :tanh, :sin, :swish, :snake, :rational)

# Closed-form activation value and first derivative `(σ(z), σ'(z))` at working precision `T`.
@inline function _elm_activation_val_deriv(family::Symbol, z::T) where {T}
    if family === :tanh
        t = tanh(z)
        return t, one(T) - t * t
    elseif family === :sin
        return sin(z), cos(z)
    elseif family === :silu
        s = inv(one(T) + exp(-z))
        return z * s, s * (one(T) + z * (one(T) - s))
    elseif family === :swish
        β = T(2)
        s = inv(one(T) + exp(-β * z))
        return z * s, s * (one(T) + β * z * (one(T) - s))
    elseif family === :mish
        u = z > zero(T) ? z + log1p(exp(-z)) : log1p(exp(z))
        s = inv(one(T) + exp(-z))
        t = tanh(u)
        return z * t, t + z * (one(T) - t * t) * s
    elseif family === :gelu
        c = sqrt(T(2) / T(pi))
        k = T(0.044715)
        u = c * (z + k * z * z * z)
        up = c * (one(T) + T(3) * k * z * z)
        t = tanh(u)
        half = T(0.5)
        return half * z * (one(T) + t),
        half * (one(T) + t) + half * z * (one(T) - t * t) * up
    elseif family === :snake
        α = T(4 // 5)
        s = sin(α * z)
        return z + (s * s) / α, one(T) + sin(T(2) * α * z)
    else # :rational
        d = one(T) + z * z
        return z / d, (one(T) - z * z) / (d * d)
    end
end

# Chebyshev polynomials `T_n(z)` and `U_{n-1}(z)` (with `U_{-1} = 0`) by three-term recurrence.
@inline function _elm_chebyshev(n::Int, z::T) where {T}
    t0, t1 = one(T), z
    u0, u1 = zero(T), one(T)
    n == 0 && return t0, u0
    for _ in 2:n
        t0, t1 = t1, T(2) * z * t1 - t0
        u0, u1 = u1, T(2) * z * u1 - u0
    end
    return t1, u1
end

# Palindromic input weights and biases on `z = 2τ - 1 ∈ [-1, 1]`: each pair `(w_k, b_k)` and
# `(-w_k, b_k)` maps into itself under time reversal `τ ↦ 1 - τ` (`z ↦ -z`). When `nfeatures`
# is odd, the trailing feature has `(w, b) = (0, 1)` so `σ(1)` yields a non-zero even bubble.
function _elm_feature_draws(::Type{T}, nf::Int, seed::Int) where {T}
    rng = Random.Xoshiro(seed)
    weights = Vector{T}(undef, nf)
    biases = Vector{T}(undef, nf)
    npairs = nf ÷ 2
    denom = max(npairs - 1, 1)
    for k in 1:npairs
        w = 0.6 + 2.6 * (k - 1) / denom
        b = -1.4 + 2.8 * (k - 1) / denom + 0.15 * (2.0 * rand(rng) - 1.0)
        weights[2k - 1] = T(w)
        biases[2k - 1] = T(b)
        weights[2k] = T(-w)
        biases[2k] = T(b)
    end
    if isodd(nf)
        weights[nf] = zero(T)
        biases[nf] = one(T)
    end
    return weights, biases
end

# Raw bubbled feature `4τ(1-τ) g_j(τ)` and its `τ`-derivative at `τ ∈ [0, 1]`.
@inline function _elm_raw_bubbled_feature(
        family::Symbol, weights::Vector{T}, biases::Vector{T}, j::Int, τ::T) where {T}
    z = T(2) * τ - one(T)
    if family === :chebykan
        g, u = _elm_chebyshev(j - 1, z)
        gτ = T(2) * T(j - 1) * u
    else
        w = weights[j]
        σ, σp = _elm_activation_val_deriv(family, w * z + biases[j])
        g = σ
        gτ = σp * T(2) * w
    end
    env = T(4) * τ * (one(T) - τ)
    envτ = T(4) * (one(T) - T(2) * τ)
    return env * g, envτ * g + env * gτ
end

"""
    TemporalELMBasis{T}(features, nfeatures, quadrature; seed = 1234, rtol = nothing)

Orthonormalised bubble feature basis on normalised slab time `τ ∈ [0, 1]` for
[`TemporalELM`](@ref).

Each raw feature carries the bubble envelope `4τ(1 - τ)` so every basis function vanishes
identically at `τ = 0` and `τ = 1`. Two-pass weighted SVD followed by weighted QR at the nodes
and weights `(c, b)` of `quadrature` trims singular values below
`max(rtol, min(R, nfeatures) * eps(T)) * σ₁` and produces an orthonormal basis `Φ ∈ ℝ^{R×r}`
satisfying `Φᵀ diag(b) Φ = Iᵣ` to round-off, together with its exact `τ`-derivative `Φτ` and
the linear map `transform ∈ ℝ^{nfeatures×r}` from raw bubbled features to orthonormal modes.
A rule that does not integrate `Φτ` exactly leaves `s = Φτᵀ b ≠ 0`, although
`∫₀¹ Φₘ'(τ) dτ = 0`, and the step would then not converge. When `‖s‖` exceeds the same cut
relative to `‖diag(b)^{1/2} Φτ‖`, a third pass removes the direction `s` from the coefficients,
so that `Φτᵀ b = 0` and `r` falls by one.

# Arguments

  - `features::Symbol`: one of `TEMPORAL_ELM_FEATURES` (`:chebykan`, `:silu`, `:mish`, `:gelu`,
    `:tanh`, `:sin`, `:swish`, `:snake`, `:rational`).
  - `nfeatures::Int`: number of raw features (`≥ 1`).
  - `quadrature::QuadratureRule{T}`: quadrature rule on `[0, 1]` (`T === Float32` or `Float64`).

# Keywords

  - `seed::Int = 1234`: deterministic seed for activation bias jitter.
  - `rtol = nothing`: relative singular-value threshold in `[0, 1)`; defaults to
    `max(T(1e-10), 1000 * eps(T))`.
"""
struct TemporalELMBasis{T, NNODES, QT <: QuadratureRule{T, NNODES}} <: Basis{T}
    family::Symbol
    nfeatures::Int
    r::Int
    seed::Int
    rtol::T
    quadrature::QT
    weights::Vector{T}
    biases::Vector{T}
    Φ::Matrix{T}
    Φτ::Matrix{T}
    transform::Matrix{T}
    singular_values::Vector{T}

    function TemporalELMBasis{T}(
            features::Symbol, nfeatures::Int, quadrature::QT;
            seed::Int = 1234,
            rtol::Union{Nothing, Real} = nothing) where {T, NNODES,
            QT <: QuadratureRule{T, NNODES}}
        (T === Float32 || T === Float64) ||
            throw(ArgumentError("TemporalELMBasis requires Float32 or Float64, got $T"))
        any(isequal(features), TEMPORAL_ELM_FEATURES) ||
            throw(ArgumentError("TemporalELMBasis: features must be one of " *
                                "$(TEMPORAL_ELM_FEATURES), got $(repr(features))"))
        nfeatures ≥ 1 ||
            throw(ArgumentError("TemporalELMBasis: nfeatures must be at least 1, got " *
                                "$nfeatures"))
        cut = if rtol === nothing
            max(T(1e-10), T(1000) * eps(T))
        else
            c = T(rtol)
            (isfinite(c) && zero(T) ≤ c < one(T)) ||
                throw(ArgumentError("TemporalELMBasis: rtol must be finite and in [0, 1), " *
                                    "got $rtol"))
            c
        end

        nodes = QuadratureRules.nodes(quadrature)
        qweights = QuadratureRules.weights(quadrature)
        R = length(nodes)
        all(w -> isfinite(w) && w > zero(T), qweights) ||
            throw(ArgumentError("TemporalELMBasis: quadrature weights must be strictly positive"))
        sw = T[sqrt(w) for w in qweights]

        weights, biases = _elm_feature_draws(T, nfeatures, seed)
        F = Matrix{T}(undef, R, nfeatures)
        Fτ = Matrix{T}(undef, R, nfeatures)
        @inbounds for j in 1:nfeatures, i in 1:R

            F[i, j], Fτ[i, j] = _elm_raw_bubbled_feature(
                features, weights, biases, j, nodes[i])
        end

        # Pass 1: weighted SVD to reveal numerical rank and trim redundant features.
        sv = svd!(sw .* F)
        σ = sv.S
        (isempty(σ) || σ[1] ≤ zero(T) || !isfinite(σ[1])) &&
            throw(ArgumentError("TemporalELMBasis: weighted feature matrix has rank 0"))
        eff_cut = max(cut, T(min(R, nfeatures)) * eps(T))
        r = count(s -> s > eff_cut * σ[1], σ)
        r ≥ 1 ||
            throw(ArgumentError("TemporalELMBasis: no feature survived rtol = $cut"))

        transform = sv.V[:, 1:r] * Diagonal(inv.(σ[1:r]))
        Φ0 = F * transform

        # Pass 2: weighted QR re-orthonormalisation so `Φᵀ diag(b) Φ = Iᵣ` to round-off.
        Rmat = qr(sw .* Φ0).R
        signs = T[Rmat[i, i] < zero(T) ? -one(T) : one(T) for i in 1:r]
        Rpos = UpperTriangular(Diagonal(signs) * Rmat)
        Φ = Φ0 / Rpos
        Φτ = (Fτ * transform) / Rpos
        transform = transform / Rpos

        # Pass 3: consistency. `∫₀¹ Φₘ'(τ) dτ = Φₘ(1) - Φₘ(0) = 0`, but a rule that does not
        # integrate `Φτ` exactly leaves `s = Φτᵀ b ≠ 0`, which couples the bubbles to the chord
        # velocity and makes the step inconsistent. Restrict the coefficients to `sᵀa = 0`.
        s = Φτ' * qweights
        if norm(s) > eff_cut * norm(sw .* Φτ)
            Z = nullspace(permutedims(s))
            Φ = Φ * Z
            Φτ = Φτ * Z
            transform = transform * Z
            r -= 1
        end

        new{T, NNODES, QT}(features, nfeatures, r, seed, cut, quadrature,
            weights, biases, Φ, Φτ, transform, σ)
    end
end

CompactBasisFunctions.nbasis(b::TemporalELMBasis) = b.r
GeometricBase.nnodes(b::TemporalELMBasis) = nnodes(b.quadrature)

"""
    evaluate_elm_basis(basis::TemporalELMBasis{T}, τs::AbstractVector{T}) -> Matrix{T}

Evaluate the `r` orthonormal bubble basis functions of `basis` at the normalised times
`τs ⊂ [0, 1]`, returning a `length(τs) × r` matrix.
"""
function evaluate_elm_basis(basis::TemporalELMBasis{T}, τs::AbstractVector{T}) where {T}
    N = length(τs)
    F = Matrix{T}(undef, N, basis.nfeatures)
    @inbounds for j in 1:(basis.nfeatures), i in 1:N

        F[i, j], _ = _elm_raw_bubbled_feature(
            basis.family, basis.weights, basis.biases, j, τs[i])
    end
    return F * basis.transform
end

function Base.show(io::IO, basis::TemporalELMBasis{T}) where {T}
    print(io, "TemporalELMBasis{", T, "}(features = :", basis.family,
        ", nfeatures = ", basis.nfeatures, ", rank = ", basis.r,
        ", nnodes = ", nnodes(basis), ")")
end
