"""
    TemporalELM(basis::TemporalELMBasis{T}; record_grid_points = 41)
    TemporalELM(quadrature::QuadratureRule{T}; features = :chebykan, nfeatures = 6,
                seed = 1234, rtol = nothing, record_grid_points = 41)

Variational ODE integrator on a fixed, state-independent orthonormal bubble feature space
[`TemporalELMBasis`](@ref).

On a step `[tₙ, tₙ + h]` with normalised time `τ = (t - tₙ) / h ∈ [0, 1]`, each coordinate `d`
follows the strong chord-plus-bubble lift

```math
q_{h,d}(\\tau) = (1 - \\tau) q_{n,d} + \\tau q_{n+1,d} + \\sum_{m=1}^{r} a_{m,d} \\Phi_m(\\tau),
```

where every `Φₘ` vanishes at `τ = 0` and `τ = 1` and satisfies `Φᵀ diag(b) Φ = Iᵣ`. The step
unknowns are `x = [qₙ₊₁; a₁; …; aᵣ]` of length `D(r + 1)` with no Lagrange multiplier.
Stationarity of the discrete action `S_d(qₙ, qₙ₊₁, a)` gives the discrete Euler–Lagrange
system

- `pₙ + ∂_{qₙ} S_d = 0` (`D` equations),
- `∂_{aₘ} S_d = 0` (`r D` equations),

and the discrete Legendre transform `pₙ₊₁ = ∂_{qₙ₊₁} S_d` updates the momentum after the solve.
Because the trial space is linear in its coefficients and independent of the state, the step
map is symplectic by construction (`issymplectic == true`). Newton's method solves the step with
`LUFactorization()`, and its default `f_abstol` is `7500 eps(T)`, `T` the element type of the
problem: 1.7e-12 in `Float64` and 8.9e-4 in `Float32`.

With `features = :chebykan` and `r` features, all kept by the rank cut, the trial space is the
polynomials of degree `r + 1`. The step is then that of the continuous Galerkin variational
integrator of that degree on the same quadrature rule: degree 7 for the default `r = 6`. A rule
with fewer than `r` nodes does not keep all the features.
"""
struct TemporalELM{T, NNODES, BT <: TemporalELMBasis{T, NNODES}} <: LODEMethod
    basis::BT
    b::SVector{NNODES, T}
    c::SVector{NNODES, T}
    record_grid_points::Int

    function TemporalELM(basis::BT;
            record_grid_points::Int = 41) where {
            T, NNODES, BT <: TemporalELMBasis{T, NNODES}}
        record_grid_points ≥ 2 ||
            throw(ArgumentError("TemporalELM: record_grid_points must be at least 2, got " *
                                "$record_grid_points"))
        b = SVector{NNODES, T}(QuadratureRules.weights(basis.quadrature))
        c = SVector{NNODES, T}(QuadratureRules.nodes(basis.quadrature))
        new{T, NNODES, BT}(basis, b, c, record_grid_points)
    end
end

function TemporalELM(quadrature::QuadratureRule{T};
        features::Symbol = :chebykan,
        nfeatures::Int = 6,
        seed::Int = 1234,
        rtol::Union{Nothing, Real} = nothing,
        record_grid_points::Int = 41) where {T}
    basis = TemporalELMBasis{T}(features, nfeatures, quadrature; seed = seed, rtol = rtol)
    return TemporalELM(basis; record_grid_points = record_grid_points)
end

GeometricBase.basis(method::TemporalELM) = method.basis
CompactBasisFunctions.nbasis(method::TemporalELM) = nbasis(method.basis)
quadrature(method::TemporalELM) = method.basis.quadrature
GeometricBase.nnodes(method::TemporalELM) = nnodes(method.basis)

GeometricIntegratorsBase.isexplicit(::Union{TemporalELM, Type{<:TemporalELM}}) = false
GeometricIntegratorsBase.isimplicit(::Union{TemporalELM, Type{<:TemporalELM}}) = true
GeometricIntegratorsBase.issymmetric(::Union{TemporalELM, Type{<:TemporalELM}}) = missing
GeometricIntegratorsBase.issymplectic(::Union{TemporalELM, Type{<:TemporalELM}}) = true

function default_solver(::TemporalELM)
    GeometricSolvers.Newton(;
        linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.Backtracking())
end

# GeometricIntegratorsBase's bundle with `f_abstol = 7500 eps(T)`: ten times the largest residual
# floor of the step solve, which scales with `eps(T)`. The floor is at most 750 eps(T) on the
# problems of `scripts/temporal_elm_tolerance_floor.jl`, both feature families and both
# precisions, and the double pendulum sets it; GeometricIntegratorsBase's `8 eps(T)` lies below the
# floor there. A caller's `f_abstol` wins.
function GeometricIntegratorsBase.default_options(
        method::TemporalELM, problem::GeometricProblem)
    options = invoke(GeometricIntegratorsBase.default_options,
        Tuple{GeometricMethod, GeometricProblem}, method, problem)
    merge(options, (; f_abstol = 7500 * eps(datatype(problem))))
end

"""
    TemporalELMCache{ST}(ics, r, R, Φ_rec, τ_rec)

Pre-allocated working cache for [`TemporalELM`](@ref). Stores the flat unknown vector
`x = [qₙ₊₁; a₁; …; aᵣ]`, stage evaluations `(Q, V, P, F)`, and the precomputed recording-grid
basis matrix `Φ_rec` so `initial_guess!`, `residual!`, `update!`, and `record_finer_solution!`
all run without heap allocations.
"""
struct TemporalELMCache{ST} <: IODEIntegratorCache{ST}
    x::Vector{ST}

    q̄::Vector{ST}
    p̄::Vector{ST}

    q̃::Vector{ST}
    p̃::Vector{ST}
    ṽ::Vector{ST}
    f̃::Vector{ST}

    Q::Vector{Vector{ST}}
    P::Vector{Vector{ST}}
    V::Vector{Vector{ST}}
    F::Vector{Vector{ST}}

    stage_values::Matrix{ST}
    Φ_rec::Matrix{ST}
    τ_rec::Vector{ST}

    function TemporalELMCache{ST}(ics, r::Int, R::Int,
            Φ_rec::Matrix{ST}, τ_rec::Vector{ST}) where {ST}
        D = length(vec(ics.q))
        N_plot = length(τ_rec)
        x = zeros(ST, D * (r + 1))

        q̄ = zeros(ST, D)
        p̄ = zeros(ST, D)

        q̃ = zeros(ST, D)
        p̃ = zeros(ST, D)
        ṽ = zeros(ST, D)
        f̃ = zeros(ST, D)

        Q = create_internal_stage_vector(ST, D, R)
        P = create_internal_stage_vector(ST, D, R)
        V = create_internal_stage_vector(ST, D, R)
        F = create_internal_stage_vector(ST, D, R)

        stage_values = zeros(ST, N_plot, D)

        new{ST}(x, q̄, p̄, q̃, p̃, ṽ, f̃, Q, P, V, F, stage_values, Φ_rec, τ_rec)
    end
end

GeometricIntegratorsBase.nlsolution(cache::TemporalELMCache) = cache.x

function GeometricIntegratorsBase.Cache{ST}(
        problem::AbstractProblemIODE, method::TemporalELM; kwargs...) where {ST}
    T = eltype(method.c)
    N_plot = method.record_grid_points
    τ_base = collect(range(zero(T), one(T); length = N_plot))
    Φ_base = evaluate_elm_basis(method.basis, τ_base)
    Φ_rec = ST === T ? Φ_base : ST.(Φ_base)
    τ_rec = ST === T ? τ_base : ST.(τ_base)
    return TemporalELMCache{ST}(
        initial_conditions(problem), nbasis(method), nnodes(method), Φ_rec, τ_rec)
end

@inline function GeometricIntegratorsBase.CacheType(
        ST, problem::AbstractProblemIODE, method::TemporalELM)
    TemporalELMCache{ST}
end

function GeometricIntegratorsBase.reset!(cache::TemporalELMCache, _, q, p)
    copyto!(cache.q̄, q)
    copyto!(cache.p̄, p)
end

# Zero-allocation linear-chord seed: `qₙ₊₁⁽⁰⁾ = qₙ + h v̄(tₙ, qₙ, pₙ)` (or `qₙ` when the
# problem provides no velocity initial guess) and zero bubble coefficients `a⁽⁰⁾ = 0`.
function GeometricIntegratorsBase.initial_guess!(
        sol, history, params, int::GeometricIntegrator{<:TemporalELM})
    local C = cache(int)
    local x = nlsolution(int)
    local D = length(C.q̃)
    local h = timestep(int)
    local tₙ = sol.t - h
    local ig = GeometricBase.initialguess(problem(int))

    fill!(x, zero(eltype(x)))
    if hasproperty(ig, :v)
        ig.v(C.ṽ, tₙ, sol.q, sol.p, params)
        @inbounds for d in 1:D
            q1 = sol.q[d] + h * C.ṽ[d]
            C.q̃[d] = q1
            x[d] = q1
        end
    else
        @inbounds for d in 1:D
            q1 = sol.q[d]
            C.q̃[d] = q1
            x[d] = q1
        end
    end
    return nothing
end

function GeometricIntegratorsBase.components!(
        x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:TemporalELM}) where {ST}
    local C = cache(int, ST)
    local D = length(C.q̃)
    local m = method(int)
    local r = nbasis(m)
    local c = m.c
    local Φ = m.basis.Φ
    local Φτ = m.basis.Φτ
    local h = timestep(int)
    local invh = inv(h)
    local tₙ = sol.t - h
    local q̄ = sol.q
    local q̃ = C.q̃
    local Q = C.Q
    local V = C.V
    local P = C.P
    local F = C.F

    @inbounds for d in 1:D
        q̃[d] = x[d]
    end

    @inbounds for j in eachindex(c, Q, V)
        τ = c[j]
        omτ = one(τ) - τ
        Qj = Q[j]
        Vj = V[j]
        for d in 1:D
            qb = zero(ST)
            vb = zero(ST)
            for k in 1:r
                akd = x[D * k + d]
                qb += Φ[j, k] * akd
                vb += Φτ[j, k] * akd
            end
            Qj[d] = omτ * q̄[d] + τ * q̃[d] + qb
            Vj[d] = (q̃[d] - q̄[d] + vb) * invh
        end
        tⱼ = tₙ + h * τ
        equations(int).ϑ(P[j], tⱼ, Qj, Vj, params)
        equations(int).f(F[j], tⱼ, Qj, Vj, params)
    end
    return nothing
end

function GeometricIntegratorsBase.residual!(
        b::AbstractVector{ST}, sol, params, int::GeometricIntegrator{<:TemporalELM}) where {ST}
    local C = cache(int, ST)
    local D = length(C.q̃)
    local m = method(int)
    local r = nbasis(m)
    local w = m.b
    local c = m.c
    local Φ = m.basis.Φ
    local Φτ = m.basis.Φτ
    local h = timestep(int)
    local p̄ = sol.p
    local P = C.P
    local F = C.F

    # Left discrete Legendre transform: `pₙ + ∂_{qₙ} S_d = 0`
    @inbounds for d in 1:D
        z = zero(ST)
        for j in eachindex(w, c, P, F)
            z += w[j] * (h * (one(c[j]) - c[j]) * F[j][d] - P[j][d])
        end
        b[d] = p̄[d] + z
    end

    # Interior bubble stationarity: `∂_{a_{k,d}} S_d = 0`
    @inbounds for k in 1:r
        off = D * k
        for d in 1:D
            z = zero(ST)
            for j in eachindex(w, P, F)
                z += w[j] * (h * Φ[j, k] * F[j][d] + Φτ[j, k] * P[j][d])
            end
            b[off + d] = z
        end
    end
    return nothing
end

function GeometricIntegratorsBase.residual!(
        b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:TemporalELM}) where {ST}
    @assert axes(x) == axes(b)
    GeometricIntegratorsBase.components!(x, sol, params, int)
    GeometricIntegratorsBase.residual!(b, sol, params, int)
end

function update_solution!(
        sol, params, int::GeometricIntegrator{<:TemporalELM}, ::Type{DT}) where {DT}
    local C = cache(int, DT)
    local D = length(C.q̃)
    local m = method(int)
    local w = m.b
    local c = m.c
    local h = timestep(int)
    local P = C.P
    local F = C.F

    sol.q .= C.q̃
    # Right discrete Legendre transform: `pₙ₊₁ = ∂_{qₙ₊₁} S_d`
    @inbounds for d in 1:D
        z = zero(eltype(sol.p))
        for j in eachindex(w, c, P, F)
            z += w[j] * (h * c[j] * F[j][d] + P[j][d])
        end
        sol.p[d] = z
    end
    return nothing
end

function GeometricIntegratorsBase.update!(
        sol, params, x::AbstractVector{DT},
        int::GeometricIntegrator{<:TemporalELM}) where {DT}
    GeometricIntegratorsBase.components!(x, sol, params, int)
    update_solution!(sol, params, int, DT)
end

function record_finer_solution!(sol, int::GeometricIntegrator{<:TemporalELM})
    local C = cache(int)
    local x = nlsolution(int)
    local D = length(C.q̃)
    local r = nbasis(method(int))
    local q̄ = sol.q
    local Φ_rec = C.Φ_rec
    local τ_rec = C.τ_rec
    local sv = C.stage_values

    @inbounds for i in eachindex(τ_rec)
        τ = τ_rec[i]
        omτ = one(τ) - τ
        for d in 1:D
            qb = zero(eltype(sv))
            for k in 1:r
                qb += Φ_rec[i, k] * x[D * k + d]
            end
            sv[i, d] = omτ * q̄[d] + τ * x[d] + qb
        end
    end
    return nothing
end

function GeometricIntegratorsBase.integrate_step!(
        sol, history, params,
        int::GeometricIntegrator{<:TemporalELM, <:AbstractProblemIODE})
    status = solve_step!(int, sol, params)
    record_finer_solution!(sol, int)
    GeometricIntegratorsBase.update!(sol, params, nlsolution(int), int)
    return status
end

function GeometricIntegratorsBase.integrate!(
        sol::GeometricSolution, int::GeometricIntegrator{<:TemporalELM},
        n₁::Int, n₂::Int; callback = nothing, kwargs...)
    recorder = StageRecorder(
        Vector{typeof(cache(int).stage_values)}(), nothing, callback)
    GeometricIntegratorsBase.solve!(
        GeometricIntegratorsBase.init(sol, int, n₁, n₂; callback = recorder, kwargs...))
    return sol, recorder.internal_values
end

function GeometricIntegratorsBase.integrate(problem::EquationProblem, method::TemporalELM;
        on_failure = :warn, record = nothing, callback = nothing, kwargs...)
    integrate(GeometricIntegrator(problem, method; kwargs...); on_failure, record, callback)
end
