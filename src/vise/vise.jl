"""
    VISE(basis::NestedSymbolicBasis{T}, quadrature, init_w::AbstractVector{T};
         extrapolation_substep = 10, record_grid_points = 41)

Variational integrator on a **symbolic** ansatz `q(θ, t) ∈ ℝ^D` with one flat parameter vector
`θ ∈ ℝ^S`, which is solved for at every step.

Where the network integrators fit a shallow or dense network, `VISE` takes an ansatz the
caller writes down — `W₁·cos(W₂·t + W₃)`, say, or a nested symbolic chain — and lets
[`NestedSymbolicBasis`](@ref) differentiate it symbolically with respect to `t` and to `θ`. The
unknowns of a step are `[θ; p̃]`, of length `S + D`: the discrete Euler–Lagrange equation of each
`θ_i` sums over every degree of freedom, and the continuity equation `q̄ = q(θ, tₙ)` closes the
system. An ansatz that spans the exact solution therefore reproduces it to Newton's residual
floor rather than to a discretisation order.

# Arguments

  - `basis`: a [`NestedSymbolicBasis`](@ref) carrying the compiled ansatz and its derivatives.
  - `quadrature`: the quadrature rule for the action integral.
  - `init_w`: the initial parameter vector, of length `S`. Also the fallback restart point:
    `initial_guess!` reuses the previous step's parameters unless they have drifted from
    `init_w` by more than 1 in norm. `VISE` throws an `ArgumentError` for another length.

# Keywords

  - `extrapolation_substep = 10`: sub-steps of the warm-start extrapolation.
  - `record_grid_points = 41`: rows of the per-step `stage_values` record — the continuous
    solution *between* two discrete steps, returned as the second element of `integrate`'s
    tuple. Same keyword as on the network integrators.

# Note

Unlike the network integrators, `integrate` returns a **three**-element tuple here:
`(sol, internal_values, each_step_solution)`, the last being the converged vector `[θ; p̃]` of
every step.

`quadrature` is a type parameter rather than an untyped field, so that `nnodes(method)`, which
reads it and gives the `R` of `VISECache{ST, R}`, infers concretely.
"""
struct VISE{T, NNODES, basisType <: Basis{T}, quadType} <: LODEMethod
    basis::basisType
    quadrature::quadType

    b::SVector{NNODES, T}
    c::SVector{NNODES, T}

    init_w::Vector{T}
    extrapolation_substep::Int
    # Rows of the `stage_values` recording grid, as on the five network integrators. It was a
    # hard-coded 41 in two places that had to agree — the buffer in `VISECache` and the loop in
    # `record_finer_solution!` — with no way to change either.
    record_grid_points::Int

    function VISE(basis::NestedSymbolicBasis{T}, quadrature, init_w::AbstractVector{T};
            extrapolation_substep::Int = 10, record_grid_points::Int = 41) where {T}
        length(init_w) == basis.S ||
            throw(ArgumentError("VISE: init_w has $(length(init_w)) entries; the basis has " *
                                "S = $(basis.S) parameters"))
        quad_weights = quadrature.weights
        quad_nodes = quadrature.nodes
        NNODES = nnodes(quadrature)
        new{T, NNODES, typeof(basis), typeof(quadrature)}(
            basis, quadrature, quad_weights, quad_nodes,
            Vector{T}(init_w), extrapolation_substep, record_grid_points)
    end
end

basis(method::VISE) = method.basis
quadrature(method::VISE) = method.quadrature
nnodes(method::VISE) = nnodes(method.quadrature)

# Qualified with `GeometricIntegratorsBase.`, which these four were not.
#
# None of `isexplicit`, `isimplicit`, `issymmetric`, `issymplectic` is imported into this module
# (see the import list at the top of `src/NonlinearIntegrators.jl`), so a bare definition here
# did not extend the framework's generic — it created a *new*, shadowing
# `NonlinearIntegrators.isexplicit` that nothing outside this package ever calls. The framework
# therefore answered `isexplicit(::VISE) === missing` and `isimplicit(::VISE) === missing`,
# i.e. "unknown", where the intent was `false` and `true`. Any downstream code selecting an
# integrator on those properties saw the wrong answer. The network integrators got this right
# (`network_integrator_core.jl` qualifies all four); VISE was the copy that did not.
GeometricIntegratorsBase.isexplicit(::Union{VISE, Type{<:VISE}}) = false
GeometricIntegratorsBase.isimplicit(::Union{VISE, Type{<:VISE}}) = true
GeometricIntegratorsBase.issymmetric(::Union{VISE, Type{<:VISE}}) = missing
GeometricIntegratorsBase.issymplectic(::Union{VISE, Type{<:VISE}}) = missing

# The solver of the network integrators: GeometricSolvers' `Newton` with a truncated SVD and a
# backtracking line search, the cut and the shift of their `initsolver`, and their cap of 1000
# Newton steps (`nvi/network_integrator_core.jl`).
function default_solver(::VISE)
    GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.Backtracking())
end
function initsolver(
        solvermethod::GeometricSolvers.Newton, method::VISE, caches::CacheDict, p;
        kwargs...)
    initsolver_rank_revealing(solvermethod, method, caches, p; kwargs...)
end
# The bundle of the network integrators, with `f_abstol = 1e-13` in `Float64`: ten times the
# largest residual floor measured, the median of `‖F‖` at the converged iterate with each entry
# perturbed by a relative `eps`. With the single-term ansätze of the ODE benchmark and
# Gauss–Legendre of 8 nodes the floors are 2e-15 to 5e-15 on most problems and up to 1e-14 on the
# Morse oscillator, and step 48 of 50 of `h = 0.5` on the perturbed pendulum stops `STALLED` at
# 2.2e-15, above GeometricIntegratorsBase's 8 `eps`. No floor is measured at another element type,
# which keeps GeometricIntegratorsBase's `f_abstol`, as `default_f_abstol` does for the network
# integrators. A caller's `f_abstol` wins.
function GeometricIntegratorsBase.default_options(method::VISE, problem::GeometricProblem)
    options = network_default_options(method, problem)
    datatype(problem) === Float64 ? merge(options, (; f_abstol = 1e-13)) : options
end
extrapolation_substep(method::VISE) = method.extrapolation_substep
default_iguess_integrator(::VISE) = GeometricIntegratorsBase.ImplicitMidpoint()

struct VISECache{ST, R} <: IODEIntegratorCache{ST}
    x::Vector{ST}
    int_x::Vector{ST}

    q̄::Vector{ST}
    p̄::Vector{ST}

    q̃::Vector{ST}
    p̃::Vector{ST}
    ṽ::Vector{ST}
    f̃::Vector{ST}

    # `q(θ, tₙ)`, the left end of the continuity equation
    q₀::Vector{ST}

    Q::Vector{Vector{ST}}
    P::Vector{Vector{ST}}
    V::Vector{Vector{ST}}
    F::Vector{Vector{ST}}

    # `∂q/∂θ` and `∂v/∂θ`, `D × S`, at each quadrature node, and `∂q/∂θ` at `tₙ` and `tₙ₊₁`
    dqdθc::Vector{Matrix{ST}}
    dvdθc::Vector{Matrix{ST}}
    dqdθ₀::Matrix{ST}
    dqdθ₁::Matrix{ST}

    stage_values::Matrix{ST}

    function VISECache{ST, R}(D::Int, S::Int, ics; record_grid_points::Int = 41) where {
            ST, R}
        n = length(vec(ics.q))
        n == D ||
            throw(DimensionMismatch("VISECache: the problem has dimension $n; the basis " *
                                    "has D = $D outputs"))
        x = zeros(ST, S + D)
        int_x = zeros(ST, S)

        q̄ = zeros(ST, D)
        p̄ = zeros(ST, D)

        # create temporary vectors
        q̃ = zeros(ST, D)
        p̃ = zeros(ST, D)
        ṽ = zeros(ST, D)
        f̃ = zeros(ST, D)
        q₀ = zeros(ST, D)

        # create internal stage vectors
        Q = create_internal_stage_vector(ST, D, R)
        P = create_internal_stage_vector(ST, D, R)
        V = create_internal_stage_vector(ST, D, R)
        F = create_internal_stage_vector(ST, D, R)

        dqdθc = [zeros(ST, D, S) for _ in 1:R]
        dvdθc = [zeros(ST, D, S) for _ in 1:R]
        dqdθ₀ = zeros(ST, D, S)
        dqdθ₁ = zeros(ST, D, S)

        stage_values = zeros(ST, record_grid_points, D)

        new{ST, R}(x, int_x, q̄, p̄, q̃, p̃, ṽ, f̃, q₀, Q, P, V, F, dqdθc, dvdθc,
            dqdθ₀, dqdθ₁, stage_values)
    end
end

GeometricIntegratorsBase.nlsolution(cache::VISECache) = cache.x

function GeometricIntegratorsBase.Cache{ST}(problem::AbstractProblemIODE, method::VISE; kwargs...) where {ST}
    VISECache{ST, nnodes(method)}(
        method.basis.D, method.basis.S, initial_conditions(problem);
        record_grid_points = method.record_grid_points, kwargs...)
end

@inline GeometricIntegratorsBase.CacheType(ST, problem::AbstractProblemIODE, method::VISE) = VISECache{
    ST, nnodes(method)}

function GeometricIntegratorsBase.internal_variables(method::VISE, problem::AbstractProblemIODE)
    S = method.basis.S

    # `datatype(problem)`, not the `zeros(S)` default: this used to hand back a `Float64`
    # buffer whatever precision the run was started at.
    intermidiate_x = zeros(datatype(problem), S)
    (int_x = intermidiate_x,)
end

function GeometricIntegratorsBase.reset!(cache::VISECache, t, q, p)
    copyto!(cache.q̄, q)
    copyto!(cache.p̄, p)
end

function GeometricIntegratorsBase.initial_guess!(sol, history, params, int::GeometricIntegrator{<:VISE})
    local S = method(int).basis.S
    local D = length(cache(int).q̃)
    local x = nlsolution(int)
    local integrator = default_iguess_integrator(method(int))
    local h = timestep(int)
    local problem = int.problem
    local w₀ = method(int).init_w
    # `sol.t == h` was exact floating-point equality against accumulated time, standing in for
    # "this is the first step". Compare against the problem's own initial time with a tolerance.
    local isfirststep = sol.t ≤ initialtime(problem) + h * (1 + sqrt(eps(typeof(h))))
    if isfirststep || LinearAlgebra.norm(cache(int).int_x .- w₀) > 1.0
        copyto!(view(x, 1:S), w₀)
    else
        copyto!(view(x, 1:S), cache(int).int_x)
    end
    # `@debug`, not `println`: this ran unconditionally on every time step (VISE has no
    # `show_status` field to gate it) and the interpolation allocated a copy of `x[1:S]`.
    @debug "VISE initial guess" t=sol.t x_init=view(x, 1:S)

    tem_ode = similar(problem, [zero(h), h], h / 100,
        (q = StateVariable(sol.q[:]), p = StateVariable(sol.p[:])))
    # the cap of 1000 of the step solve; GeometricSolvers' default is 100
    tem_sol = integrate(tem_ode, integrator; solver = GeometricSolvers.Newton(),
        max_iterations = 1000)

    for k in 1:D
        cache(int).p̃[k] = tem_sol.p[:, k][end]
        x[S + k] = cache(int).p̃[k]
    end
end

function GeometricIntegratorsBase.components!(
        x::AbstractVector{ST}, sol, params, int::GeometricIntegrator{<:VISE}) where {ST}
    local S = method(int).basis.S
    local f = method(int).basis.iip
    local c = method(int).c
    local h = timestep(int)
    local tₙ = sol.t - h

    local q = cache(int, ST).q̃
    local p = cache(int, ST).p̃
    local q₀ = cache(int, ST).q₀
    local Q = cache(int, ST).Q
    local V = cache(int, ST).V
    local P = cache(int, ST).P
    local F = cache(int, ST).F

    local dqdθc = cache(int, ST).dqdθc
    local dvdθc = cache(int, ST).dvdθc
    local dqdθ₀ = cache(int, ST).dqdθ₀
    local dqdθ₁ = cache(int, ST).dqdθ₁

    # `x = [θ; p̃]`
    local θ = view(x, 1:S)
    for k in eachindex(p)
        p[k] = x[S + k]
    end

    # `q`, `v` and their derivatives in `θ` at the quadrature nodes
    for j in eachindex(c, Q, V, dqdθc, dvdθc)
        tⱼ = tₙ + c[j] * h
        f.q(Q[j], θ, tⱼ)
        f.v(V[j], θ, tⱼ)
        f.dqdθ(dqdθc[j], θ, tⱼ)
        f.dvdθ(dvdθc[j], θ, tⱼ)
    end

    # `q` and `∂q/∂θ` at both ends of the step
    f.q(q₀, θ, tₙ)
    f.q(q, θ, sol.t)
    f.dqdθ(dqdθ₀, θ, tₙ)
    f.dqdθ(dqdθ₁, θ, sol.t)

    # compute P=ϑ(Q,V) and F=f(Q,V)
    for j in eachindex(c, Q, V, P, F)
        tⱼ = tₙ + c[j] * h
        equations(int).ϑ(P[j], tⱼ, Q[j], V[j], params)
        equations(int).f(F[j], tⱼ, Q[j], V[j], params)
    end
end

function GeometricIntegratorsBase.residual!(
        b::Vector{ST}, sol, params, int::GeometricIntegrator{<:VISE}) where {ST}
    local S = method(int).basis.S
    local h = timestep(int)
    local bq = method(int).b

    local q̄ = sol.q
    local p̄ = sol.p
    local p̃ = cache(int, ST).p̃
    local q₀ = cache(int, ST).q₀
    local P = cache(int, ST).P
    local F = cache(int, ST).F

    local dqdθc = cache(int, ST).dqdθc
    local dvdθc = cache(int, ST).dvdθc
    local dqdθ₀ = cache(int, ST).dqdθ₀
    local dqdθ₁ = cache(int, ST).dqdθ₁

    # The gradient in `θ` of the discrete action
    # `p̃ · q(θ, tₙ₊₁) − p̄ · q(θ, tₙ) − h Σⱼ bⱼ L(Q_j(θ), V_j(θ))`: each `θ_i` may move every
    # degree of freedom `k`, so every entry sums over `k`.
    for i in 1:S
        z = zero(ST)
        for k in eachindex(p̃)
            z += dqdθ₁[k, i] * p̃[k] - dqdθ₀[k, i] * p̄[k]
            for j in eachindex(bq, P, F)
                z -= h * bq[j] * (F[j][k] * dqdθc[j][k, i] + P[j][k] * dvdθc[j][k, i])
            end
        end
        b[i] = z
    end

    # the continuity constraint of the Hamilton–Pontryagin principle
    for k in eachindex(q̄)
        b[S + k] = q̄[k] - q₀[k]
    end
end

# Compute stages of Variational Partitioned Runge-Kutta methods.
function GeometricIntegratorsBase.residual!(
        b::AbstractVector{ST}, x::AbstractVector{ST}, sol,
        params, int::GeometricIntegrator{<:VISE}) where {ST}
    # check that x and b are compatible
    @assert axes(x) == axes(b)

    # compute stages from nonlinear solver solution x
    GeometricIntegratorsBase.components!(x, sol, params, int)

    # compute residual vector
    GeometricIntegratorsBase.residual!(b, sol, params, int)
end

function update_solution!(sol, params, int::GeometricIntegrator{<:VISE}, ::Type{DT}) where {DT}
    sol.q .= cache(int, DT).q̃
    sol.p .= cache(int, DT).p̃

    local S = method(int).basis.S
    copyto!(cache(int, DT).int_x, view(nlsolution(int), 1:S))
end

function GeometricIntegratorsBase.update!(
        sol, params, x::AbstractVector{DT}, int::GeometricIntegrator{<:VISE}) where {DT}
    # compute vector field at internal stages
    GeometricIntegratorsBase.components!(x, sol, params, int)

    # compute final update
    update_solution!(sol, params, int, DT)
end

function GeometricIntegratorsBase.integrate_step!(
        sol, history, params, int::GeometricIntegrator{<:VISE, <:AbstractProblemIODE})
    # Call the nonlinear solver; its status is the return value of the step, which the run of
    # GeometricIntegratorsBase reads.
    status = solve_step!(int, sol, params)

    # compute final update
    GeometricIntegratorsBase.update!(sol, params, nlsolution(int), int)
    @debug "VISE solution after solving" nlsolution(int)

    record_finer_solution!(sol, int)
    return status
end

function record_finer_solution!(sol, int::GeometricIntegrator{<:VISE})
    local x = nlsolution(int)
    local stage_values = cache(int).stage_values
    local q! = method(int).basis.iip.q
    local θ = view(x, 1:(method(int).basis.S))

    # `record_grid_points` rows, built at the working element type — the same two lines the
    # network integrators use. This was `reshape(collect(0:1/40:1), 1, 41)`: a fixed 41 that had
    # to agree by hand with the `stage_values` buffer, and `Float64` whatever `ST` was.
    local N_plot = method(int).record_grid_points
    local T = eltype(x)
    network_inputs = reshape(collect(range(zero(T), one(T), N_plot)), 1, N_plot)

    # one row of `stage_values` per grid point, `q(θ, ·)` written into it in place
    for i in eachindex(network_inputs)
        q!(view(stage_values, i, :), θ,
            sol.t - timestep(int) + network_inputs[i] * timestep(int))
    end
end

# The run of GeometricIntegratorsBase over the steps `n₁:n₂`, with the `StageRecorder` of the
# network integrators as its callback. Returns `(sol, internal_values, each_step_solution)`, one
# entry each per step that the run copies, with concrete element types. The keywords are those of
# GeometricIntegratorsBase's `integrate!`.
function GeometricIntegratorsBase.integrate!(
        sol::GeometricSolution, int::GeometricIntegrator{<:VISE}, n₁::Int, n₂::Int;
        callback = nothing, kwargs...)
    recorder = StageRecorder(Vector{typeof(cache(int).stage_values)}(),
        Vector{typeof(nlsolution(int))}(), callback)
    GeometricIntegratorsBase.solve!(
        GeometricIntegratorsBase.init(sol, int, n₁, n₂; callback = recorder, kwargs...))
    return sol, recorder.internal_values, recorder.each_step_solution
end

# `integrate(problem, method)` through the `integrate!` above, as for the network integrators.
function GeometricIntegratorsBase.integrate(problem::EquationProblem, method::VISE;
        on_failure = :warn, record = nothing, callback = nothing, kwargs...)
    integrate(GeometricIntegrator(problem, method; kwargs...); on_failure, record, callback)
end
