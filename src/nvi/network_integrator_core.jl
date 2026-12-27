struct NetworkIntegratorCore{T, NNODES, basisType <: Basis{T},
    ET <: Extrapolation,
    IPMT <: InitialParametersMethod}
    basis::basisType
    quadrature::QuadratureRule{T, NNODES}
    b::SVector{NNODES, T}
    c::SVector{NNODES, T}
    extrapolation_substep::Int
    network_inputs::Matrix{T}
    initial_trajectory_method::ET
    initial_guess_method::IPMT
    training_epochs::Int
    show_status::Bool
    record_grid_points::Int

    function NetworkIntegratorCore(
            basis::Basis{T}, quadrature::QuadratureRule{T};
            extrapolation_substep::Int = 10,
            training_epochs::Int = 50000,
            show_status::Bool = false,
            initial_trajectory_method::ET = IntegratorExtrapolation(),
            initial_guess_method::IPMT = OGA1d(),
            record_grid_points::Int = 41
    ) where {T, ET <: Extrapolation, IPMT <: InitialParametersMethod}
        NNODES = nnodes(quadrature)
        b = SVector{NNODES, T}(QuadratureRules.weights(quadrature))
        c = SVector{NNODES, T}(QuadratureRules.nodes(quadrature))
        # A length, not a step: the length of `zero(T):(one(T) / n):one(T)` depends on the
        # round-off of its step. At `BFloat16` it raises for want of a `rem`, and where the type
        # has a `rem` and an `Integer` conversion it has the wrong length at many `n`.
        network_inputs = reshape(
            collect(range(zero(T), one(T); length = extrapolation_substep + 1)),
            1, extrapolation_substep + 1)
        new{T, NNODES, typeof(basis), ET, IPMT}(
            basis, quadrature, b, c, extrapolation_substep, network_inputs,
            initial_trajectory_method, initial_guess_method, training_epochs, show_status,
            record_grid_points)
    end
end

# Called once by the constructor of each network integrator `name`, with the number of parameters
# of its ansatz and the number of conditions of its quadrature rule, each per degree of freedom. A
# rule of `R` nodes sees the ansatz through its values and slopes at the nodes, `2R` conditions,
# and the two end values, where the parameters of the network move them. The count is literal: it
# does not subtract a scaling of a neuron that leaves the ansatz as it is.
function warn_parameter_count(name, nparameters::Int, nconditions::Int)
    nparameters > nconditions &&
        @warn "$name: the ansatz has $nparameters parameters per degree of freedom, more than " *
              "the $nconditions conditions that the quadrature rule gives. The rule does not " *
              "determine the parameters, and the solve of a step can stall. Take more " *
              "quadrature nodes or fewer neurons."
    return nothing
end

# Forward NetworkIntegratorCore fields so method.basis, method.extrapolation_substep, etc. keep
# working. The `hasfield` test is a compile-time constant, so it costs nothing; without it a
# future subtype that does not aggregate a `common` would fail on *every* property read,
# including the ones it defines itself.
@inline function Base.getproperty(m::NetworkIntegratorMethod, s::Symbol)
    if hasfield(typeof(m), :common) &&
       s in (:basis, :quadrature, :b, :c, :extrapolation_substep,
        :network_inputs, :initial_trajectory_method, :initial_guess_method,
        :training_epochs, :show_status, :record_grid_points)
        return getfield(getfield(m, :common), s)
    end
    return getfield(m, s)
end

# Without this, `hasproperty(m, :basis)` is false even though `m.basis` works, and REPL
# tab-completion lists only the concrete struct's own fields.
function Base.propertynames(m::NetworkIntegratorMethod, private::Bool = false)
    (fieldnames(typeof(m))..., fieldnames(NetworkIntegratorCore)...)
end

# Shared accessor functions
basis(m::NetworkIntegratorMethod) = m.basis
nbasis(m::NetworkIntegratorMethod) = m.basis.S
quadrature(m::NetworkIntegratorMethod) = m.quadrature
nnodes(m::NetworkIntegratorMethod) = nnodes(m.quadrature)
activation(m::NetworkIntegratorMethod) = m.basis.activation
extrapolation_substep(m::NetworkIntegratorMethod) = m.common.extrapolation_substep
training_epochs(m::NetworkIntegratorMethod) = m.common.training_epochs
show_status(m::NetworkIntegratorMethod) = m.common.show_status
initial_trajectory_method(m::NetworkIntegratorMethod) = m.common.initial_trajectory_method

# Shared trait functions 
function GeometricIntegratorsBase.isexplicit(::Union{
        NetworkIntegratorMethod, Type{<:NetworkIntegratorMethod}})
    false
end
function GeometricIntegratorsBase.isimplicit(::Union{
        NetworkIntegratorMethod, Type{<:NetworkIntegratorMethod}})
    true
end
function GeometricIntegratorsBase.issymmetric(::Union{
        NetworkIntegratorMethod, Type{<:NetworkIntegratorMethod}})
    missing
end
# issymmetric = true is overridden in shallownet_reversible.jl and shallownet_autodiff_reversible.jl
# `missing`, not `true`: the continuous-Galerkin construction is symplectic for a linear basis,
# but nothing here establishes it for a network ansatz whose parameters are re-fitted every step.
# Claiming symplecticity would let downstream code select these methods on a property they have
# not been shown to have. Override per integrator once there is a proof or a measurement.
function GeometricIntegratorsBase.issymplectic(::Union{
        NetworkIntegratorMethod, Type{<:NetworkIntegratorMethod}})
    missing
end

function default_solver(::NetworkIntegratorMethod)
    GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.Backtracking())
end

# GeometricIntegratorsBase's bundle, with a cap of 1000 Newton steps in place of the 100 of
# GeometricSolvers' `Options`, and the `f_abstol` of `default_f_abstol` where the method has one.
# A caller's option wins, because `GeometricIntegrator` merges the caller's options over these.
function GeometricIntegratorsBase.default_options(
        method::NetworkIntegratorMethod, problem::GeometricProblem)
    options = network_default_options(method, problem)
    f_abstol = default_f_abstol(method, datatype(problem))
    f_abstol === nothing ? options : merge(options, (; f_abstol))
end

# The default `f_abstol` of a method at the element type `T`, or `nothing` for
# GeometricIntegratorsBase's `max(8, solversize(method, problem)) * eps(T)`. The four ShallowNet
# families set a value for `Float64` and for `Float32`, above the largest residual floor measured
# on the oscillator over 2 and 10 steps and on the coupled oscillator over 3 steps
# (`scripts/default_tolerance_floor.jl`). The measurement uses the default seed `OGA1d()`, the ReLU³
# activation with S = 4 neurons, R = 8 Gauss nodes and the step 0.1; other seeds, activations,
# widths and numbers of nodes can have a floor above the value (#158 for `ShallowNetAutodiff`). The
# default bounds the 2-norm of the residual, the stopping norm of GeometricSolvers' `Options`.
default_f_abstol(::NetworkIntegratorMethod, ::Type) = nothing

function network_default_options(method::GeometricMethod, problem::GeometricProblem)
    merge(
        invoke(GeometricIntegratorsBase.default_options,
            Tuple{GeometricMethod, GeometricProblem}, method, problem),
        (; max_iterations = 1000))
end

"""
    initsolver(solvermethod::GeometricSolvers.Newton, method::NetworkIntegratorMethod,
        caches::CacheDict, p; regularization_factor::Real = 0, kwargs...)

The solver that GeometricIntegratorsBase builds for a GeometricSolvers `Newton`, typed by the
parameters `p` of a step, with two changes to the method. `VISE` has the same method.

- A `GeometricSolvers.SVDFactorization` with no cut (`rtol === nothing`) gets the cut
  `rtol = eps(T)^(2/3)`, `T` the real type of the solver's iterate, and keeps its factorisation
  precision, except at `Float16` (below). A cut that the caller sets, `0` included, and any other
  linear solver are kept.
- A `regularization_factor = μ` becomes the method's diagonal shift `regularization`, because
  GeometricSolvers' `Options` takes no such key. `μ = 0` changes nothing. A method with no shift
  gets `μ`; a method with the shift `μ` is kept; a method with another shift raises an
  `ArgumentError`, so that no shift is chosen in silence. GeometricSolvers refuses a negative or
  non-finite `μ` with an `ArgumentError`.

Every other field of the `Newton` and every other option are kept. The `default_solver` of these
methods is
`GeometricSolvers.Newton(; linsolve = SVDFactorization(), globalization = Backtracking())`, so
the default step is a truncated SVD solve with a backtracking line search, and their
`default_options` cap the solve at `max_iterations = 1000`. The four ShallowNet families also
set a default `f_abstol` for `Float64` and for `Float32` (`default_f_abstol`); `DenseNet` and
every other element type keep GeometricIntegratorsBase's default `f_abstol`. `VISE` sets
`f_abstol = 1e-13` in `Float64` and keeps that default at every other element type.

**The Newton Jacobian of a network integrator is exactly rank deficient, and no amount of
conditioning care changes that.** Two mechanisms stack. The activation `relu_k(k)` is
positively homogeneous — `σ(λx) = λᵏσ(x)` — so rescaling a neuron as
`(wᵢ, bᵢ, cᵢ) ↦ (λwᵢ, λbᵢ, λ⁻ᵏcᵢ)` leaves the ansatz pointwise unchanged; `residual!`
depends on the parameters only through the trajectory, so it is invariant and its Jacobian
annihilates those orbit tangents. And whenever every pre-activation keeps one sign across the
element, `max(0, z)ᵏ = zᵏ` identically and the ansatz collapses onto a polynomial, mapping many
more parameters onto its few coefficients. At a converged `S = 4` point the Jacobian has rank 5
of 13, with a gap of nine orders between the fifth and sixth singular values
(`scripts/newton_jacobian_rank.jl`).

An LU on such a matrix raises `SingularException`, and *which* pivot it reaches first is decided
by the BLAS build rather than by the problem — which is why the same commit passed on macOS and
failed on Linux (issue
[#98](https://github.com/JuliaGNI/NonlinearIntegrators.jl/issues/98)). The system is
*consistent*, though: the residual lies in the range of the Jacobian, which is why Newton
converges to `3e-12` whenever it does not throw. That is exactly the situation a minimum-norm
solve is defined for, so the deficient directions are dropped instead of divided by.

The truncated SVD gives the minimum-norm step, cut at `eps(T)^(2/3)`. A caller's cut wins, and a
caller who wants a singular Jacobian reported rather than solved passes
`GeometricSolvers.Newton()`, whose linear solver is an LU.

The dense SVD of GeometricSolvers factorises a LAPACK element type only, so at `Float16` an
`SVDFactorization` with no factor type and no cut, the default's or a caller's, factorises in
`Float32` with the cut `eps(Float16)^(2/3)`. One with no factor type and a numeric cut is kept, and
fails at `Float16`.
"""
function initsolver(
        solvermethod::GeometricSolvers.Newton, method::NetworkIntegratorMethod,
        caches::CacheDict, p; kwargs...)
    initsolver_rank_revealing(solvermethod, method, caches, p; kwargs...)
end

function initsolver_rank_revealing(solvermethod::GeometricSolvers.Newton,
        method::GeometricMethod, caches::CacheDict, p; regularization_factor::Real = 0,
        kwargs...)
    x = nlsolution(caches)
    # a method with no cache for the problem has no iterate; GeometricIntegratorsBase raises the
    # error then
    newton = ismissing(x) ? solvermethod :
             with_shift(with_cut(solvermethod, real(eltype(x))), regularization_factor)
    invoke(initsolver,
        Tuple{GeometricSolvers.NonlinearMethod, GeometricMethod, CacheDict, Any},
        newton, method, caches, p; kwargs...)
end

# `Newton` with its linear solver and its shift replaced, and every other field kept
function rebuild_newton(m::GeometricSolvers.Newton; linsolve = m.linsolve,
        regularization = m.regularization)
    GeometricSolvers.Newton(
        linsolve, m.globalization, m.jacobian, m.refinement, regularization,
        m.reuse, m.best, m.keep_factor, m.update)
end

function with_cut(m::GeometricSolvers.Newton, ::Type{T}) where {T}
    rebuild_newton(m; linsolve = with_cut(m.linsolve, T))
end
with_cut(linsolve, ::Type) = linsolve
function with_cut(::GeometricSolvers.SVDFactorization{TF, Nothing}, ::Type{T}) where {TF, T}
    GeometricSolvers.SVDFactorization{TF}(; rtol = svd_cut(T))
end
# the dense SVD factorises a LAPACK element type only, so the default factorises a `Float16`
# Jacobian in `Float32`; the cut stays the one of the `Float16` iterate
function with_cut(::GeometricSolvers.SVDFactorization{Nothing, Nothing}, ::Type{Float16})
    GeometricSolvers.SVDFactorization(Float32; rtol = svd_cut(Float16))
end

# The relative cut `eps(T)^(2/3)`, 3.7e-11 in `Float64`. The SVD moves each singular value by
# about `eps(T)` times the largest one, so the cut stays far above `eps(T)` and drops the exactly
# null directions of the ansatz, and it lies below `√eps(T)` at every type. `√eps` drops directions
# that the root needs, with no shift: `ShallowNet` with ReLU³ and `S = 6` on the oscillator ends
# `LINESEARCH_FAILED` at a residual norm of 2e-7 to 2e-6 at rank 7 to 8 of 19, and `VISE` with the
# single cosine on the perturbed pendulum ends `STALLED` at 1e-9 to 5.5e-9 at rank 3 of 4. The
# cuts 1e-12, 1e-11, 3.7e-11 and 1e-10 converge the first run, the cuts 1e-13 to 3.7e-11 the
# second down to its residual floor, and `S = 4` keeps its rank 5 of 13.
svd_cut(::Type{T}) where {T} = cbrt(eps(T))^2

function with_shift(m::GeometricSolvers.Newton, μ)
    iszero(μ) && return m
    # a float, as GeometricSolvers' keyword constructor stores it; the inner constructor, which
    # this call reaches too, refuses a negative or non-finite shift
    shifted = rebuild_newton(m; regularization = float(μ))
    iszero(m.regularization) && return shifted
    m.regularization == μ && return m
    throw(ArgumentError("regularization_factor = $(μ) ($(typeof(μ))) differs from the " *
                        "regularization $(m.regularization) ($(typeof(m.regularization))) of " *
                        "the GeometricSolvers Newton, compared exactly; pass one of the two"))
end

# `initial_trajectory!` below integrates a LODE sub-problem and reads both `q` and `p` back out, so
# this needs the `IODEProblem`/`LODEProblem` methods of `ImplicitMidpoint` rather than an
# ODE-only or `q`-only implicit midpoint.
function default_iguess_integrator(::NetworkIntegratorMethod)
    GeometricIntegratorsBase.ImplicitMidpoint()
end

# `iguess` and `initial_trajectory_method` are two different vocabularies, and conflating them
# was a bug. `initial_trajectory_method` is *ours*: it picks which `initial_trajectory!` runs.
# `iguess` is the *framework's*: it is the extrapolation `GeometricIntegratorsBase.solutionstep!`
# applies, and it only has methods for the framework's own types (`NoInitialGuess`,
# `NoExtrapolation`, `EulerExtrapolation`, `HermiteExtrapolation`, `MidpointExtrapolation`).
#
# `ShallowNetAutodiff`, `ShallowNetAutodiffReversible` and `ShallowNetReversible` used to override
# `default_iguess` with this package's `IntegratorExtrapolation`, which is in neither list — so
# requesting `initial_trajectory_method = HermiteExtrapolation()` raised `MethodError` out of
# `solutionstep!` on the first step, at every element type.
#
# The default is therefore left to the framework (`NoInitialGuess()`). Note what that means:
# `solutionstep!(sol, history, problem, ::NoInitialGuess)` returns `sol` unchanged, so the
# Hermite `initial_trajectory!` methods need `initialguess = HermiteExtrapolation()` beside
# `initial_trajectory_method`, as the benchmark harness passes it. The method of
# `GeometricIntegrator` below throws an `ArgumentError` where no guess gives the trajectory.
default_iguess(::NetworkIntegratorMethod) = GeometricIntegratorsBase.NoInitialGuess()

# The Hermite `initial_trajectory!` methods read the trajectory from the integrator's initial guess.
# Only the two Hermite extrapolations give one there: `NoInitialGuess` and `NoExtrapolation` leave
# it zero, `MidpointExtrapolation` gives `NaN` at the start of the step, and `EulerExtrapolation` has
# no method for these problems. The constructor of the method does not see the initial guess, so
# the pair is checked here, on the way of `integrate`, `init` and an ensemble.
function GeometricIntegratorsBase.GeometricIntegrator(
        problem::AbstractProblem, integratormethod::NetworkIntegratorMethod, solvermethod,
        iguess::Union{InitialGuess, Extrapolation}; kwargs...)
    if initial_trajectory_method(integratormethod) isa HermiteExtrapolation &&
       !(iguess isa Union{HermiteExtrapolation, NormalizedHermiteExtrapolation})
        throw(ArgumentError(
            "initial_trajectory_method = HermiteExtrapolation() takes the trajectory from the " *
            "initial guess of the integrator, and $(nameof(typeof(iguess)))() gives none; pass " *
            "initialguess = HermiteExtrapolation() to integrate or GeometricIntegrator"))
    end
    invoke(GeometricIntegrator,
        Tuple{AbstractProblem, GeometricMethod, Any, Union{InitialGuess, Extrapolation}},
        problem, integratormethod, solvermethod, iguess; kwargs...)
end

# Shared abstract cache type — concrete caches subtype this instead of IODEIntegratorCache directly.
abstract type NetworkIntegratorCache{ST} <: IODEIntegratorCache{ST} end

# Parameter layout of one shallow-network dimension, used by `_eval_eqset!` on the out-of-place
# fallback path.
const ShallowNetLayout = typeof(NeuralNetworkParameters.parameterlayout(NetworkParameters((
    L1 = (W = zeros(0, 0), b = zeros(0)),
    L2 = (W = zeros(0, 0),)))))

# Evaluate a `SymbolicNeuralNetworks` equation set in place into a flat parameter buffer.
# The default `InPlaceBatchedFunction` kernel writes directly into `out` with zero heap
# allocations; `inplace = false` bases fall back to out-of-place evaluation plus `flatten!`.
@inline function _eval_eqset!(out::AbstractVector,
        fn::SymbolicNeuralNetworks.EquationSetFunction{
            1, <:SymbolicNeuralNetworks.InPlaceBatchedFunction},
        tmat::AbstractMatrix, psd, layout)
    fn.f.kernel!(out, tmat, psd, 1)
    return out
end

@inline function _eval_eqset!(out::AbstractVector, fn, tmat::AbstractMatrix, psd, layout)
    g = fn(vec(tmat), psd)
    NeuralNetworkParameters.flatten!(out, g, layout)
    return out
end

"""
    SubStepPredictor{PT, INT, SS}

Pre-allocated sub-step integrator and `SolutionStep` reused across time steps by
`IntegratorExtrapolation` and `VISE` to produce the initial trajectory prediction without
per-step integrator or solution allocation. `problem` is the problem it was built from: the
sub-step problem takes that problem's parameters and time step.
"""
struct SubStepPredictor{PT, INT, SS}
    problem::PT
    int::INT
    solstep::SS
    substeps::Int
end

function build_substep_predictor(
        problem::AbstractProblemIODE, submethod::GeometricMethod, N::Int)
    h = timestep(problem)
    ics = initial_conditions(problem)
    sub_prob = similar(problem, [zero(h), h], h / N,
        (q = StateVariable(copy(ics.q)), p = StateVariable(copy(ics.p))))
    # the cap of 1000 of the step solve; GeometricSolvers' default is 100. The initial guess
    # is the default of `submethod`, as in `integrate`.
    sub_int = GeometricIntegrator(sub_prob, submethod;
        solver = GeometricSolvers.Newton(), max_iterations = 1000)
    sub_ss = GeometricIntegratorsBase.solutionstep(sub_int, GeometricSolution(sub_prob)[0])
    return SubStepPredictor(problem, sub_int, sub_ss, N)
end

# A slot in an integrator cache for an auxiliary object built on first use: the sub-step
# predictor or the OGA dictionary cache. The `Any` field keeps the object's type, such as the
# `ForwardDiff.Dual`s of the sub-integrator's solver, out of the type of the cache, and the
# cache constructor cannot know that type: it depends on the problem and the method.
mutable struct AuxiliarySlot
    # ast-grep-ignore: abstract-field
    value::Any
end

AuxiliarySlot() = AuxiliarySlot(nothing)

# Return the predictor held in `slot`, and build it on first use and whenever `problem` is not
# the problem it was built from. The members of an `EnsembleProblem` share one integrator
# cache, and their problems differ in their parameters.
function _substep_predictor!(slot::AuxiliarySlot, problem::AbstractProblemIODE,
        submethod::GeometricMethod, N::Int)
    pred = slot.value
    if !(pred isa SubStepPredictor && pred.problem === problem && pred.substeps == N)
        pred = build_substep_predictor(problem, submethod, N)
        slot.value = pred
    end
    return pred
end

@inline function _reset_state_var!(dst, src)
    copyto!(dst, src)
    hasproperty(dst, :error) && fill!(dst.error, zero(eltype(dst)))
    return dst
end

# Integrate the `N` sub-steps of `[t0, t0 + h]` from `(q0, p0)` as `integrate` does: the state
# at `t0` gets its vector fields and a history, and each sub-step runs through
# `GeometricIntegratorsBase.integrate!`. A `NONFINITE` or `SINGULAR` sub-step ends the
# prediction with a warning, and the last finite state stands for the rest of the step.
function run_substep_predictor!(
        labels::Union{Nothing, AbstractMatrix}, q_end::AbstractVector,
        p_end::AbstractVector, pred::SubStepPredictor, t0, q0, p0, h)
    N = pred.substeps
    dt_sub = h / N
    sub_int = pred.int
    sub_ss = pred.solstep
    sub_prob = GeometricEquations.problem(sub_int)

    c0 = GeometricIntegratorsBase.current(sub_ss)
    c0.t = t0
    _reset_state_var!(c0.q, q0)
    _reset_state_var!(c0.p, p0)
    GeometricEquations.compute_vectorfields!(c0, sub_prob)
    GeometricIntegratorsBase.initialize!(sub_ss, sub_prob,
        GeometricIntegratorsBase.default_extrapolation(method(sub_int)))

    if labels !== nothing
        @inbounds for k in eachindex(q0)
            labels[1, k] = q0[k]
        end
    end

    c = c0
    for i in 1:N
        # `reset!` takes the absolute time at the end of the sub-step, not its length.
        GeometricIntegratorsBase.reset!(sub_ss, t0 + i * dt_sub)
        status = GeometricIntegratorsBase.integrate!(sub_ss, sub_int)
        if GeometricIntegratorsBase.isfatal(status)
            @warn "Sub-step predictor stopped at sub-step $(i) of $(N): GeometricSolvers " *
                  "returned $(status.code). The prediction holds the state at sub-step " *
                  "$(i - 1) for the rest of the step."
            c = GeometricIntegratorsBase.state(sub_ss, 1)
            if labels !== nothing
                @inbounds for j in (i + 1):(N + 1)
                    for k in eachindex(q0)
                        labels[j, k] = c.q[k]
                    end
                end
            end
            break
        end
        c = GeometricIntegratorsBase.current(sub_ss)
        if labels !== nothing
            @inbounds for k in eachindex(q0)
                labels[i + 1, k] = c.q[k]
            end
        end
    end

    copyto!(q_end, c.q)
    copyto!(p_end, c.p)
    return nothing
end

function build_oga_cache(method::ShallowNetMethod, oga::OGA, ::Type{ST},
        symmetry::OGASymmetry; modulated::Bool = false) where {ST}
    nodes = vec(ST.(method.network_inputs))
    quad_weights = simpson_quadrature(extrapolation_substep(method), ST)
    return OGACache(oga, method.basis.activation, nodes, quad_weights, nbasis(method);
        bias_interval = method.bias_interval,
        dict_amount = method.dict_amount,
        modulation = modulated ? _ansatz_modulation(nodes) : nothing,
        symmetry = symmetry)
end

# Return the OGA dictionary cache held in `slot`, and build it on first use. It depends only
# on the method, which every member of an ensemble shares.
function _oga_cache!(slot::AuxiliarySlot, method::ShallowNetMethod, oga::OGA,
        ::Type{ST}, symmetry::OGASymmetry; modulated::Bool = false) where {ST}
    oc = slot.value
    if oc === nothing
        oc = build_oga_cache(method, oga, ST, symmetry; modulated = modulated)
        slot.value = oc
    end
    return oc
end

# ---- the two shallow-net caches ---------------------------------------------
#
# `nx` is the number of unknowns per dimension: `3S + 1` for `ShallowNet` and
# `ShallowNetAutodiff`, `2S + 1` for `ShallowNetReversible` and
# `ShallowNetAutodiffReversible`.

"""
    SymbolicShallowNetCache{ST}(ics, nx, S, R, N; record_grid_points = 41)

Cache for the shallow-net integrators that evaluate the symbolically compiled derivatives of
their basis: [`ShallowNet`](@ref) and [`ShallowNetReversible`](@ref).

`nx` is the number of unknowns per dimension.
"""
struct SymbolicShallowNetCache{ST} <: NetworkIntegratorCache{ST}
    x::Vector{ST}

    q̄::Vector{ST}
    p̄::Vector{ST}

    q̃::Vector{ST}
    p̃::Vector{ST}
    ṽ::Vector{ST}
    f̃::Vector{ST}

    X::Vector{Vector{ST}}
    Q::Vector{Vector{ST}}
    P::Vector{Vector{ST}}
    V::Vector{Vector{ST}}
    F::Vector{Vector{ST}}

    ps::Vector{@NamedTuple{
        L1::@NamedTuple{W::Matrix{ST}, b::Vector{ST}}, L2::@NamedTuple{W::Matrix{ST}}}}

    # 1×1 evaluation point buffer, flat gradient output buffer, and parameter layout for
    # in-place evaluation of the compiled `dqdθ` and `dvdθ` kernels.
    tmat::Matrix{ST}
    gbuf::Vector{ST}
    layout::ShallowNetLayout

    r₀::Matrix{ST}
    r₁::Matrix{ST}
    m::Array{ST, 3}
    a::Array{ST, 3}

    dqdWc::Array{ST, 3}
    dqdbc::Array{ST, 3}
    dvdWc::Array{ST, 3}
    dvdbc::Array{ST, 3}

    dqdWr₁::Matrix{ST}
    dqdWr₀::Matrix{ST}
    dqdbr₁::Matrix{ST}
    dqdbr₀::Matrix{ST}

    stage_values::Matrix{ST}
    network_labels::Matrix{ST}

    # The sub-step predictor and the OGA dictionary cache, built on first use.
    predictor::AuxiliarySlot
    oga::AuxiliarySlot

    function SymbolicShallowNetCache{ST}(ics, nx::Int, S::Int, R::Int, N::Int;
            record_grid_points::Int = 41) where {ST}
        D = length(vec(ics.q))

        x = zeros(ST, D * nx)

        q̄ = zeros(ST, D)
        p̄ = zeros(ST, D)

        q̃ = zeros(ST, D)
        p̃ = zeros(ST, D)
        ṽ = zeros(ST, D)
        f̃ = zeros(ST, D)

        X = create_internal_stage_vector(ST, D, S)
        Q = create_internal_stage_vector(ST, D, R)
        P = create_internal_stage_vector(ST, D, R)
        V = create_internal_stage_vector(ST, D, R)
        F = create_internal_stage_vector(ST, D, R)

        ps = [(L1 = (W = zeros(ST, S, 1), b = zeros(ST, S)), L2 = (W = zeros(ST, 1, S),))
              for _ in 1:D]

        tmat = zeros(ST, 1, 1)
        gbuf = zeros(ST, 3 * S)
        layout = NeuralNetworkParameters.parameterlayout(NetworkParameters(ps[1]))

        r₀ = zeros(ST, S, D)
        r₁ = zeros(ST, S, D)
        m = zeros(ST, R, S, D)
        a = zeros(ST, R, S, D)

        dqdWc = zeros(ST, R, S, D)
        dqdbc = zeros(ST, R, S, D)
        dvdWc = zeros(ST, R, S, D)
        dvdbc = zeros(ST, R, S, D)

        dqdWr₁ = zeros(ST, S, D)
        dqdWr₀ = zeros(ST, S, D)
        dqdbr₁ = zeros(ST, S, D)
        dqdbr₀ = zeros(ST, S, D)

        stage_values = zeros(ST, record_grid_points, D)
        network_labels = zeros(ST, N + 1, D)

        new{ST}(x, q̄, p̄, q̃, p̃, ṽ, f̃, X, Q, P, V, F, ps, tmat, gbuf, layout,
            r₀, r₁, m, a, dqdWc, dqdbc, dvdWc, dvdbc, dqdWr₁, dqdWr₀, dqdbr₁, dqdbr₀,
            stage_values, network_labels, AuxiliarySlot(), AuxiliarySlot())
    end
end

"""
    AutodiffShallowNetCache{ST}(ics, nx, S, R, N; record_grid_points = 41)

Cache for the shallow-net integrators that differentiate the endpoint-interpolating
shallow-network ansatz: [`ShallowNetAutodiff`](@ref) and
[`ShallowNetAutodiffReversible`](@ref).

`nx` is the number of unknowns per dimension.
"""
struct AutodiffShallowNetCache{ST} <: NetworkIntegratorCache{ST}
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

    ps::Vector{@NamedTuple{
        L1::@NamedTuple{W::Matrix{ST}, b::Vector{ST}}, L2::@NamedTuple{W::Matrix{ST}}}}

    # Flat `[W2 | W1 | b1]` buffer of one dimension's parameters and the two gradient buffers
    # filled in place by `∂NN_ansatz_∂params!` and `∂VNN_ansatz_∂params!`.
    ps_vec::Vector{ST}
    g_buf::Vector{ST}
    gv_buf::Vector{ST}

    dqdW2c::Array{ST, 3}
    dvdW2c::Array{ST, 3}
    dqdW1c::Array{ST, 3}
    dvdW1c::Array{ST, 3}
    dqdbc::Array{ST, 3}
    dvdbc::Array{ST, 3}

    stage_values::Matrix{ST}
    network_labels::Matrix{ST}

    # The sub-step predictor and the OGA dictionary cache, built on first use.
    predictor::AuxiliarySlot
    oga::AuxiliarySlot

    function AutodiffShallowNetCache{ST}(ics, nx::Int, S::Int, R::Int, N::Int;
            record_grid_points::Int = 41) where {ST}
        D = length(vec(ics.q))

        x = zeros(ST, D * nx)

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

        ps = [(L1 = (W = zeros(ST, S, 1), b = zeros(ST, S)), L2 = (W = zeros(ST, 1, S),))
              for _ in 1:D]

        ps_vec = zeros(ST, 3S)
        g_buf = zeros(ST, 3S)
        gv_buf = zeros(ST, 3S)

        dqdW2c = zeros(ST, R, S, D)
        dvdW2c = zeros(ST, R, S, D)
        dqdW1c = zeros(ST, R, S, D)
        dvdW1c = zeros(ST, R, S, D)
        dqdbc = zeros(ST, R, S, D)
        dvdbc = zeros(ST, R, S, D)

        stage_values = zeros(ST, record_grid_points, D)
        network_labels = zeros(ST, N + 1, D)

        new{ST}(x, q̄, p̄, q̃, p̃, ṽ, f̃, Q, P, V, F, ps, ps_vec, g_buf, gv_buf,
            dqdW2c, dvdW2c, dqdW1c, dvdW1c, dqdbc, dvdbc,
            stage_values, network_labels, AuxiliarySlot(), AuxiliarySlot())
    end
end

GeometricIntegratorsBase.nlsolution(cache::NetworkIntegratorCache) = cache.x

function GeometricIntegratorsBase.reset!(cache::NetworkIntegratorCache, _, q, p)
    copyto!(cache.q̄, q)
    copyto!(cache.p̄, p)
end

# Unified initial_guess! for all NetworkIntegratorMethod subtypes.
function GeometricIntegratorsBase.initial_guess!(
        sol, history, params, int::GeometricIntegrator{<:NetworkIntegratorMethod})
    initial_trajectory!(sol, history, params, int, method(int).initial_trajectory_method)
    @debug "network inputs" method(int).network_inputs
    @debug "network labels" cache(int).network_labels
    initial_params!(int, method(int).initial_guess_method, sol)
end

# Default IntegratorExtrapolation initial_trajectory!.
function initial_trajectory!(
        sol, history, params, int::GeometricIntegrator{<:NetworkIntegratorMethod},
        ::IntegratorExtrapolation)
    local C = cache(int)
    local D = length(C.q̃)
    local h = timestep(int)
    local S = nbasis(method(int))
    local x = nlsolution(int)

    pred = _substep_predictor!(
        C.predictor, int.problem, default_iguess_integrator(method(int)),
        extrapolation_substep(method(int)))
    run_substep_predictor!(
        C.network_labels, C.q̃, C.p̃, pred, sol.t - h, sol.q, sol.p, h)
    for k in 1:D
        x[D * S + k] = C.p̃[k]
    end
    return nothing
end

# Unified HermiteExtrapolation initial_trajectory! (shallow-net template).
# Uses solutionstep! to populate network_labels, then seeds p̃ into x[D*S+k].
# The autodiff types keep their own override (they seed x directly instead of labels).
# DenseNet keeps its own override (uses initialguess! API).
function initial_trajectory!(
        sol, history, params, int::GeometricIntegrator{<:NetworkIntegratorMethod},
        ::HermiteExtrapolation)
    local N = extrapolation_substep(method(int))
    local D = length(cache(int).q̃)
    local h = timestep(int)
    local S = nbasis(method(int))
    local x = nlsolution(int)
    local network_inputs = method(int).network_inputs

    for i in 1:(N + 1)
        soltmp = (
            t = sol.t + (network_inputs[i] - 1) * h,
            q = cache(int).q̃,
            p = cache(int).p̃,
            q̇ = cache(int).ṽ,
            ṗ = cache(int).f̃
        )
        solutionstep!(soltmp, history, problem(int), iguess(int))
        for k in 1:D
            cache(int).network_labels[i, k] = cache(int).q̃[k]
        end
    end
    soltmp = (
        t = sol.t,
        q = cache(int).q̃,
        p = cache(int).p̃,
        q̇ = cache(int).ṽ,
        ṗ = cache(int).f̃
    )
    solutionstep!(soltmp, history, problem(int), iguess(int))
    for k in 1:D
        x[D * S + k] = cache(int).p̃[k]
    end
end

# "No initial guess": rather than extrapolating a trajectory, use the previous
# solution as a constant seed. Every stage label is set to the previous qₙ (so the
# subsequent OGA/parameter fit targets a flat trajectory) and the momentum degree of
# freedom is seeded with the previous pₙ. This is the cheapest possible warm start and
# is useful as a baseline against the midpoint/Hermite extrapolations.
function initial_trajectory!(
        sol, history, params, int::GeometricIntegrator{<:NetworkIntegratorMethod},
        ::NoExtrapolation)
    local D = length(cache(int).q̃)
    local S = nbasis(method(int))
    local x = nlsolution(int)
    for k in 1:D
        cache(int).network_labels[:, k] .= sol.q[k]
        cache(int).q̃[k] = sol.q[k]
        cache(int).p̃[k] = sol.p[k]
        x[D * S + k] = sol.p[k]
    end
end

function GeometricIntegratorsBase.residual!(
        b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:NetworkIntegratorMethod}) where {ST}
    @assert axes(x) == axes(b)
    GeometricIntegratorsBase.components!(x, sol, params, int)
    GeometricIntegratorsBase.residual!(b, sol, params, int)
end

# `update_solution!` is this package's own function, not an extension of the framework's
# `update!`. Splitting the update into "run components!, then write the cache into `sol`" is a
# local convention — `GeometricIntegratorsBase` has no such second form — and defining it as a
# fourth `update!` method meant a signature of the shape `(Any, Any, GeometricIntegrator, Any)`,
# which is ambiguous against the framework's own `(Any, Any, Any, GeometricIntegrator)`
# (`explicit_euler.jl`). Five of the eight ambiguities Aqua reported were exactly that pair —
# one per DT-form definition: this default plus the overrides in `ShallowNetAutodiff`,
# `ShallowNetAutodiffReversible` and `VISE` (and, at the time, `CGVINodal`, since moved to
# GeometricIntegrators — JuliaGNI/GeometricIntegrators.jl#219) — for no benefit, since nothing
# dispatches on this generically. Giving it its own name removes all five.
#
# The trailing argument is also `::Type{DT}` now rather than an untyped `DT`. It always was a
# type — the x-form below passes the element type of `x` — so this documents it and lets it be
# used as a type parameter directly.
#
# Default: copy q̃/p̃ from the cache into the solution. `ShallowNetAutodiff` and
# `ShallowNetAutodiffReversible` override it, recomputing `p` from the quadrature.
function update_solution!(
        sol, params, int::GeometricIntegrator{<:NetworkIntegratorMethod}, ::Type{DT}) where {DT}
    sol.q .= cache(int, DT).q̃
    sol.p .= cache(int, DT).p̃
end

# The framework extension point: run components!, then delegate to `update_solution!`.
# Identical across all NetworkIntegratorMethod subtypes.
function GeometricIntegratorsBase.update!(
        sol, params, x::AbstractVector{DT},
        int::GeometricIntegrator{<:NetworkIntegratorMethod}) where {DT}
    GeometricIntegratorsBase.components!(x, sol, params, int)
    update_solution!(sol, params, int, DT)
end

# integrate_step!: Newton solve → record finer solution → final update, returning the status of
# the solve, which the run of GeometricIntegratorsBase reads.
# record_finer_solution! runs before update! so that sol.q still holds q_n
# (the start of the step) when the trajectory is recorded.
function GeometricIntegratorsBase.integrate_step!(
        sol, history, params,
        int::GeometricIntegrator{<:NetworkIntegratorMethod, <:AbstractProblemIODE})
    status = solve_step!(int, sol, params)
    record_finer_solution!(sol, int)
    GeometricIntegratorsBase.update!(sol, params, nlsolution(int), int)
    return status
end

# The callback of a run of the network integrators and of `VISE`: it records the stage values of
# each step that the run copies into the solution, and `VISE`'s solution of that step where
# `each_step_solution` is a vector. It then calls the caller's callback, so that the caller's
# callback sees the entry of its step recorded. `copy`, not `deepcopy`: both are plain arrays of
# floats.
struct StageRecorder{IVT <: AbstractVector, XT <: Union{Nothing, AbstractVector}, CT}
    internal_values::IVT
    each_step_solution::XT
    callback::CT
end

function (recorder::StageRecorder)(run, n, status)
    int = run.integrator
    push!(recorder.internal_values, copy(cache(int).stage_values))
    recorder.each_step_solution === nothing ||
        push!(recorder.each_step_solution, copy(nlsolution(int)))
    recorder.callback === nothing || recorder.callback(run, n, status)
    return nothing
end

# The run of GeometricIntegratorsBase over the steps `n₁:n₂`, with the recorder above as its
# callback. Returns `(sol, internal_values)`, one entry per step that the run copies: a run that
# ends early, at a failed step or at a `NaN`, returns the entries of the steps it copied. The
# keywords (`on_failure`, `record`, `callback`, …) are those of GeometricIntegratorsBase's
# `integrate!`.
function GeometricIntegratorsBase.integrate!(
        sol::GeometricSolution,
        int::GeometricIntegrator{<:NetworkIntegratorMethod},
        n₁::Int, n₂::Int; callback = nothing, kwargs...)
    recorder = StageRecorder(
        Vector{typeof(cache(int).stage_values)}(), nothing, callback)
    GeometricIntegratorsBase.solve!(
        GeometricIntegratorsBase.init(sol, int, n₁, n₂; callback = recorder, kwargs...))
    return sol, recorder.internal_values
end

# GeometricIntegratorsBase's `integrate(problem, method)` is `solve!(init(problem, method))`,
# which reaches no `integrate!` method and returns the solution alone, so the network integrators
# build their integrator here and integrate it through the `integrate!` above, which returns
# `(sol, internal_values)`. An `EnsembleProblem` goes to GeometricIntegratorsBase and returns its
# solutions.
function GeometricIntegratorsBase.integrate(problem::EquationProblem,
        method::NetworkIntegratorMethod; on_failure = :warn, record = nothing,
        callback = nothing, kwargs...)
    integrate(GeometricIntegrator(problem, method; kwargs...); on_failure, record, callback)
end
