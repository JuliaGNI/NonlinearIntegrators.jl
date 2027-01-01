@doc raw"""
Splitting of a Hamiltonian into ridge functions, composed from their exact flows: a SympNet
whose layers are exact flows and whose weights are read off from the Hamiltonian.

The method applies to a Hamiltonian that is a finite sum of ridge functions,
```math
H (z) = \sum \limits_{i=1}^{N} \phi_{i} (w_{i}^{T} z) , \qquad z = (q, p) \in \mathbb{R}^{2d} ,
```
with directions ``w_{i} = (a_{i}, b_{i}) \in \mathbb{R}^{2d}`` and scalar profiles ``\phi_{i}``,
whether ``H`` is separable or not. As ``w_{i}^{T} J w_{i} = 0`` for the canonical symplectic
matrix ``J``, the quantity ``w_{i}^{T} z`` is constant along the flow of ``\phi_{i} (w_{i}^{T} z)``,
which is therefore the explicit shear
```math
\phi^{i}_{t} (z) = z + t \, \phi_{i}' (w_{i}^{T} z) \, J w_{i} ,
\qquad \text{that is} \qquad
q \mapsto q + t \, \phi_{i}' (w_{i}^{T} z) \, b_{i} , \quad
p \mapsto p - t \, \phi_{i}' (w_{i}^{T} z) \, a_{i} .
```
This shear is the explicit Euler step, which Feng and Wang show to be the exact flow of a
Hamiltonian that is nilpotent of degree two (Theorem 1), as ``\phi (C z)`` is for every ``\phi``
when ``C J C^{T} = 0`` (Theorems 2 and 3); a ridge is the case of one row ``C = w_{i}^{T}``.
The ``N`` exact flows are composed by a splitting method of GeometricIntegrators.jl, by default
`Strang()` of order two; `TripleJump()` gives order four. Each flow is exact, so the method is
explicit and symplectic in ``\mathbb{R}^{2d}``, and its only error is the splitting error of the
composition. The directions ``w_{i}`` sit inside the profiles, so the method is nonlinear in its
parameters, like the other integrators of this package, but it solves nothing per step. Every
polynomial Hamiltonian is a finite sum of ridges: the homogeneous part of degree ``k`` is a linear
combination of the powers ``(w_{i}^{T} z)^{k}`` for ``N \geq \binom{2d+k-1}{k}`` generic
directions, and for ``d = 1`` a polynomial of degree ``n`` is a sum of at most ``n + 1`` ridges
(Feng and Wang, Theorem 5).

The extended phase-space methods `Tao` and `Pihajoki` of GeometricIntegrators.jl treat a general
nonseparable Hamiltonian by doubling the phase space; `RidgeSplitting` needs the Hamiltonian as
a finite sum of ridges and stays in ``(q, p)``.

The decomposition is part of the method, and the method does not check it against the
Hamiltonian of the problem: of the `HODEProblem` it uses only the initial condition, the time
step and the time span.

Constructor:
```julia
RidgeSplitting(W, dϕ, splitting = GeometricIntegrators.Strang())
```
where `W` is the ``2d \times N`` matrix whose columns are the directions ``w_{i}``, `dϕ(i, u)`
returns the derivative ``\phi_{i}' (u)`` of the ``i``-th profile, and `splitting` is a splitting
method of GeometricIntegrators.jl for any number of pieces, such as `LieA()`, `Strang()`,
`McLachlan4()` or `TripleJump()`; `StrangA()` and `StrangB()` apply to two pieces only, that is,
to exactly two directions. Adjacent stages of one ridge are merged, as its flows add up exactly,
and stages of weight zero are dropped, so a step of `Strang()` costs ``2N - 1`` shears and one of
`LieA()` ``N``.

Reference:

    Kang Feng and Daoliu Wang.
    Variations on a Theme by Euler.
    Journal of Computational Mathematics, Volume 16, Number 2, Pages 97-106, 1998.
    doi: 10.4208/jcm.v16.n2.p97.

"""
struct RidgeSplitting{WT <: AbstractMatrix, FT,
    ST <: GeometricIntegrators.AbstractSplittingMethod, CT} <: HODEMethod
    W::WT
    dϕ::FT
    splitting::ST
    f::Vector{Int}
    c::Vector{CT}

    function RidgeSplitting(W::WT, dϕ::FT,
            splitting::ST = GeometricIntegrators.Strang()) where {
            WT <: AbstractMatrix, FT, ST <: GeometricIntegrators.AbstractSplittingMethod}
        size(W, 1) ≥ 2 && iseven(size(W, 1)) ||
            throw(ArgumentError("the directions are the columns of W and have a positive even length 2d, got $(size(W, 1))"))
        size(W, 2) ≥ 1 || throw(ArgumentError("W needs at least one direction"))
        splitting isa Union{GeometricIntegrators.StrangA, GeometricIntegrators.StrangB} &&
            size(W, 2) ≠ 2 &&
            throw(ArgumentError("$(nameof(typeof(splitting))) applies to exactly two directions, got $(size(W, 2))"))
        # the stages and weights of the splitting method for size(W, 2) pieces; `coefficients`
        # is internal to GeometricIntegrators (JuliaGNI/GeometricIntegrators.jl#398)
        coefficients = GeometricIntegrators.Integrators.coefficients
        f, c = coefficients(size(W, 2), coefficients(splitting))
        # merge adjacent stages of one ridge, as its flows add up exactly, ϕⁱ_s ∘ ϕⁱ_t = ϕⁱ_{s+t},
        # and drop stages of weight zero, also those that a merge leaves
        fm, cm = Int[], eltype(c)[]
        for (i, cᵢ) in zip(f, c)
            iszero(cᵢ) && continue
            if !isempty(fm) && last(fm) == i
                cm[end] += cᵢ
                iszero(cm[end]) && (pop!(fm); pop!(cm))
            else
                push!(fm, i)
                push!(cm, cᵢ)
            end
        end
        new{WT, FT, ST, eltype(c)}(W, dϕ, splitting, fm, cm)
    end
end

GeometricBase.order(method::RidgeSplitting) = GeometricBase.order(method.splitting)

GeometricIntegratorsBase.isexplicit(::Union{RidgeSplitting, Type{<:RidgeSplitting}}) = true
GeometricIntegratorsBase.isimplicit(::Union{RidgeSplitting, Type{<:RidgeSplitting}}) = false
function GeometricIntegratorsBase.issymplectic(::Union{
        RidgeSplitting, Type{<:RidgeSplitting}})
    true
end

function GeometricIntegratorsBase.initmethod(method::RidgeSplitting, problem::HODEProblem)
    d = length(initial_conditions(problem).q)
    size(method.W, 1) == 2d ||
        throw(DimensionMismatch("the directions have length $(size(method.W, 1)), the phase space has dimension $(2d)"))
    method
end

function GeometricIntegratorsBase.integrate_step!(sol, history, params,
        int::GeometricIntegrator{<:RidgeSplitting, <:HODEProblem})
    W = method(int).W
    dϕ = method(int).dϕ
    h = timestep(int)
    d = length(sol.q)

    for (i, c) in zip(method(int).f, method(int).c)
        # the argument w_i ⋅ z of the i-th ridge, constant along its flow
        u = zero(promote_type(eltype(W), eltype(sol.q), eltype(sol.p)))
        for j in 1:d
            u += W[j, i] * sol.q[j] + W[d + j, i] * sol.p[j]
        end

        # the shear z ↦ z + c h ϕ_i'(u) J w_i
        s = c * h * dϕ(i, u)
        for j in 1:d
            sol.q[j] += s * W[d + j, i]
            sol.p[j] -= s * W[j, i]
        end
    end

    nothing
end
