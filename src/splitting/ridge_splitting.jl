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
\varphi^{i}_{t} (z) = z + t \, \phi_{i}' (w_{i}^{T} z) \, J w_{i} ,
\qquad \text{that is} \qquad
q \mapsto q + t \, \phi_{i}' (w_{i}^{T} z) \, b_{i} , \quad
p \mapsto p - t \, \phi_{i}' (w_{i}^{T} z) \, a_{i} .
```
This shear is the explicit Euler step, which Feng and Wang show to be the exact flow of a
Hamiltonian that is nilpotent of degree two (Theorem 1), as ``\phi (C z)`` is for every ``\phi``
when ``C J C^{T} = 0`` (Theorems 2 and 3); a ridge is the case of one row ``C = w_{i}^{T}``.
The ``N`` exact flows are composed by a splitting method, by default `Strang()` of order two;
`TripleJump()` of GeometricIntegrators.jl gives order four. Each flow is exact, so the method is
explicit and symplectic in ``\mathbb{R}^{2d}``, and its only error is the splitting error of the
composition. The directions ``w_{i}`` sit inside the profiles, so the method is nonlinear in its
parameters, like the other integrators of this package, but it solves nothing per step. Every
polynomial Hamiltonian is a finite sum of ridges: the homogeneous part of degree ``k`` is a linear
combination of the powers ``(w_{i}^{T} z)^{k}`` for ``N \geq \binom{2d+k-1}{k}`` generic
directions, and for ``d = 1`` a polynomial of degree ``n`` is a sum of at most ``n + 1`` ridges
(Feng and Wang, Theorem 5).

Extended phase-space methods treat a general nonseparable Hamiltonian by doubling the phase space;
`RidgeSplitting` needs the Hamiltonian as a finite sum of ridges and stays in ``(q, p)``.

The decomposition is part of the method, and the method does not check it against the
Hamiltonian of the problem: of the `HODEProblem` it uses only the initial condition, the time
step and the time span. A run evaluates neither vector field of the problem.

Constructor:
```julia
RidgeSplitting(W, dϕ, splitting = Strang())
```
where `W` is the ``2d \times N`` matrix whose columns are the directions ``w_{i}``, `dϕ(i, u)`
returns the derivative ``\phi_{i}' (u)`` of the ``i``-th profile, and `splitting` is an
`AbstractSplittingMethod` of GeometricIntegratorsBase.jl. That package has `LieA()`, `LieB()` and
`Strang()`; GeometricIntegrators.jl has `McLachlan4()` and `TripleJump()`, and `StrangA()` and
`StrangB()`, which apply to two pieces only, that is, to exactly two directions. Adjacent stages
of one ridge are merged, as its flows add up exactly, and stages of weight zero are dropped, so a
step of `Strang()` costs ``2N - 1`` shears and one of `LieA()` ``N``.

The weights of the stages have the real floating-point type of `W`,
`GeometricIntegratorsBase.weighttype(eltype(W))`, whatever the type of the problem: `Float64` for
integers, and the value type for dual numbers of ForwardDiff.jl. A run in `BigFloat` therefore
needs a `BigFloat` matrix: with a `Float64` one, weights that `Float64` does not represent
exactly, such as those of `TripleJump()`, limit its precision. A run with a matrix of dual numbers
needs an initial condition of dual numbers too.

Reference:

    Kang Feng and Daoliu Wang.
    Variations on a Theme by Euler.
    Journal of Computational Mathematics, Volume 16, Number 2, Pages 97-106, 1998.
    doi: 10.4208/jcm.v16.n2.p97.

"""
struct RidgeSplitting{WT <: AbstractMatrix, FT, ST <: AbstractSplittingMethod, CT} <:
       HODEMethod
    W::WT
    dϕ::FT
    splitting::ST
    f::Vector{Int}
    c::Vector{CT}

    function RidgeSplitting(W::WT,
            dϕ::FT,
            splitting::ST = Strang()) where {
            WT <: AbstractMatrix, FT, ST <: AbstractSplittingMethod}
        size(W, 1) ≥ 2 && iseven(size(W, 1)) ||
            throw(ArgumentError("the directions are the columns of W and have a positive even length 2d, got $(size(W, 1))"))
        size(W, 2) ≥ 1 || throw(ArgumentError("W needs at least one direction"))
        # one piece per direction; adjacent stages of one ridge may be merged, as its flows are
        # exact and add up, φⁱ_s ∘ φⁱ_t = φⁱ_{s+t}
        f, c = GeometricIntegratorsBase.compress_stages(
            GeometricBase.coefficients(splitting, size(W, 2),
            GeometricIntegratorsBase.weighttype(eltype(W)))...)
        new{WT, FT, ST, eltype(c)}(W, dϕ, splitting, f, c)
    end
end

GeometricBase.order(method::RidgeSplitting) = GeometricBase.order(method.splitting)

# The flows are exact, so the composition is symmetric where its splitting method is. The name is
# qualified, because LinearAlgebra exports another `issymmetric`.
function GeometricIntegratorsBase.issymmetric(method::RidgeSplitting)
    GeometricIntegratorsBase.issymmetric(method.splitting)
end

# A step reads neither the history nor a vector field of the problem.
GeometricIntegratorsBase.default_extrapolation(::RidgeSplitting) = NoExtrapolation()
GeometricIntegratorsBase.needs_vectorfields(::RidgeSplitting) = false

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
