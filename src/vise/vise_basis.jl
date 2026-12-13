"""
    NestedSymbolicBasis{T}(chain::Chain)
    NestedSymbolicBasis{T}(chains::Chain...)
    NestedSymbolicBasis{T}(q_expr::Vector{Num}, W::Vector{Symbolics.Arr{Num, 1}}, t::Num, D::Int)

Basis for [`VISE`](@ref): an ansatz `q(θ, t) ∈ ℝ^D` of the time `t` with one flat parameter
vector `θ ∈ ℝ^S`, together with its time derivative `v = ∂q/∂t` and the Jacobians
`∂q/∂θ ∈ ℝ^{D×S}` and `∂v/∂θ ∈ ℝ^{D×S}`.

  - `NestedSymbolicBasis{T}(chain)` takes one chain, such as a `NestedSymbolicChain` of
    `AbstractNeuralNetworks`, with the time as its one input and `D` outputs. `θ` is the vector
    of `(θ, layout) = flatten(ps)` for the parameters `ps` of the chain, so that
    `parameter_partition(chain, ps)` indexes it, and every entry of `θ` may move every output.
  - `NestedSymbolicBasis{T}(chains...)` takes one chain of one input and one output per degree
    of freedom. `θ` is the concatenation of the chains' flat vectors, chain 1 first, and output
    `d` depends only on the block of chain `d`.
  - `NestedSymbolicBasis{T}(q_expr, W, t, D)` takes one Symbolics expression `q_expr[d]` per
    degree of freedom in the weights `W[d]` and the time `t`, with `θ = vcat(W...)`.

Each form evaluates the ansatz symbolically, differentiates it with Symbolics and compiles the
four functions at construction. `basis.D` and `basis.S` are the number of outputs and of
parameters. `basis.oop` holds the compiled functions `q(θ, t)`, `v(θ, t)`, `dqdθ(θ, t)` and
`dvdθ(θ, t)`, which return new arrays, and `basis.iip` their in-place forms `q(out, θ, t)` and so
on, which [`VISE`](@ref) calls.

Each constructor throws an `ArgumentError` for a basis with no parameter, and for a chain or a
list of the wrong size: a shared chain with an input dimension other than 1, no per-DOF chain, a
per-DOF chain with an input or output dimension other than 1 or with no parameter,
`length(q_expr)` or `length(W)` other than `D`, and weight arrays that share a symbol.

# Implementation

The compiled callables come from `Symbolics.build_function(…; expression = Val(false))`, which
returns a `RuntimeGeneratedFunction`. That is a concrete type, so the fields are parametrised on
it and the calls in `VISE`'s residual resolve statically, and a basis can be built and evaluated
inside the same function body with no world-age error.
"""
struct NestedSymbolicBasis{T, OOP, IIP} <: Basis{T}
    oop::OOP
    iip::IIP
    D::Int
    S::Int

    function NestedSymbolicBasis{T}(q_exprs::Vector{Num}, θ::Vector{Num}, t::Num) where {T}
        isempty(θ) &&
            throw(ArgumentError("NestedSymbolicBasis: the basis has 0 parameters; " *
                                "it needs at least 1"))
        v_exprs = [Symbolics.derivative(q, t) for q in q_exprs]
        dqdθ = Symbolics.jacobian(q_exprs, θ)
        dvdθ = Symbolics.jacobian(v_exprs, θ)
        # `build_function` of an array returns the pair (out-of-place, in-place).
        compile(expr) = Symbolics.build_function(expr, θ, t; expression = Val(false))
        q, q! = compile(q_exprs)
        v, v! = compile(v_exprs)
        dq, dq! = compile(dqdθ)
        dv, dv! = compile(dvdθ)
        oop = (q = q, v = v, dqdθ = dq, dvdθ = dv)
        iip = (q = q!, v = v!, dqdθ = dq!, dvdθ = dv!)
        new{T, typeof(oop), typeof(iip)}(oop, iip, length(q_exprs), length(θ))
    end
end

# The flat parameters of `chain` as symbols, and the chain evaluated on them at the symbolic time
# `t`. The layout comes from parameters of the zero initializer, which draws no random number.
function _symbolic_chain(chain::Chain, ::Type{T}, θ::AbstractVector{Num}, t::Num) where {T}
    ps = NeuralNetwork(chain, T; initializer = ZeroInitializer()).params
    _, layout = NeuralNetworkParameters.flatten(ps)
    chain([t], NeuralNetworkParameters.unflatten(layout, θ))
end

function NestedSymbolicBasis{T}(chain::Chain) where {T}
    n = input_dimension(chain)
    n == 1 ||
        throw(ArgumentError("NestedSymbolicBasis: the chain has input dimension $n; " *
                            "its input is the time, of dimension 1"))
    @variables t θ[1:parameterlength(chain)]
    # `Vector{Num}`: `collect` of an empty symbolic array is a `Vector{Any}`
    θv = Vector{Num}(collect(θ))
    q_exprs = _symbolic_chain(chain, T, θv, t)
    NestedSymbolicBasis{T}(collect(Num, q_exprs), θv, t)
end

function NestedSymbolicBasis{T}(chains::Chain...) where {T}
    isempty(chains) && throw(ArgumentError("NestedSymbolicBasis: 0 chains given; " *
                        "it needs one chain per degree of freedom"))
    for (d, chain) in enumerate(chains)
        n, m = input_dimension(chain), output_dimension(chain)
        n == 1 && m == 1 ||
            throw(ArgumentError("NestedSymbolicBasis: chain $d has input " *
                                "dimension $n and output dimension $m; each " *
                                "chain of one degree of freedom needs 1 and 1"))
        parameterlength(chain) > 0 ||
            throw(ArgumentError("NestedSymbolicBasis: chain $d has 0 parameters; each " *
                                "chain of one degree of freedom needs at least 1"))
    end
    sizes = [parameterlength(chain) for chain in chains]
    @variables t θ[1:sum(sizes)]
    θv = Vector{Num}(collect(θ))
    offsets = cumsum([0; sizes])
    q_exprs = Num[only(_symbolic_chain(chain, T, θv[(offsets[d] + 1):offsets[d + 1]], t))
                  for (d, chain) in enumerate(chains)]
    NestedSymbolicBasis{T}(q_exprs, θv, t)
end

function NestedSymbolicBasis{T}(
        q_expr::Vector{Num}, W::Vector{Symbolics.Arr{Num, 1}}, t::Num,
        D::Int) where {T}
    length(q_expr) == D || throw(ArgumentError("NestedSymbolicBasis: $(length(q_expr)) " *
                        "expressions for D = $D"))
    length(W) == D ||
        throw(ArgumentError("NestedSymbolicBasis: $(length(W)) weight arrays " *
                            "for D = $D"))
    θ = Num[w for Wd in W for w in collect(Wd)]
    allunique(θ) ||
        throw(ArgumentError("NestedSymbolicBasis: the weight arrays share a symbol; " *
                            "each entry of θ = vcat(W...) needs its own"))
    NestedSymbolicBasis{T}(q_expr, θ, t)
end

function Base.show(io::IO, basis::NestedSymbolicBasis{T}) where {T}
    print(io, "\n")
    print(io, "  =====================================", "\n")
    print(io, "  ========Nested Symbolic Basis========", "\n")
    print(io, "  =====================================", "\n")
    print(io, "\n")
    print(io, "    Element type        = ", T, "\n")
    print(io, "    Problem dimension D = ", basis.D, "\n")
    print(io, "    Parameters S        = ", basis.S, "\n")
    print(io, "\n")
end
