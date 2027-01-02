"""
    create_internal_stage_vector(DT, D, S) -> Vector{Vector{DT}}

`S` zero vectors of length `D`, one per internal stage of a `D`-dimensional problem. Used by the
integrator caches to hold the stage values `Q`, `P`, `V` and `F`.
"""
create_internal_stage_vector(DT, D, S) = [zeros(DT, D) for _ in 1:S]

function simpson_quadrature(N::Int, ::Type{T} = Float64) where {T}
    if N % 2 != 0
        error("N must be even for Simpson's rule.")
    end

    # Step size
    h = one(T) / N

    # Generate weights
    w = zeros(T, N + 1)
    for i in 1:(N + 1)
        if i == 1 || i == N + 1
            w[i] = h / 3 # First and last weights
        elseif i % 2 == 0
            w[i] = 4 * h / 3 # Even-indexed weights
        else
            w[i] = 2 * h / 3 # Odd-indexed weights
        end
    end

    return w
end

"""
    box_init_plain(input_dim, output_dim, ::Type{T}; rng = Random.default_rng())

Draw a "box" initialisation of a `output_dim × input_dim` weight matrix and its bias, and return
them at element type `T`.

The random numbers are drawn untyped, as `Float64`, and the weights are computed from them in
`Float64` and converted to `T` on assignment. So one state of `rng` gives the same network at
every `T`, up to the rounding to `T`.

`T` is mandatory. It used to default to `Float32`, and every call site omitted it, so a
`Float64` network was initialised at single precision and then converted on assignment —
invisible to a test that checks the `eltype` of the result. The package's central invariant
is that a run started at `T` stays at `T`, so the initialiser has to be told which `T`.

`rng` is drawn from, not re-seeded. It used to be a keyword defaulting to the *expression*
`Random.seed!(1)`, which is evaluated afresh on every call that omits it: each call silently
reseeded Julia's global RNG and then drew from it, so consecutive calls returned correlated
draws and any seeding the caller had done was discarded. Seed at the call site instead.
"""
function box_init_plain(input_dim::Int, output_dim::Int, ::Type{T};
        rng::Random.AbstractRNG = Random.default_rng()) where {T}
    W = zeros(T, output_dim, input_dim)
    b = zeros(T, output_dim)

    for i in 1:output_dim
        # untyped draws: `rand(rng, T, …)` takes another stream for each `T`
        p = rand(rng, input_dim)
        n = randn(rng, input_dim)
        n ./= norm(n)
        p_max = map((n_i) -> n_i ≥ 0 ? one(n_i) : zero(n_i), n)
        k = 1 / dot((p_max .- p), n)
        W[i, :] = k * n
        # Dense evaluates σ(W x + b), so the bias is the negative of k (p · n):
        # the pre-activation k n · (x - p) is then zero at the sampled point p.
        b[i] = -k * dot(p, n)
    end
    return W, b
end

function lsgd_loss(network_inputs, labels, NN, ps)
    NN_output = NN(network_inputs, ps)
    return sqrt(mean((labels .- NN_output) .^ 2))
end

"""
    mae_loss(x, y, NN, ps)

Mean absolute error of `NN(x, ps)` against target `y`. Used as the training objective for
`TrainingMethod`.
"""
function mae_loss(x, y::AbstractArray, NN, ps)
    return mean(abs, NN(x, ps) - y)
end

# Least-specific fallback: `NetworkIntegratorCore.jl` covers the three supported
# extrapolations for every NetworkIntegratorMethod, and several integrators override those.
# Anything else lands here and gets a readable message rather than a MethodError.
function initial_trajectory!(
        sol, history, params, ::GeometricIntegrator, initial_trajectory::Extrapolation)
    error("For extrapolation $(initial_trajectory) method is not implemented!")
end
