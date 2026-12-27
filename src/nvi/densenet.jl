"""
    DenseNet <: DenseNetMethod

Continuous Galerkin Variational Integrator using a `DenseNetBasis` basis (three
hidden layers). The network ansatz `q(t) = NN(t; θ)` uses a deeper architecture
than `ShallowNet`, at the cost of a larger parameter space per step.

# Constructor

    DenseNet(basis, quadrature; kwargs...)

**Required:**
- `basis::AbstractDenseNetBasis{T}` — e.g. `DenseNetBasis{T}(activation, S₁, S)`
- `quadrature::QuadratureRule{T}`

**Keyword arguments:**
- `initial_trajectory_method` — `IntegratorExtrapolation()` (default), `HermiteExtrapolation()`, or `NoExtrapolation()`.
  `HermiteExtrapolation()` needs `initialguess = HermiteExtrapolation()` as a keyword of
  `integrate` or `GeometricIntegrator`, which throws an `ArgumentError` without it
- `initial_guess_method` — `LSGD()` (default) or `TrainingMethod()`
- `extrapolation_substep::Int = 10`
- `training_epochs::Int = 50000`
- `record_grid_points::Int = 41`

# Parameters and conditions

Per degree of freedom, the ansatz has the `NP` parameters of the network of the basis,
`S₁(S + 2) + 2S` for the hidden widths `S₁` and `S`, and a quadrature rule of `R` nodes gives
`2R + 2` conditions: the values and the slopes at the nodes, and the two end values. The
constructor warns when the parameters outnumber the conditions. A count within the bound does not
imply that the solve converges.

# Example

```julia
basis  = DenseNetBasis{Float64}(tanh, 3, 3)
quad   = GaussLegendreQuadrature(Float64, 10)
method = DenseNet(basis, quad; training_epochs = 1000)
```
"""
struct DenseNet{T, NNODES, basisType <: Basis{T},
    ET <: Extrapolation,
    IPMT <: InitialParametersMethod} <: DenseNetMethod
    common::NetworkIntegratorCore{T, NNODES, basisType, ET, IPMT}

    function DenseNet(basis::Basis{T}, quadrature::QuadratureRule{T};
            extrapolation_substep::Int = 10,
            training_epochs::Int = 50000,
            show_status::Bool = false,
            initial_trajectory_method::ET = IntegratorExtrapolation(),
            initial_guess_method::IPMT = LSGD(),
            record_grid_points::Int = 41) where {T, ET, IPMT}
        require_symbolic_derivatives(basis, "DenseNet")
        warn_parameter_count("DenseNet", basis.NP, 2 * nnodes(quadrature) + 2)
        common = NetworkIntegratorCore(basis, quadrature;
            extrapolation_substep = extrapolation_substep,
            training_epochs = training_epochs,
            show_status = show_status,
            initial_trajectory_method = initial_trajectory_method,
            initial_guess_method = initial_guess_method,
            record_grid_points = record_grid_points)
        new{T, nnodes(quadrature), typeof(basis), ET, IPMT}(common)
    end
end

# The only network integrator that overrides the shared `NoInitialGuess` default of `default_iguess`.
default_iguess(::DenseNet) = MidpointExtrapolation()

# The type of the `ParameterLayout` of one dimension's parameters, wrapped in a `NetworkParameters`.
# It depends on the nesting and on the rank of each array, not on the element type or the sizes, so
# `DenseNetCache` keeps a layout without a type parameter of its own.
const DenseNetLayout = typeof(NeuralNetworkParameters.parameterlayout(NetworkParameters((
    L1 = (W = zeros(0, 0), b = zeros(0)),
    L2 = (W = zeros(0, 0), b = zeros(0)),
    L3 = (W = zeros(0, 0),)))))

# `{ST}` only — see the note on `SymbolicShallowNetCache` in `network_integrator_core.jl`.
# `S₁`, `S`, `NP`, `R` and `N` were phantom type parameters computed from runtime fields, which
# made `CacheType` non-concrete and every read out of `cache(int, ST)` an `Any`.
struct DenseNetCache{ST} <: NetworkIntegratorCache{ST}
    x::Vector{ST}

    q̄::Vector{ST}
    p̄::Vector{ST}

    q̃::Vector{ST}
    p̃::Vector{ST}
    ṽ::Vector{ST}
    f̃::Vector{ST}
    q0::Vector{ST}

    Q::Vector{Vector{ST}}
    P::Vector{Vector{ST}}
    V::Vector{Vector{ST}}
    F::Vector{Vector{ST}}

    ps::Vector{@NamedTuple{L1::@NamedTuple{W::Matrix{ST}, b::Vector{ST}},
        L2::@NamedTuple{W::Matrix{ST}, b::Vector{ST}},
        L3::@NamedTuple{W::Matrix{ST}}}}
    # The layout of `NetworkParameters(ps[d])` for every `d`, used by `_eval_eqset!` on the
    # out-of-place fallback path.
    layout::DenseNetLayout
    tmat::Matrix{ST}

    g0_params::Matrix{ST}
    g1_params::Matrix{ST}

    dqdθc::Array{ST, 3}
    dvdθc::Array{ST, 3}

    stage_values::Matrix{ST}
    network_labels::Matrix{ST}

    # The sub-step predictor, built on first use.
    predictor::AuxiliarySlot

    function DenseNetCache{ST}(ics, S₁::Int, S::Int, NP::Int, R::Int, N::Int;
            record_grid_points::Int = 41) where {ST}
        D = length(vec(ics.q))
        x = zeros(ST, D*(NP+1))

        q̄ = zeros(ST, D)
        p̄ = zeros(ST, D)

        # create temporary vectors
        q̃ = zeros(ST, D)
        p̃ = zeros(ST, D)
        ṽ = zeros(ST, D)
        f̃ = zeros(ST, D)

        q0 = zeros(ST, D)

        # create internal stage vectors
        Q = create_internal_stage_vector(ST, D, R)
        P = create_internal_stage_vector(ST, D, R)
        V = create_internal_stage_vector(ST, D, R)
        F = create_internal_stage_vector(ST, D, R)

        # create hidden layer parameter vectors
        ps = [(L1 = (W = zeros(ST, S₁, 1), b = zeros(ST, S₁)),
                  L2 = (W = zeros(ST, S, S₁), b = zeros(ST, S)),
                  L3 = (W = zeros(ST, 1, S),)) for k in 1:D]
        layout = NeuralNetworkParameters.parameterlayout(NetworkParameters(ps[1]))
        tmat = zeros(ST, 1, 1)

        g0_params = zeros(ST, NP, D)
        g1_params = zeros(ST, NP, D)

        dqdθc = zeros(ST, R, NP, D)
        dvdθc = zeros(ST, R, NP, D)

        stage_values = zeros(ST, record_grid_points, D)
        network_labels = zeros(ST, N+1, D)

        return new{ST}(x, q̄, p̄, q̃, p̃, ṽ, f̃, q0, Q, P, V, F, ps, layout, tmat,
            g0_params, g1_params, dqdθc, dvdθc,
            stage_values, network_labels, AuxiliarySlot())
    end
end

# ---- flat solution vector ↔ nested layer parameters -------------------------
#
# One dimension's parameters occupy `NP` consecutive entries of `x`, laid out as
#
#     [ L1.W (S₁) | L1.b (S₁) | L2.W (S×S₁, by hidden unit) | L2.b (S) | L3.W (S) ]
#
# This packing appeared verbatim in four places (`components!`, `record_finer_solution!` and
# both `initial_params!` methods), and in all four it was written as a loop `for i in 1:S₁`
# in which *four of the five* assignments do not depend on `i` — so `L1.W`, `L1.b`, `L2.b` and
# `L3.W` were re-copied `S₁` times, each from a freshly allocated slice of `x`. In
# `components!` that is per Newton iteration and per Jacobian column.

function densenet_unpack!(ps_d, x, d::Int, S₁::Int, S::Int, NP::Int)
    off = (d - 1) * NP
    copyto!(view(ps_d.L1.W, :, 1), view(x, (off + 1):(off + S₁)))
    copyto!(ps_d.L1.b, view(x, (off + S₁ + 1):(off + 2S₁)))
    base = off + 2S₁
    for i in 1:S₁
        copyto!(view(ps_d.L2.W, :, i), view(x, (base + (i - 1) * S + 1):(base + i * S)))
    end
    tail = base + S * S₁
    copyto!(ps_d.L2.b, view(x, (tail + 1):(tail + S)))
    copyto!(view(ps_d.L3.W, 1, :), view(x, (tail + S + 1):(tail + 2S)))
    return ps_d
end

function densenet_pack!(x, ps_d, d::Int, S₁::Int, S::Int, NP::Int)
    off = (d - 1) * NP
    copyto!(view(x, (off + 1):(off + S₁)), view(ps_d.L1.W, :, 1))
    copyto!(view(x, (off + S₁ + 1):(off + 2S₁)), ps_d.L1.b)
    base = off + 2S₁
    for i in 1:S₁
        copyto!(view(x, (base + (i - 1) * S + 1):(base + i * S)), view(ps_d.L2.W, :, i))
    end
    tail = base + S * S₁
    copyto!(view(x, (tail + 1):(tail + S)), ps_d.L2.b)
    copyto!(view(x, (tail + S + 1):(tail + 2S)), view(ps_d.L3.W, 1, :))
    return x
end

function GeometricIntegratorsBase.Cache{ST}(
        problem::AbstractProblemIODE, method::DenseNet; kwargs...) where {ST}
    DenseNetCache{ST}(initial_conditions(problem),
        method.basis.S₁, method.basis.S, method.basis.NP,
        nnodes(method), extrapolation_substep(method);
        record_grid_points = method.record_grid_points, kwargs...)
end

@inline GeometricIntegratorsBase.CacheType(
    ST, problem::AbstractProblemIODE, method::DenseNet) = DenseNetCache{ST}

function initial_trajectory!(sol, history, params, int::GeometricIntegrator{<:DenseNet},
        initial_trajectory_method::HermiteExtrapolation)
    local D = length(cache(int).q̃)
    local x = nlsolution(int)
    local network_inputs = method(int).network_inputs
    local network_labels = cache(int).network_labels
    local NP = method(int).basis.NP

    # TODO: here we should not initialise with the solution q but with the degree of freedom x,
    # obtained e.g. from an L2 projection of q onto the basis

    for i in eachindex(network_inputs)
        soltmp = (
            t = sol.t + (network_inputs[i]-1) * timestep(int),
            q = cache(int).q̃,
            p = cache(int).p̃,
            q̇ = cache(int).ṽ,
            ṗ = cache(int).f̃
        )
        solutionstep!(soltmp, history, problem(int), iguess(int))
        for k in 1:D
            network_labels[i, k] = cache(int).q̃[k]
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
        x[D * NP + k] = cache(int).p̃[k]
    end
end

function initial_trajectory!(sol, history, params, int::GeometricIntegrator{<:DenseNet},
        initial_trajectory_method::IntegratorExtrapolation)
    local C = cache(int)
    local h = timestep(int)
    local D = length(C.q̃)
    local x = nlsolution(int)
    local NP = method(int).basis.NP

    pred = _substep_predictor!(
        C.predictor, int.problem, default_iguess_integrator(method(int)),
        extrapolation_substep(method(int)))
    run_substep_predictor!(
        C.network_labels, C.q̃, C.p̃, pred, sol.t - h, sol.q, sol.p, h)
    for k in 1:D
        x[D * NP + k] = C.p̃[k]
    end
    return nothing
end

function initial_params!(int::GeometricIntegrator{<:DenseNet}, InitialParams::TrainingMethod, sol)
    local D = length(cache(int).q̃)
    local S = int.method.basis.S
    local S₁ = int.method.basis.S₁

    local x = nlsolution(int)
    local NN = method(int).basis.NN
    local ps = cache(int).ps
    local extrapolation_substep = method(int).extrapolation_substep
    local network_inputs = method(int).network_inputs
    local network_labels = cache(int).network_labels
    local nepochs = method(int).training_epochs
    local NP = method(int).basis.NP

    Random.seed!(42)

    for k in 1:D
        @debug "For dimension" k network_labels[:, k]

        labels = reshape(network_labels[:, k], 1, extrapolation_substep+1)

        trained, _, _ = densenet_training_fit(NN, network_inputs, labels, nepochs, k)

        ps[k] = trained[:]

        densenet_pack!(x, ps[k], k, S₁, S, NP)
    end

    @debug "network parameters" ps
    @debug "Initial guess from network training" x
end

"""
    densenet_training_fit(NN, network_inputs, labels, nepochs, k) -> (params, state, passes)

Fit a new network of the architecture `NN`, at the element type of `network_inputs`, to `labels` at
`network_inputs` with `Adam`, for at most `nepochs` passes, and stop early once the loss is below
`5e-8`. `k` is the dimension, for the debug message. Returns the trained parameters, the optimizer
state and the number of passes run.
"""
function densenet_training_fit(NN, network_inputs, labels, nepochs::Int, k::Int)
    PNN = AbstractNeuralNetworks.NeuralNetwork(NN, eltype(network_inputs))
    # The optimizer works in the flat vector; see the same construction in `ShallowNet`'s
    # `initial_params!` for why it is given one directly rather than a flat `NamedTuple`.
    # `Optimizer` converts `Adam` and the line search to the parameter element type. They
    # supply direction and learning rate — the rate decaying from 1e-3 to 5e-5 over the epoch
    # budget. Nothing aliases, so `PNN.params` is refreshed from `ps_flat` inside the loop.
    local PT = eltype(PNN.params[1].W)
    ps_flat, layout = NeuralNetworkParameters.flatten(PNN.params)
    loss(p) = mae_loss(network_inputs, labels, NN,
        NeuralNetworkParameters.unflatten(layout, p))
    algorithm = GeometricOptimizers.Adam()
    opt = GeometricOptimizers.Optimizer(ps_flat, loss; algorithm = algorithm,
        linesearch = GeometricOptimizers.DecayingStatic(; η₁ = PT(1e-3), η₂ = PT(5e-5), n = nepochs))
    state = GeometricOptimizers.OptimizerState(algorithm, ps_flat)
    err = zero(PT)
    ep = 0
    for outer ep in 1:nepochs
        GeometricOptimizers.increase_iteration_number!(state)
        GeometricOptimizers.solver_step!(ps_flat, state, opt)
        GeometricOptimizers.update!(state, opt, ps_flat)
        NeuralNetworkParameters.unflatten!(PNN.params, layout, ps_flat)
        err = mae_loss(network_inputs, labels, NN, PNN.params)

        if err < 5e-8
            @debug "dimension $k,final loss: $err by $ep epochs"
            break
        elseif ep == nepochs
            @debug "dimension $k,final loss: $err by $ep epochs"
        end
    end

    return PNN.params, state, ep
end

function initial_params!(int::GeometricIntegrator{<:DenseNet}, InitialParams::LSGD, sol)
    local D = length(cache(int).q̃)
    local S = int.method.basis.S
    local S₁ = int.method.basis.S₁

    local x = nlsolution(int)
    local NN = method(int).basis.NN
    local ps = cache(int).ps
    local extrapolation_substep = method(int).extrapolation_substep
    local network_inputs = method(int).network_inputs
    local network_labels = cache(int).network_labels
    local nepochs = method(int).training_epochs
    local NP = method(int).basis.NP

    Random.seed!(42)
    for k in 1:D
        @debug "network labels for dimension $k" network_labels[:, k]

        labels = reshape(network_labels[:, k], 1, extrapolation_substep+1)

        trained, _, _ = densenet_lsgd_fit(NN, network_inputs, labels, nepochs, S₁, S, k)

        ps[k] = trained[:]

        densenet_pack!(x, ps[k], k, S₁, S, NP)
    end

    @debug "network parameters" ps
    @debug "Initial guess from network training" x
end

"""
    densenet_lsgd_fit(NN, network_inputs, labels, nepochs, S₁, S, k) -> (params, state, passes)

Fit a new network of the architecture `NN`, with hidden widths `S₁` and `S` and the element type of
`network_inputs`, to `labels` at `network_inputs`: each pass solves the last layer by least squares
and takes one `GradientMethod` step on the first two. Runs at most `nepochs` passes, and stops
early once the loss is below `5e-5`. `k` is the dimension, for the debug message. Returns the
trained parameters, the optimizer state and the number of passes run.
"""
function densenet_lsgd_fit(
        NN, network_inputs, labels, nepochs::Int, S₁::Int, S::Int, k::Int)
    PNN = NeuralNetwork(NN, eltype(network_inputs))
    local PT = eltype(PNN.params.L1.W)
    # `box_init_plain` draws in `Float64` and rounds the weights to the element type `PT` of the
    # network, so one state of the generator gives the same network at every precision.
    PNN.params.L1.W[:], PNN.params.L1.b[:] = box_init_plain(1, S₁, PT)
    PNN.params.L2.W[:], PNN.params.L2.b[:] = box_init_plain(S₁, S, PT)
    PNN.params.L3.W[:], _ = box_init_plain(S, 1, PT)
    tem_ps = (L1 = PNN.params.L1, L2 = PNN.params.L2)
    # Only L1 and L2 are optimised; L3 is re-solved by least squares inside the loop below,
    # and the loss reads the *current* L3 through the closure. `tem_ps` is a bare `NamedTuple`
    # of two layers rather than the whole `NetworkParameters`, which `flatten` handles the
    # same way — the layout it returns simply spans those two. Its arrays are `PNN.params`',
    # so the `unflatten!` in the loop writes the optimizer's step through to the network.
    # A `NetworkParameters` has one element type, so `L3` is converted to that of `p`, which
    # is a `ForwardDiff.Dual` inside the gradient.
    tem_flat, layout = NeuralNetworkParameters.flatten(tem_ps)
    loss(p) = lsgd_loss(network_inputs, labels, NN,
        NetworkParameters(merge(NeuralNetworkParameters.unflatten(layout, p),
            (L3 = map(x -> eltype(p).(x), PNN.params.L3),))))
    algorithm = GeometricOptimizers.GradientMethod()
    # The `Static` line search is not a style choice: `GradientMethod` with any *searching*
    # line search throws `MethodError: no method matching gradient(::GradientCache)` on
    # Euclidean parameters, because `_trial_slope` wants `gradient(cache)` and the
    # first-order caches expose `gradient_array`. That makes even the default line search
    # `Optimizer` would pick unusable here. See the "Not fixed here" section of
    # https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/35.
    opt = GeometricOptimizers.Optimizer(tem_flat, loss; algorithm = algorithm,
        linesearch = GeometricOptimizers.Static(PT(1e-3)))
    state = GeometricOptimizers.OptimizerState(algorithm, tem_flat)
    err = zero(PT)

    ep = 0
    for outer ep in 1:nepochs
        Φ = AbstractNeuralNetworks.Chain(NN.layers[1:(end - 1)]...)(network_inputs, tem_ps)
        # Φ = NN(network_inputs, PNN.params)
        # PNN.params.L3.W[:] = labels/Φ
        PNN.params.L3.W[:] = (Φ' \ labels')'
        GeometricOptimizers.increase_iteration_number!(state)
        GeometricOptimizers.solver_step!(tem_flat, state, opt)
        GeometricOptimizers.update!(state, opt, tem_flat)
        # Before `err` reads `PNN.params` and before the next epoch's `Φ` reads `tem_ps`.
        NeuralNetworkParameters.unflatten!(tem_ps, layout, tem_flat)
        err = lsgd_loss(network_inputs, labels, NN, PNN.params)
        if err < 5e-5
            @debug "dimension $k,final loss: $err by $ep epochs"
            break
        elseif ep == nepochs
            @debug "dimension $k,final loss: $err by $ep epochs"
        end
    end

    return PNN.params, state, ep
end

function GeometricIntegratorsBase.components!(
        x::AbstractVector{ST}, sol, params, int::GeometricIntegrator{<:DenseNet}) where {ST}
    # set some local variables for convenience and clarity
    local D = length(cache(int).q̃)
    local S₁ = int.method.basis.S₁
    local S = int.method.basis.S
    local NP = method(int).basis.NP

    local quad_nodes = QuadratureRules.nodes(int.method.quadrature)
    local C = cache(int, ST)

    local q = cache(int, ST).q̃
    local q0 = cache(int, ST).q0
    local p = cache(int, ST).p̃
    local Q = cache(int, ST).Q
    local V = cache(int, ST).V

    local ps = cache(int, ST).ps
    local layout = cache(int, ST).layout
    local tmat = cache(int, ST).tmat

    local g0_params = cache(int, ST).g0_params
    local g1_params = cache(int, ST).g1_params
    local dqdθc = cache(int, ST).dqdθc
    local dvdθc = cache(int, ST).dvdθc

    local DVDθ = method(int).basis.dvdθ
    local DQDθ = method(int).basis.dqdθ

    # copy x to p # momenta
    for k in eachindex(p)
        p[k] = x[D * NP + k]
    end

    # Fill ps from x (network parameters)
    for d in 1:D
        densenet_unpack!(ps[d], x, d, S₁, S, NP)
    end

    # Evaluate parameter gradients in place directly into the cache slices.
    for d in 1:D
        psd = NetworkParameters(ps[d])

        tmat[1] = zero(ST)
        _eval_eqset!(view(g0_params, :, d), DQDθ, tmat, psd, layout)

        tmat[1] = one(ST)
        _eval_eqset!(view(g1_params, :, d), DQDθ, tmat, psd, layout)

        for j in eachindex(quad_nodes)
            tmat[1] = quad_nodes[j]
            _eval_eqset!(view(dqdθc, j, :, d), DQDθ, tmat, psd, layout)
            _eval_eqset!(view(dvdθc, j, :, d), DVDθ, tmat, psd, layout)
        end
    end

    # `L3` is linear with no bias (`Dense(S, 1, identity, use_bias = false)`), so `q` and
    # `h * v` equal the inner product of `L3.W` with the trailing `S`-entry `L3.W` gradient
    # block in `dqdθc`/`dvdθc`/`g0_params`/`g1_params`.
    local l3_off = NP - S
    local h = timestep(int)
    for i in eachindex(Q)
        for d in eachindex(Q[i])
            w3 = ps[d].L3.W
            yq = zero(ST)
            yv = zero(ST)
            @inbounds for s in 1:S
                w = w3[1, s]
                yq += w * dqdθc[i, l3_off + s, d]
                yv += w * dvdθc[i, l3_off + s, d]
            end
            Q[i][d] = yq
            V[i][d] = yv / h
        end
    end

    for d in eachindex(q)
        w3 = ps[d].L3.W
        yq1 = zero(ST)
        yq0 = zero(ST)
        @inbounds for s in 1:S
            w = w3[1, s]
            yq1 += w * g1_params[l3_off + s, d]
            yq0 += w * g0_params[l3_off + s, d]
        end
        q[d] = yq1
        q0[d] = yq0
    end

    # compute P=ϑ(Q,V) pl/pv and F=f(Q,V) pl/px
    for i in eachindex(C.Q, C.V, C.P, C.F)
        tᵢ = sol.t + timestep(int) * (method(int).c[i] - 1)
        equations(int).ϑ(C.P[i], tᵢ, C.Q[i], C.V[i], params)
        equations(int).f(C.F[i], tᵢ, C.Q[i], C.V[i], params)
    end
end

function GeometricIntegratorsBase.residual!(
        b::Vector{ST}, sol, params, int::GeometricIntegrator{<:DenseNet}) where {ST}
    local D = length(cache(int).q̃)
    local R = length(method(int).c)

    local q̄ = sol.q
    local p̄ = sol.p
    local p̃ = cache(int, ST).p̃ #initial guess for p[t_{n+1}]
    local P = cache(int, ST).P # p at internal stages/quad_nodes
    local F = cache(int, ST).F

    local g0_params = cache(int, ST).g0_params
    local g1_params = cache(int, ST).g1_params
    local dqdθc = cache(int, ST).dqdθc
    local dvdθc = cache(int, ST).dvdθc
    local NP = method(int).basis.NP
    local q0 = cache(int, ST).q0

    # compute b = - [(P-AF)]
    for k in 1:D
        for i in 1:NP
            z = zero(ST)
            for j in 1:R
                z += method(int).b[j] * F[j][k] * dqdθc[j, i, k] * timestep(int)
                z += method(int).b[j] * P[j][k] * dvdθc[j, i, k]
            end
            b[(k - 1) * NP + i] = (g1_params[i, k] * p̃[k] - g0_params[i, k] * p̄[k]) - z
        end
    end # the residual in actual action, vatiation with respect to Q_{n,i}

    for k in 1:D
        b[D * NP + k] = q̄[k] - q0[k] # the continue constraint from hamilton pontryagin principle
    end
end

function record_finer_solution!(sol, int::GeometricIntegrator{<:DenseNet})
    local x = nlsolution(int)
    local stage_values = cache(int).stage_values
    local D = length(cache(int).q̃)
    local S = int.method.basis.S
    local NN = method(int).basis.NN
    local ps = cache(int).ps
    local S₁ = method(int).basis.S₁
    local NP = method(int).basis.NP

    local N_plot = method(int).record_grid_points
    local T = eltype(x)
    network_inputs = reshape(collect(range(zero(T), one(T), N_plot)), 1, N_plot)

    @debug "solution x after solving by Newton" x

    for d in 1:D
        densenet_unpack!(ps[d], x, d, S₁, S, NP)
        stage_values[:, d] = NN(network_inputs, ps[d])[:]
    end

    @debug "stages prediction after solving" stage_values
    @debug "sol from this step q:", sol.q, "p:", sol.p
end
