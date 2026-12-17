# Inference and allocation regression gates for the Newton hot path.
#
# `residual!` runs once per Newton iteration *and* once per ForwardDiff Jacobian column, so it
# is where a type instability or a stray temporary actually costs something. Before the audit
# the suite had exactly one `@inferred` (on `oga_fit`, in oga_kernels.jl) and no allocation
# assertion anywhere, which is how the two integrators that allocated ~212 kB per residual
# evaluation stayed that way.
#
# The budgets below are *ceilings*, set roughly 1.5× above the measured figure so that ordinary
# variation between Julia versions and platforms does not turn this into a flaky test. They are
# here to catch a regression of the kind the audit found — a factor of two or more — not to pin
# an exact byte count. Update them deliberately, with the measurement, when the hot path
# legitimately changes.

using Test
using NonlinearIntegrators
include(joinpath(@__DIR__, "..", "helpers", "testsetup.jl"))

using GeometricIntegratorsBase: solutionstep, nlsolution, residual!, initial_guess!, current
using GeometricSolutions: timesteps

# Drive one integrator to the point where `residual!` can be called repeatedly with a fixed
# argument, which is the only way to measure it in isolation: measuring a whole `integrate`
# call conflates per-call cost with how many Newton iterations that configuration happened to
# take, and those differ by more than an order of magnitude between integrators.
function residual_probe(make, ::Type{T}) where {T}
    prob = ho_problem(T)
    m = make(T)
    int = m isa TemporalELM ?
          GeometricIntegrator(prob, m; max_iterations = MAX_NEWTON_ITERATIONS) :
          GeometricIntegrator(prob, m;
        regularization_factor = T(1e-5), max_iterations = MAX_NEWTON_ITERATIONS)
    sol = GeometricIntegratorsBase.GeometricSolution(prob)
    solstep = solutionstep(int, sol[0])
    GeometricIntegratorsBase.reset!(solstep, timesteps(sol)[1])
    s = current(solstep)
    params = GeometricIntegratorsBase.parameters(prob)
    initial_guess!(s, nothing, params, int)
    x = nlsolution(int)
    b = similar(x)
    return (; int, s, params, x, b)
end

# Measured on Float64, S = 4, R = 8, D = 1, Julia 1.13.5 and 1.14.0-beta2, `--check-bounds=auto`
# (bytes per call, averaged over the calls of one measurement):
#
#                                 residual!   initial_guess!
#   ShallowNet                         0        15 312
#   ShallowNetReversible               0        13 952
#   ShallowNetAutodiff                 0        15 552
#   ShallowNetAutodiffReversible       0        12 240
#   DenseNet                           0       (no budget)
#   VISE                               0         9 600
#   TemporalELM (:chebykan, r = 6)     0             0
#
# A measured 0 has no 1.5× ceiling. The ceiling is 32 bytes instead: half of the 64 bytes of
# the smallest heap array, a one-element `Vector{Float64}`, so one such temporary per call
# fails it. This holds for every `residual!` and for the `initial_guess!` of TemporalELM. Of
# each other `initial_guess!` figure, 9 248 bytes are the temporaries of the
# `MidpointExtrapolation` that seeds the sub-step history once per step, as in `integrate`.
# The other `initial_guess!` ceilings are 1.5× the figures above. They sit far below what they
# must catch: one rebuilt sub-step predictor costs 71 536 bytes per step for the 10 sub-steps
# of the shallow networks and 200 464 for the 100 of VISE, and one rebuilt OGA dictionary
# 172 000 to 176 000.
const RESIDUAL_ALLOC_BUDGET = 32

const INITIAL_GUESS_ALLOC_BUDGET = Dict(
    "ShallowNet" => 23_000,
    "ShallowNetReversible" => 21_000,
    "ShallowNetAutodiff" => 23_400,
    "ShallowNetAutodiffReversible" => 18_400,
    "VISE" => 14_400
)

# The measurement has to happen inside a function taking `p` as an argument, not inline in a
# `@testset` body. `@testset` wraps its body in a closure, so an inline `@allocated` also
# measures the boxed access to every captured variable.
function residual_bytes(p, n = 10)
    residual!(p.b, p.x, p.s, p.params, p.int)                 # compile / first touch
    return (@allocated for _ in 1:n
        residual!(p.b, p.x, p.s, p.params, p.int)
    end) ÷ n
end

function initial_guess_bytes(p, n = 5)
    initial_guess!(p.s, nothing, p.params, p.int)             # warm cache + compile
    return (@allocated for _ in 1:n
        initial_guess!(p.s, nothing, p.params, p.int)
    end) ÷ n
end

@testset "residual! hot path" begin
    for row in NETWORK_INTEGRATORS
        @testset "$(row.name)" begin
            p = residual_probe(row.make, Float64)

            @testset "allocations" begin
                bytes = residual_bytes(p)
                @debug "$(row.name) residual! bytes" bytes
                @test bytes <= RESIDUAL_ALLOC_BUDGET
            end

            if haskey(INITIAL_GUESS_ALLOC_BUDGET, row.name)
                @testset "cached initial_guess! allocations" begin
                    ig_bytes = initial_guess_bytes(p)
                    @debug "$(row.name) initial_guess! bytes" ig_bytes
                    @test ig_bytes <= INITIAL_GUESS_ALLOC_BUDGET[row.name]
                end
            end

            @testset "inference" begin
                # A weak gate, deliberately kept as a tripwire rather than relied on:
                # `@inferred` compares the *return* type against `typeof(result)`, and
                # `residual!` returns `nothing`, so it passes as long as inference reaches
                # `Nothing` — which it can do with runtime dispatch throughout the body. What
                # it does catch is the call becoming uninferable altogether, e.g. a cache
                # lookup that stops folding. The allocation budget above is the assertion that
                # actually bites; `jet.jl` is the one that checks dispatch directly.
                @test (@inferred residual!(p.b, p.x, p.s, p.params, p.int)) isa Any
            end
        end
    end

    @testset "VISE" begin
        p = residual_probe(
            T -> VISE(build_vise_basis(T), gauss(T, 8), T[-0.5, sqrt(T(0.5)), -T(pi) / 2]),
            Float64)
        @test residual_bytes(p) <= RESIDUAL_ALLOC_BUDGET
        @test initial_guess_bytes(p) <= INITIAL_GUESS_ALLOC_BUDGET["VISE"]
        @test (@inferred residual!(p.b, p.x, p.s, p.params, p.int)) isa Any
    end

    @testset "TemporalELM" begin
        p = residual_probe(
            T -> TemporalELM(gauss(T, 8); features = :chebykan, nfeatures = 6), Float64)
        @test residual_bytes(p) <= RESIDUAL_ALLOC_BUDGET
        @test initial_guess_bytes(p) <= RESIDUAL_ALLOC_BUDGET
        @test (@inferred residual!(p.b, p.x, p.s, p.params, p.int)) isa Any
    end
end

# Repeated `@allocated` samples of one `oga_fit` call, measured inside a function for the same
# reason `residual_bytes` is: a `@testset` body is a closure, and an inline `@allocated` would
# fold the boxed access to every captured variable into the number.
function oga_fit_bytes(args, kw, n = 3)
    oga_fit(args...; kw...)                                   # compile / first touch
    return [(@allocated oga_fit(args...; kw...)) for _ in 1:n]
end

@testset "oga_fit is allocation-stable across dimensions" begin
    # The OGA seed builds a dictionary-sized `Ψ` per call. This does not assert a small number
    # — the matrix is genuinely large — only that repeated calls with identical arguments cost
    # the same, i.e. that nothing has started growing per invocation.
    #
    # Three samples and a tolerance, not `a1 == a2`. Exact byte equality between two
    # `@allocated` calls is not a property of this code: the same assertion read 222 374 vs
    # 222 438 on Windows / 1.13.0-rc3 and 155 894 vs 155 846 on Windows / nightly — tens of
    # bytes, and in *opposite* directions, which is measurement noise rather than growth.
    # (The two totals differ by 30% between those builds, so the absolute figure is not a
    # stable quantity either, which is why nothing is pinned here.)
    #
    # Growth is what the test is for, and growth compounds: over `n` samples it widens the
    # spread by `n` times the per-call leak, where the noise floor stays put. So the assertion
    # is on the spread, at ~4 kB against a ~200 kB measurement — two orders of magnitude above
    # the noise seen, and far below the per-call `Ψ` that a regression here would add.
    nodes, weights, y = oga_testcase(Float64)
    σ = relu_k(3)
    args = (OGA1d(), σ, nodes, weights, y, 4)
    kw = (; bias_interval = [-Float64(pi), Float64(pi)], dict_amount = 200)

    bytes = oga_fit_bytes(args, kw)
    spread = maximum(bytes) - minimum(bytes)
    @debug "oga_fit bytes" bytes spread
    @test spread ≤ max(4096, minimum(bytes) ÷ 100)
end
