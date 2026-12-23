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
include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))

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

# Measured on Float64, S = 4, R = 8, D = 1, Julia 1.13.5, `--check-bounds=auto`
# (bytes per call, minimum of 5 warm single-call readings via `min_allocated`):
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

# Measure through `min_allocated` (one warm-up call plus the minimum of `n` single-call
# `@allocated` readings behind a function barrier) so that boxed `@testset` captures and
# stray runtime spikes are excluded.
residual_bytes(p, n = 5) = min_allocated(n, residual!, p.b, p.x, p.s, p.params, p.int)

function initial_guess_bytes(p, n = 5)
    return min_allocated(n, initial_guess!, p.s, nothing, p.params, p.int)
end

struct AllocSchedule{N}
    calls::Base.RefValue{Int}
    spike_calls::NTuple{N, Int}
    sink::Base.RefValue{Vector{Float64}}
end

function (p::AllocSchedule)()
    c = (p.calls[] += 1)
    if c in p.spike_calls
        p.sink[] = Vector{Float64}(undef, 16)
    end
    return nothing
end

struct KwAllocProbe
    calls::Base.RefValue{Int}
    matched::Base.RefValue{Bool}
    expected_n::Int
    sink::Base.RefValue{Vector{Float64}}
end

function (p::KwAllocProbe)(; n::Int = -1)
    p.calls[] += 1
    p.matched[] &= (n == p.expected_n)
    if n > 0
        p.sink[] = Vector{Float64}(undef, n)
    end
    return nothing
end

@testset "min_allocated" begin
    # Positive and zero-allocation controls.
    @test min_allocated(collect, Float64[1.0, 2.0, 3.0]) > 0
    @test min_allocated(sum, Float64[1.0, 2.0, 3.0]) == 0

    sink = Ref(Float64[])
    always = AllocSchedule(Ref(0), (1, 2, 3, 4, 5, 6), sink)
    @test min_allocated(always) > 0
    @test always.calls[] == 6

    never = AllocSchedule(Ref(0), (), sink)
    @test min_allocated(never) == 0
    @test never.calls[] == 6

    # Guard rejects n < 1 before invoking f.
    for bad_n in (0, -3)
        guard_probe = AllocSchedule(Ref(0), (), sink)
        @test_throws Regex("^ArgumentError: min_allocated requires n >= 1, got $(bad_n)\$") min_allocated(
            bad_n, guard_probe)
        @test guard_probe.calls[] == 0
    end

    # Warm-up call is excluded from the measured minimum (n = 1 runs warm-up + 1 reading).
    warmup_only = AllocSchedule(Ref(0), (1,), sink)
    @test min_allocated(1, warmup_only) == 0
    @test warmup_only.calls[] == 2

    # Spike rejection across middle readings, the final reading n + 1, and all readings but n + 1.
    mid_spike = AllocSchedule(Ref(0), (3,), sink)
    @test min_allocated(mid_spike) == 0
    @test mid_spike.calls[] == 6

    final_spike = AllocSchedule(Ref(0), (6,), sink)
    @test min_allocated(final_spike) == 0
    @test final_spike.calls[] == 6

    only_final_clean = AllocSchedule(Ref(0), (1, 2, 3, 4, 5), sink)
    @test min_allocated(only_final_clean) == 0
    @test only_final_clean.calls[] == 6

    # Explicit n counts and spike on final reading n + 1.
    explicit_final_spike = AllocSchedule(Ref(0), (4,), sink)
    @test min_allocated(3, explicit_final_spike) == 0
    @test explicit_final_spike.calls[] == 4

    explicit_one_alloc = AllocSchedule(Ref(0), (2,), sink)
    @test min_allocated(1, explicit_one_alloc) > 0
    @test explicit_one_alloc.calls[] == 2

    # Keyword forwarding on warm-up and measured calls, including a keyword named `n`.
    kw_zero = KwAllocProbe(Ref(0), Ref(true), 0, sink)
    @test min_allocated(kw_zero; n = 0) == 0
    @test kw_zero.calls[] == 6
    @test kw_zero.matched[]

    kw_alloc = KwAllocProbe(Ref(0), Ref(true), 16, sink)
    @test min_allocated(kw_alloc; n = 16) > 0
    @test kw_alloc.calls[] == 6
    @test kw_alloc.matched[]

    kw_explicit = KwAllocProbe(Ref(0), Ref(true), 16, sink)
    @test min_allocated(3, kw_explicit; n = 16) > 0
    @test kw_explicit.calls[] == 4
    @test kw_explicit.matched[]

    kw_explicit_zero = KwAllocProbe(Ref(0), Ref(true), 0, sink)
    @test min_allocated(3, kw_explicit_zero; n = 0) == 0
    @test kw_explicit_zero.calls[] == 4
    @test kw_explicit_zero.matched[]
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

# Repeated `min_allocated` samples of `oga_fit`: each sample warms and takes the minimum of
# 5 readings so a stray runtime spike does not widen the spread, while per-call growth still
# increases later samples.
function oga_fit_bytes(args, kw, n = 3)
    return [min_allocated(oga_fit, args...; kw...) for _ in 1:n]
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
