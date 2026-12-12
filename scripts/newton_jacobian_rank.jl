# The rank of the Newton Jacobian of a ShallowNet integrator, at a converged point.
#
#     julia --startup-file=no --project=scripts scripts/newton_jacobian_rank.jl
#
# This is the check behind issue #98 and behind the `initsolver` docstring in
# `src/nvi/network_integrator_core.jl`. The claim it establishes is *not* "the Jacobian is
# ill-conditioned" but the stronger and quite different one that it is **exactly rank
# deficient**: the spectrum has a gap of many orders rather than a decay, so the deficiency is a
# property of the ansatz and no tolerance choice makes it go away.
#
# Two mechanisms stack, and the script reports the evidence for each.
#
#   1. **Positive homogeneity of the activation.** `relu_k(k)` satisfies `σ(λx) = λᵏσ(x)`, so
#      rescaling one neuron as `(wᵢ, bᵢ, cᵢ) ↦ (λwᵢ, λbᵢ, λ⁻ᵏcᵢ)` leaves the trajectory
#      pointwise unchanged. The residual depends on the parameters only through the trajectory,
#      so its Jacobian annihilates the `S` generators `(δwᵢ, δbᵢ, δcᵢ) = (wᵢ, bᵢ, −k cᵢ)`. This
#      half is intrinsic and permanent.
#   2. **Collapse onto a polynomial.** Where every pre-activation keeps one sign across the
#      element, `max(0, z)ᵏ = zᵏ` identically and the whole ansatz is a degree-`k` polynomial —
#      `3S + 1` parameters onto `k + 2` coefficients.
#
# What is measured here is their *combined* effect, the rank, and not the split between them.
# Each row also prints the kinks `τᵢ = −bᵢ/wᵢ` and the weights `cᵢ`, which show the mechanism at
# work: a kink outside `[0, 1]` is a neuron collapsed onto a cubic, and a `cᵢ` near zero is a dead
# neuron, whose `wᵢ` and `bᵢ` are free. What the `S`-dependence shows is an **offset**.
# Mechanism 1 alone predicts a deficiency of exactly `S` — one generator per neuron — i.e. 4, 5,
# 6. Measured on the converged `OGA1d` rows it is 8, 9, 10 (rank 5 of 13, 7 of 16, 9 of 19): the
# slope is 1, so mechanism 1 accounts for all of the growth, and a constant 4 sits on top of it.
# Four is what a cubic collapse would contribute, `k + 1` coefficients of the polynomial the
# ansatz degenerates to.
#
# **Why ForwardDiff and not finite differences.** On the converged rows the null directions are
# annihilated to `σ_{r+1}/σ₁` between 6e-13 and 5e-11 of the row-equilibrated Jacobian, five to
# nine orders below the last kept singular value. A central-difference Jacobian carries a
# truncation and cancellation error of the order of `eps^(2/3) ≈ 4e-11` relative at its best
# step, as large as the dropped singular values, which makes an exact null space look merely
# "suppressed" and turns the measurement into the ill-conditioning reading this script exists to
# refute. (That floor is not measured here.) The Jacobian is `ForwardDiff.jacobian` of the
# integrator's `residual!`, ForwardDiff through the symbolic basis with no fallback, taken by a
# `jacobian` callback of the Newton solve at the solve's own iterate and parameters; the table
# reads the last one of the last step.
#
# **Why a converged point.** The constraint row annihilates the scaling fibre unconditionally,
# but the second-derivative rows only do so at a critical point of the discrete action, so a rank
# measured where Newton did not converge means nothing. The table shows this directly: the rows
# marked `NOT CONVERGED` report ranks anywhere from 4 to full rank, against a converged 5 of 13 at
# the same `S`. Their gaps are not evidence either way — measured `Inf, 4.6, 5.8, 1.9, 0.5, 2.6`,
# where the `Inf` is structural (a full-rank row has no dropped singular value to compare against)
# and the 5.8 equals a converged row's. Every row therefore carries the final residual of its
# solve, and only the unmarked ones are evidence.

using LinearAlgebra
using Printf
using QuadratureRules
using ForwardDiff
using GeometricIntegratorsBase
import GeometricSolvers
using GeometricProblems.HarmonicOscillator
using NonlinearIntegrators

const T = Float64

# The tolerance the rank is reported at, the cut `√eps(T)` of the integrator's truncated SVD. The
# `rank` column counts at it on the row-equilibrated matrix, the integrator's own SVD on the raw
# one, so the two can differ; the `solver` column is the rank that the truncated SVD keeps.
const RTOL = sqrt(eps(T))

# Defined here rather than imported: `relu_k` lives in `test/helpers/testsetup.jl`, and a script in
# `scripts/` that reaches into the test suite would break the moment the suite is reorganised.
# This is the same one line, and it is the activation the whole of #98 is about.
relu_k(k::Int = 3) = x -> max(zero(x), x)^k

# Likewise a test-suite shorthand rather than a package export.
gauss(::Type{T}, R = 8) where {T} = QuadratureRules.GaussLegendreQuadrature(T, R)

"The harmonic-oscillator LODE the unit tests drive, at the element these methods integrate over."
function ho_problem(::Type{T}) where {T}
    HarmonicOscillator.lodeproblem([T(0.5)], [T(0.0)];
        timespan = (T(0.0), T(1.0)), timestep = T(0.5))
end

"The last Jacobian that the Newton solve evaluated, and the iterate it evaluated it at."
const LAST_J = Ref{Matrix{T}}()
const LAST_X = Ref{Vector{T}}()

"""
The Jacobian callback of the Newton solve: `ForwardDiff.jacobian` of the integrator's `residual!`
at the solve's own iterate `x` and parameters `p`, written into the solver's buffer `J`, with a
copy of `J` and `x` kept in `LAST_J` and `LAST_X`.

The Jacobian is taken inside the solve because the parameters do not keep the step's system:
when `integrate` returns, the solution that `p` holds is already the updated state, and the
residual there is not the one that the solve drove to zero.
"""
function recording_jacobian!(J, x, p)
    ForwardDiff.jacobian!(J, (r, y) -> GeometricIntegratorsBase.residual!(r, y, p), similar(x), x)
    LAST_J[] = copy(J)
    LAST_X[] = copy(x)
    return J
end

"""
Integrate two steps with the integrator's default Newton method and `recording_jacobian!` as its
Jacobian, and hand back the GeometricSolvers solver of the integrator and the status of the last
step, which a callback of the run keeps. `LAST_J` and `LAST_X` then hold the last Jacobian of the
last step's solve and its iterate. Two steps and not one: the first is driven from the initial
condition, and it is the second that runs from a state the method itself produced.

A `NONFINITE` or `SINGULAR` step ends the run before the callback, so the status of the second
step is then missing: the status handed back is `nothing` unless the run copies both steps.
"""
function converged_solver(S, seed)
    basis = ShallowNetBasis{T}(relu_k(3), S)
    method = ShallowNet(basis, gauss(T, 8);
        show_status = false, bias_interval = [-T(pi), T(pi)], dict_amount = 400,
        initial_guess_method = seed)
    prob = ho_problem(T)
    solver = GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.Backtracking(), jacobian = recording_jacobian!)
    int = GeometricIntegrator(prob, method; solver)
    laststep = Ref{Any}(nothing)
    integrate(int; callback = (run, n, st) -> (laststep[] = n == run.n₂ ? st : nothing))
    GeometricIntegratorsBase.solver(int), laststep[]
end

"""
Row-equilibrate `J` — scale each row to unit ∞-norm — before taking its singular values.

Without this the spectrum reports the row scaling of the residual as much as the rank: the
constraint row and the second-derivative rows of this system differ by orders of magnitude in
norm, and that spread lands in the singular values on top of the deficiency being measured.
A zero row is left alone rather than divided by zero.
"""
function row_equilibrate(J)
    E = copy(J)
    for i in axes(E, 1)
        s = maximum(abs, view(E, i, :))
        s > 0 && (view(E, i, :) ./= s)
    end
    E
end

println("Julia $(VERSION), rank tolerance = sqrt(eps) = ", RTOL)
println("harmonic oscillator, D = 1, gauss(T, 8), relu_k(3), dict_amount = 400, ",
    "bias_interval = [-π, π]")
println()
@printf("%3s %22s %7s %6s %6s %6s %11s %11s %11s\n",
    "S", "seed", "unknown", "rank", "solver", "gap", "residual", "σ_r/σ_1", "σ_r+1/σ_1")

# Named explicitly: all three seeds are `OGA{...}` aliases, so `nameof(typeof(seed))` prints
# `OGA` for every one of them and the table cannot be read.
const SEEDS = (("OGA1d", OGA1d()),
    ("OGA1dNormalized", OGA1dNormalized()),
    ("OGA1dStable", OGA1dStable()))

for S in (4, 5, 6), (seed_name, seed) in SEEDS

    s, st = converged_solver(S, seed)
    x = LAST_X[]
    J = LAST_J[]
    σ = svdvals(row_equilibrate(J))
    n = size(J, 2)
    r = count(>(RTOL * σ[1]), σ)
    resid = st === nothing ? NaN : st.fnorm
    # the rank that the truncated SVD of the solver keeps, at its own cut on the raw Jacobian
    σraw = svdvals(J)
    rsolver = count(>(s.method.linsolve.rtol * σraw[1]), σraw)

    # the gap: how many orders separate the last kept singular value from the first dropped one
    gap = r < n ? log10(σ[r] / σ[r + 1]) : Inf

    @printf("%3d %22s %7d %6d %6d %6.1f %11.2e %11.2e %11.2e%s\n",
        S, seed_name, n, r, rsolver, gap, resid, σ[r] / σ[1],
        r < n ? σ[r + 1] / σ[1] : 0.0,
        resid < 1e-8 ? "" : "   NOT CONVERGED — not evidence")

    # The kinks τᵢ = −bᵢ/wᵢ and the output weights cᵢ of the iterate (D = 1: x = (c, p̃, w, b)).
    # A kink outside [0, 1] makes its neuron a cubic on the element; a `c` near zero is a dead
    # neuron, whose `w` and `b` are then free.
    c, w, b = x[1:S], x[(S + 2):(2S + 1)], x[(2S + 2):(3S + 1)]
    println("      τ = ", join(round.(-b ./ w; sigdigits = 3), " "))
    println("      c = ", join(round.(c; sigdigits = 2), " "))
end

println()
println("`unknown` is D*(3S+1); `rank` counts σ > sqrt(eps)*σ₁ of the row-equilibrated Jacobian;")
println("`solver` is the rank the integrator's truncated SVD keeps; `gap` is log₁₀(σ_r/σ_{r+1}).")
println("The Jacobian has full rank when rank == unknown.")
