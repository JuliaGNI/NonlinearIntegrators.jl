# Reusable physics diagnostics, geometric structure audits, Jacobian rank / active-kink /
# branch-jump diagnostics, predictor & non-symplectic RK4 controls, allocation / timing
# measurement helpers, the dual residual of the curve of a step, the error of each coordinate, and
# a count of the evaluations of the force for the NonlinearIntegrators.jl ODE benchmark.
#
# `run_ode_diagnostics_selfchecks()` checks the energy, Kepler, Toda, symplecticity,
# reversibility, Jacobian-rank and performance helpers, the expected-status check
# `ode_unexpected`, the solver outcome in the records and the summary table, the status of a
# structure row, and the rows on Kepler's problem whose status round-off decides; the energy,
# Kepler, Toda, symplecticity, unconverged-solve, expected-error, solver-outcome and round-off
# checks each include a negative control.

using ForwardDiff
using GeometricIntegrators
using GeometricIntegratorsBase
using GeometricIntegratorsBase: GeometricIntegrator, current, nlsolution, residual!, reset!,
                                solutionstep
using GeometricSolutions
using GeometricSolutions: timesteps
import GeometricSolvers
using LinearAlgebra
using NonlinearIntegrators
using Printf
using QuadratureRules
using Statistics
using Test

# ---- 1. Energy oscillation vs linear secular drift ---------------------------

function _linear_fit(t::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    n = length(t)
    length(y) == n || throw(DimensionMismatch("t and y must share length"))
    n < 2 && return (intercept = isempty(y) ? 0.0 : Float64(y[1]), slope = 0.0)
    τ = Float64.(t) .- Float64(t[1])
    yf = Float64.(y)
    τm = sum(τ) / n
    ym = sum(yf) / n
    num = 0.0
    den = 0.0
    for i in 1:n
        d = τ[i] - τm
        num += d * (yf[i] - ym)
        den += d * d
    end
    slope = den == 0.0 ? 0.0 : num / den
    intercept = ym - slope * τm
    return (; intercept, slope)
end

"""
    energy_oscillation_and_drift(t, energies)

Decompose relative Hamiltonian error `(H(t) - H(t0)) / max(|H(t0)|, eps)` into:
- `max_rel_err`: maximum absolute relative error,
- `osc_amplitude`: detrended oscillation amplitude,
- `drift_slope`: linear least-squares secular drift slope (per unit time),
- `total_drift`: `|drift_slope| * (t[end] - t[1])`.
"""
function energy_oscillation_and_drift(
        t::AbstractVector{<:Real},
        energies::AbstractVector{<:Real}
)
    n = length(energies)
    length(t) == n || throw(DimensionMismatch("t and energies must share length"))
    n == 0 && return (; max_rel_err = NaN, osc_amplitude = NaN, drift_slope = NaN,
        total_drift = NaN, rel_series = Float64[])
    if any(!isfinite, energies)
        return (; max_rel_err = Inf, osc_amplitude = Inf, drift_slope = Inf,
            total_drift = Inf, rel_series = Float64.(energies))
    end
    H0 = Float64(energies[1])
    scale = max(abs(H0), eps(Float64))
    rel = [(Float64(energies[i]) - H0) / scale for i in 1:n]
    fit = _linear_fit(t, rel)
    τ = Float64.(t) .- Float64(t[1])
    detrended = [rel[i] - (fit.intercept + fit.slope * τ[i]) for i in 1:n]
    return (;
        max_rel_err = maximum(abs, rel),
        osc_amplitude = maximum(abs, detrended),
        drift_slope = fit.slope,
        total_drift = abs(fit.slope * (Float64(t[end]) - Float64(t[1]))),
        rel_series = rel
    )
end

# ---- 2. Trajectory errors & phase / frequency error --------------------------

function trajectory_errors(
        q_num::AbstractVector{<:AbstractVector{<:Real}},
        q_ref::AbstractVector{<:AbstractVector{<:Real}}
)
    n = min(length(q_num), length(q_ref))
    n == 0 && return (; max_abs_err = NaN, max_rel_err = NaN, l2_rel_err = NaN,
        final_abs_err = NaN)
    max_abs = 0.0
    max_ref = 0.0
    sum_err2 = 0.0
    sum_ref2 = 0.0
    for i in 1:n
        if any(!isfinite, q_num[i])
            return (; max_abs_err = Inf, max_rel_err = Inf, l2_rel_err = Inf,
                final_abs_err = Inf)
        end
        diff_i = norm(q_num[i] .- q_ref[i], Inf)
        ref_i = norm(q_ref[i], Inf)
        max_abs = max(max_abs, diff_i)
        max_ref = max(max_ref, ref_i)
        sum_err2 += sum(abs2, q_num[i] .- q_ref[i])
        sum_ref2 += sum(abs2, q_ref[i])
    end
    final_abs = norm(q_num[n] .- q_ref[n], Inf)
    return (;
        max_abs_err = max_abs,
        max_rel_err = max_abs / max(max_ref, eps(Float64)),
        l2_rel_err = sqrt(sum_err2) / max(sqrt(sum_ref2), eps(Float64)),
        final_abs_err = final_abs
    )
end

function _unwrap_phase(ϕ::AbstractVector{<:Real})
    n = length(ϕ)
    out = Vector{Float64}(undef, n)
    n == 0 && return out
    shift = 0.0
    prev = Float64(ϕ[1])
    out[1] = prev
    for i in 2:n
        cur = Float64(ϕ[i]) + shift
        Δ = cur - prev
        while Δ > π
            shift -= 2π
            cur -= 2π
            Δ -= 2π
        end
        while Δ < -π
            shift += 2π
            cur += 2π
            Δ += 2π
        end
        out[i] = cur
        prev = cur
    end
    return out
end

"""
    phase_and_frequency_error(t, q_num, p_num, q_ref, p_ref; q_center = 0.0, ω_scale = 1.0)

Separate phase/frequency drift from amplitude error on 1D oscillatory orbits by fitting
the unwrapped phase angle `atan(-p / ω_scale, q - q_center)` against time.
"""
function phase_and_frequency_error(
        t::AbstractVector{<:Real},
        q_num::AbstractVector{<:AbstractVector{<:Real}},
        p_num::AbstractVector{<:AbstractVector{<:Real}},
        q_ref::AbstractVector{<:AbstractVector{<:Real}},
        p_ref::AbstractVector{<:AbstractVector{<:Real}};
        q_center::Real = 0.0,
        ω_scale::Real = 1.0
)
    qc = Float64(q_center)
    ws = Float64(ω_scale)
    n = min(length(t), length(q_num), length(q_ref))
    n < 4 && return (; rel_freq_err = NaN, max_phase_err = NaN)
    ϕ_num = _unwrap_phase([atan(-Float64(p_num[i][1]) / ws, Float64(q_num[i][1]) - qc)
                           for i in 1:n])
    ϕ_ref = _unwrap_phase([atan(-Float64(p_ref[i][1]) / ws, Float64(q_ref[i][1]) - qc)
                           for i in 1:n])
    ω_num = _linear_fit(@view(t[1:n]), ϕ_num).slope
    ω_ref = _linear_fit(@view(t[1:n]), ϕ_ref).slope
    rel_freq = abs(ω_num - ω_ref) / max(abs(ω_ref), eps(Float64))
    max_phase = maximum(i -> abs(ϕ_num[i] - ϕ_ref[i]), eachindex(ϕ_num, ϕ_ref))
    return (; rel_freq_err = rel_freq, max_phase_err = max_phase)
end

# ---- 3. Problem-specific geometric invariants --------------------------------

"""
    toda_lax_invariants(q, p; α = 0.64)

Compute the `N` Flaschka Lax-pair conserved quantities `I_k = tr(L^k) / k` (`k = 1..N`)
for the periodic Toda lattice `H = 1/2 ∑ p_j^2 + α ∑ exp(q_j - q_{j+1})`.
"""
function toda_lax_invariants(q::AbstractVector{<:Real}, p::AbstractVector{<:Real}; α::Float64 = 0.64)
    N = length(q)
    L = zeros(Float64, N, N)
    sα = 0.5 * sqrt(α)
    for j in 1:N
        L[j, j] = 0.5 * Float64(p[j])
        jn = j == N ? 1 : j + 1
        aj = sα * exp(0.5 * (Float64(q[j]) - Float64(q[jn])))
        L[j, jn] += aj
        L[jn, j] += aj
    end
    λs = eigvals(Symmetric(L))
    return [sum(λ -> λ^k, λs) / k for k in 1:N]
end

function toda_lax_drift(qs, ps; α::Float64 = 0.64)
    isempty(qs) && return (; max_invariants_err = NaN, per_invariant_err = Float64[])
    I0 = toda_lax_invariants(qs[1], ps[1]; α = α)
    N = length(I0)
    errs = zeros(Float64, N)
    for (q, p) in zip(qs, ps)
        if any(!isfinite, q) || any(!isfinite, p)
            return (; max_invariants_err = Inf, per_invariant_err = fill(Inf, N))
        end
        Ik = toda_lax_invariants(q, p; α = α)
        for k in 1:N
            scale = max(abs(I0[k]), 1.0)
            errs[k] = max(errs[k], abs(Ik[k] - I0[k]) / scale)
        end
    end
    return (; max_invariants_err = maximum(errs), per_invariant_err = errs)
end

"""
    kepler_invariants(q, p; μ = 1.0)

Compute energy `H`, angular momentum `Lz = q1*p2 - q2*p1`, Laplace–Runge–Lenz vector
`A = p × L - μ q / r`, eccentricity `e = ‖A‖ / μ`, and perihelion angle `ϖ = atan(A2, A1)`.
"""
function kepler_invariants(q::AbstractVector{<:Real}, p::AbstractVector{<:Real}; μ::Float64 = 1.0)
    q1, q2 = Float64(q[1]), Float64(q[2])
    p1, p2 = Float64(p[1]), Float64(p[2])
    r = hypot(q1, q2)
    H = 0.5 * (p1^2 + p2^2) - μ / r
    Lz = q1 * p2 - q2 * p1
    # p × (0, 0, Lz) = (p2 * Lz, -p1 * Lz)
    A1 = p2 * Lz - μ * q1 / r
    A2 = -p1 * Lz - μ * q2 / r
    e = hypot(A1, A2) / μ
    ϖ = atan(A2, A1)
    return (; H, Lz, A = (A1, A2), e, ϖ)
end

function kepler_diagnostics(ts, qs, ps; μ::Float64 = 1.0)
    isempty(qs) && return (; max_Lz_err = NaN, max_e_err = NaN, max_precession = NaN,
        precession_rate = NaN)
    inv0 = kepler_invariants(qs[1], ps[1]; μ = μ)
    max_Lz = 0.0
    max_e = 0.0
    ϖs = Vector{Float64}(undef, length(qs))
    for (i, (q, p)) in enumerate(zip(qs, ps))
        if any(!isfinite, q) || any(!isfinite, p)
            return (; max_Lz_err = Inf, max_e_err = Inf, max_precession = Inf,
                precession_rate = Inf)
        end
        invi = kepler_invariants(q, p; μ = μ)
        max_Lz = max(max_Lz, abs(invi.Lz - inv0.Lz) / max(abs(inv0.Lz), eps(Float64)))
        max_e = max(max_e, abs(invi.e - inv0.e))
        ϖs[i] = invi.ϖ
    end
    ϖ_unwrapped = _unwrap_phase(ϖs)
    max_prec = maximum(x -> abs(x - ϖ_unwrapped[1]), ϖ_unwrapped)
    prec_rate = _linear_fit(ts, ϖ_unwrapped).slope
    return (; max_Lz_err = max_Lz, max_e_err = max_e, max_precession = max_prec,
        precession_rate = prec_rate)
end

"""
    poincare_section_hh(ts, qs, ps)

Extract `(q2, p2)` points on the Hénon–Heiles Poincaré section `q1 = 0, p1 > 0` using
cubic Hermite interpolation across every upward crossing `q1[n] ≤ 0 < q1[n+1]`.
"""
function poincare_section_hh(ts, qs, ps)
    q2_sec = Float64[]
    p2_sec = Float64[]
    for n in 1:(length(ts) - 1)
        q1a, q1b = Float64(qs[n][1]), Float64(qs[n + 1][1])
        if q1a <= 0.0 && q1b > 0.0
            h = Float64(ts[n + 1] - ts[n])
            p1a, p1b = Float64(ps[n][1]), Float64(ps[n + 1][1])
            # Cubic Hermite for q1(s) on s ∈ [0, 1] with q1'(0) = h*p1a, q1'(1) = h*p1b
            H00(s) = (1 + 2s) * (1 - s)^2
            H10(s) = s * (1 - s)^2
            H01(s) = s^2 * (3 - 2s)
            H11(s) = s^2 * (s - 1)
            q1_at(s) = H00(s) * q1a + H10(s) * (h * p1a) + H01(s) * q1b + H11(s) * (h * p1b)
            # Bisection to 1e-13
            lo, hi = 0.0, 1.0
            for _ in 1:50
                mid = 0.5 * (lo + hi)
                if q1_at(mid) <= 0.0
                    lo = mid
                else
                    hi = mid
                end
            end
            s = 0.5 * (lo + hi)
            p1_s = (1 - s) * p1a + s * p1b
            if p1_s > 0.0
                q2a, q2b = Float64(qs[n][2]), Float64(qs[n + 1][2])
                p2a, p2b = Float64(ps[n][2]), Float64(ps[n + 1][2])
                q2_s = H00(s) * q2a + H10(s) * (h * p2a) + H01(s) * q2b + H11(s) * (h * p2b)
                # Linear/midpoint p2 interpolation (cubic derivative for p2 uses force)
                p2_s = (1 - s) * p2a + s * p2b
                push!(q2_sec, q2_s)
                push!(p2_sec, p2_s)
            end
        end
    end
    return q2_sec, p2_sec
end

# ---- 4. Canonical symplecticity & time-reversibility audits ------------------

function _unpack_sol(res)
    res isa Tuple ? res[1] : res
end

# The counts of a run that has no solver statistics.
const NO_SOLVER_STATS = (; n_failed = -1, max_residual = NaN)

# The outcome of several runs of one method: the return code of the first run that did not end
# `Success`, the number of such runs, and the largest `n_failed` and `max_residual` of one run.
function worst_outcome(outcomes)
    failed = filter(o -> o.retcode != "Success", outcomes)
    return (;
        retcode = isempty(failed) ? "Success" : first(failed).retcode,
        n_unconverged = length(failed),
        n_failed = maximum(o -> o.n_failed, outcomes; init = -1),
        max_residual = isempty(outcomes) ? NaN : maximum(o -> o.max_residual, outcomes)
    )
end

# The status of a structure row: `errs` holds the messages of the diagnostics that threw, and
# `n_unconverged` counts the audited solves whose `retcode` is not `Success`.
function structure_status(errs, n_unconverged::Int)
    return !isempty(errs) ? :failed : n_unconverged != 0 ? :unconverged : :ok
end

# One-step map `z = (q, p) ↦ Φ_h(z)`. The `solver_outcome` of each solve goes to `outcomes`,
# so a caller can tell a defect of converged steps from one of steps that stopped at the iteration
# cap.
function canonical_step_map(
        spec::ODEProblemSpec,
        method_builder,
        h::Float64;
        solver_kwargs = (;),
        outcomes::Vector = Any[]
)
    D = spec.D
    function step_map(z::AbstractVector{Float64})
        q0 = z[1:D]
        p0 = z[(D + 1):(2D)]
        pr = spec.build_lode(q0, p0; timespan = (0.0, h), timestep = h)
        meth = method_builder()
        sol = _unpack_sol(integrate(pr, meth; solver_kwargs...))
        push!(outcomes, solver_outcome(sol))
        return vcat(collect(Float64, sol.q[end]), collect(Float64, sol.p[end]))
    end
    return step_map
end

"""
    symplecticity_defect(step_map, q0, p0; eps_fd = 1e-6)

Compute the canonical symplecticity defect `‖(DΦ)^T J DΦ - J‖_∞` and `|det(DΦ) - 1|`
via central finite differences of `step_map`.
"""
function symplecticity_defect(
        step_map,
        q0::AbstractVector{<:Real},
        p0::AbstractVector{<:Real};
        eps_fd::Float64 = 1e-6
)
    D = length(q0)
    z0 = vcat(Float64.(q0), Float64.(p0))
    n = 2D
    DF = zeros(Float64, n, n)
    for j in 1:n
        zp = copy(z0)
        zp[j] += eps_fd
        zm = copy(z0)
        zm[j] -= eps_fd
        fp = step_map(zp)
        fm = step_map(zm)
        if any(!isfinite, fp) || any(!isfinite, fm)
            return (; defect = Inf, det_err = Inf)
        end
        DF[:, j] = (fp .- fm) ./ (2 * eps_fd)
    end
    J = zeros(Float64, n, n)
    for i in 1:D
        J[i, D + i] = 1.0
        J[D + i, i] = -1.0
    end
    defect = maximum(abs, transpose(DF) * J * DF .- J)
    det_err = abs(det(DF) - 1.0)
    return (; defect, det_err)
end

# The problems whose Hamiltonian is not even in the momentum.
const NOT_REVERSIBLE = (:perturbed_pendulum, :perturbed_pendulum_phase)

"""
    time_reversibility_defect(spec, method_builder, h; nsteps = 4, solver_kwargs = (;),
                              use_involution = !(spec.id in NOT_REVERSIBLE),
                              outcomes = Any[])

Integrate `nsteps` steps forward with `+h`, then reverse to `t = 0` and return the
max-norm return defect against `(spec.q0, spec.p0)`. When `use_involution` is `true`
(the default for time-reversal-invariant Hamiltonians `H(q, -p) = H(q, p)`), the
backward leg applies the momentum involution `p -> -p` and integrates forward with `+h`.
When `use_involution` is `false` (default for the problems in `NOT_REVERSIBLE`), the
backward leg integrates directly with `timestep = -h` on `(nsteps * h, 0.0)`. The
`solver_outcome` of each leg goes to `outcomes`.
"""
function time_reversibility_defect(
        spec::ODEProblemSpec,
        method_builder,
        h::Float64;
        nsteps::Int = 4,
        solver_kwargs = (;),
        use_involution::Bool = !(spec.id in NOT_REVERSIBLE),
        outcomes::Vector = Any[]
)
    # one leg: the solution of `prob`, with its outcome recorded
    function leg(prob)
        meth = method_builder()
        sol = _unpack_sol(integrate(prob, meth; solver_kwargs...))
        push!(outcomes, solver_outcome(sol))
        return sol
    end
    T = nsteps * h
    sol_fwd = leg(spec.build_lode(spec.q0, spec.p0; timespan = (0.0, T), timestep = h))
    q_mid = collect(Float64, sol_fwd.q[end])
    p_mid = collect(Float64, sol_fwd.p[end])
    if any(!isfinite, q_mid) || any(!isfinite, p_mid)
        return Inf
    end
    if use_involution
        # Exact ρ-reversibility test for time-reversible H(q, -p) = H(q, p):
        # integrate forward with +h from (q_mid, -p_mid), then flip p back.
        sol_bwd = leg(spec.build_lode(q_mid, -p_mid; timespan = (0.0, T), timestep = h))
        q_end = collect(Float64, sol_bwd.q[end])
        p_end = -collect(Float64, sol_bwd.p[end])
    else
        sol_bwd = leg(spec.build_lode(q_mid, p_mid; timespan = (T, 0.0), timestep = -h))
        q_end = collect(Float64, sol_bwd.q[end])
        p_end = collect(Float64, sol_bwd.p[end])
    end
    if any(!isfinite, q_end) || any(!isfinite, p_end)
        return Inf
    end
    return max(norm(q_end .- spec.q0, Inf), norm(p_end .- spec.p0, Inf))
end

# ---- 5. Jacobian rank, active-kink, and branch-jump audits -------------------

"""
    jacobian_rank_audit(spec, method_builder, h; nsteps = 2, solver_kwargs = (;))

Run `nsteps` steps on `(spec, h)` and inspect the exact ForwardDiff Jacobian of `residual!` at
the solution that the solver accepts on the last step: unknown count, numerical rank (at `√eps`),
nullity, raw and row-equilibrated condition number, largest singular-value spectral gap (in
orders), and the residual norm there.

The Jacobian of the last Newton iteration is taken one step before the accepted solution, at a
residual norm far above the converged one, and its near-null singular values follow that residual.
`ShallowNet` with ReLU³ and `S = 4` on the oscillator gives a gap of 6.9 orders there (residual
norm 1.7e-7) and of 11.6 orders at the accepted solution (2.2e-13).
"""
function jacobian_rank_audit(
        spec::ODEProblemSpec,
        method_builder,
        h::Float64;
        nsteps::Int = 2,
        solver_kwargs = (;)
)
    pr = spec.build_lode(spec.q0, spec.p0; timespan = (0.0, nsteps * h), timestep = h)
    meth = method_builder()
    step_p = Ref{Any}(nothing)
    function rec_jac!(J, x, p)
        ForwardDiff.jacobian!(
            J, (out, y) -> GeometricIntegratorsBase.residual!(out, y, p), similar(x), x)
        # a copy of the step's state: after the solve the integrator moves it to the next step
        step_p[] = (deepcopy(first(p)), Base.tail(p)...)
        return J
    end
    use_svd = (meth isa NonlinearIntegrators.NetworkIntegratorMethod) || (meth isa VISE)
    lin = use_svd ? GeometricSolvers.SVDFactorization() : GeometricSolvers.LUFactorization()
    glob = (use_svd || meth isa TemporalELM) ? GeometricSolvers.Backtracking() :
           GeometricSolvers.Static()
    sv = GeometricSolvers.Newton(; linsolve = lin, globalization = glob, jacobian = rec_jac!)
    int = GeometricIntegrator(pr, meth; solver = sv, solver_kwargs...)
    # the accepted solution of each step, and the state of the step if its solve formed a Jacobian
    x_acc = Ref{Vector{Float64}}(Float64[])
    p_acc = Ref{Any}(nothing)
    function rec_step!(run, k, st)
        x_acc[] = collect(Float64, GeometricIntegratorsBase.nlsolution(run.integrator))
        p_acc[] = step_p[]
        step_p[] = nothing
    end
    integrate(int; callback = rec_step!)
    x_sol = x_acc[]
    n = length(x_sol)
    J = fill(NaN, n, n)
    r = fill(NaN, n)
    if p_acc[] !== nothing
        p = p_acc[]
        ForwardDiff.jacobian!(
            J, (out, y) -> GeometricIntegratorsBase.residual!(out, y, p), r, x_sol)
        GeometricIntegratorsBase.residual!(r, x_sol, p)
    end
    res_norm = norm(r)
    if n == 0 || any(!isfinite, J)
        return (; n_unknowns = n, rank = 0, nullity = n, cond_raw = Inf, cond_eq = Inf,
            gap_orders = 0.0, res_norm = res_norm, x_sol = x_sol)
    end
    σ_raw = svdvals(J)
    cond_raw = σ_raw[end] == 0.0 ? Inf : σ_raw[1] / σ_raw[end]
    # Row equilibration (∞-norm per row, matching `newton_jacobian_rank.jl`)
    Jeq = copy(J)
    for i in axes(Jeq, 1)
        rn = maximum(abs, view(Jeq, i, :))
        rn > 0.0 && (view(Jeq, i, :) ./= rn)
    end
    σ = svdvals(Jeq)
    tol = sqrt(eps(Float64)) * σ[1]
    rk = count(>(tol), σ)
    nullity = n - rk
    cond_eq = σ[end] == 0.0 ? Inf : σ[1] / σ[end]
    gap_orders = 0.0
    if 1 <= rk < n
        gap_orders = log10(max(σ[rk], 1e-300) / max(σ[rk + 1], 1e-300))
    end
    return (; n_unknowns = n, rank = rk, nullity = nullity, cond_raw = cond_raw,
        cond_eq = cond_eq, gap_orders = gap_orders, res_norm = res_norm, x_sol = x_sol)
end

"""
    active_kink_audit(method, x_sol, D)

For `ShallowNet` / `ShallowNetAutodiff` with `ReLU^k`, classify every hidden neuron's
kink `τ = -b/w` as interior (`0 < τ < 1`), active exterior (positive on `[0, 1]`),
or dead exterior (zero on `[0, 1]`), and report max `|c|` on interior kinks.
"""
function active_kink_audit(method::NonlinearIntegrators.ShallowNetMethod, x_sol::AbstractVector, D::Int)
    S = method.basis.S
    is_rev = (method isa ShallowNetReversible) || (method isa ShallowNetAutodiffReversible)
    n_interior = 0
    n_active_ext = 0
    n_dead_ext = 0
    max_c_interior = 0.0
    for k in 1:D
        for i in 1:S
            c = Float64(x_sol[D * (i - 1) + k])
            if is_rev
                pair = div(i + 1, 2)
                w1 = Float64(x_sol[D * (S + 1) + D * (pair - 1) + k])
                b1 = Float64(x_sol[D * (S + 1 + S ÷ 2) + D * (pair - 1) + k])
                if isodd(i)
                    w, b = w1, b1
                else
                    w, b = -w1, w1 + b1
                end
            else
                w = Float64(x_sol[D * (S + 1) + D * (i - 1) + k])
                b = Float64(x_sol[D * (2S + 1) + D * (i - 1) + k])
            end
            if abs(w) < 1e-14
                if b > 0.0
                    n_active_ext += 1
                else
                    n_dead_ext += 1
                end
            else
                τ = -b / w
                if 0.0 < τ < 1.0
                    n_interior += 1
                    max_c_interior = max(max_c_interior, abs(c))
                else
                    # Check sign at midpoint τ = 0.5
                    if 0.5 * w + b > 0.0
                        n_active_ext += 1
                    else
                        n_dead_ext += 1
                    end
                end
            end
        end
    end
    return (; n_total = D * S, n_interior, n_active_ext, n_dead_ext, max_c_interior)
end

function branch_jump_audit(internal_values)
    # Extract parameter vectors across steps when recorded as Vector of vectors / arrays
    if internal_values === nothing || isempty(internal_values)
        return (; max_jump = NaN, median_jump = NaN, jump_ratio = NaN)
    end
    vecs = Vector{Vector{Float64}}()
    for iv in internal_values
        if iv isa AbstractVector{<:Real}
            push!(vecs, Float64.(iv))
        end
    end
    length(vecs) < 2 && return (; max_jump = NaN, median_jump = NaN, jump_ratio = NaN)
    jumps = [norm(vecs[i + 1] .- vecs[i]) for i in 1:(length(vecs) - 1)]
    med = median(jumps)
    mx = maximum(jumps)
    return (; max_jump = mx, median_jump = med, jump_ratio = mx / max(med, eps(Float64)))
end

# ---- 6. Predictor control (10-substep ImplicitMidpoint) & non-symplectic RK4 control ----

"""
    predictor_control(spec, T, h; substeps = 10)

Run the exact warm-start predictor used by `ShallowNet*` (`substeps` substeps of
`ImplicitMidpoint()` per macrostep `h`, default `10`) on the same `LODEProblem` and
downsample to the macrostep grid. Comparing a nonlinear VI against this control shows
whether the variational nonlinear solve actually improves on its own seed. The result
holds the `solver_outcome` of this run and `n_solves`, its number of substeps.
"""
function predictor_control(spec::ODEProblemSpec, T::Float64, h::Float64; substeps::Int = 10)
    h_sub = h / substeps
    pr = spec.build_lode(spec.q0, spec.p0; timespan = (0.0, T), timestep = h_sub)
    sol = integrate(pr, VPRKGauss(1))  # 1-stage VPRKGauss == ImplicitMidpoint for LODEs
    ts_all, q_all, p_all = _extract_qp(sol)
    n_mac = round(Int, T / h) + 1
    ts = [ts_all[1 + (k - 1) * substeps] for k in 1:n_mac]
    qs = [q_all[1 + (k - 1) * substeps] for k in 1:n_mac]
    ps = [p_all[1 + (k - 1) * substeps] for k in 1:n_mac]
    return (; ts, qs, ps, ts_fine = ts_all, qs_fine = q_all, ps_fine = p_all,
        solver_outcome(sol)..., n_solves = (n_mac - 1) * substeps)
end

"""
    rk4_control(spec, T, h; nplot = 41)

Classical explicit 4th-order Runge–Kutta non-symplectic control on the Hamiltonian flow
derived from `spec.hamiltonian` via `ForwardDiff` gradients: `q̇ = ∂H/∂p`, `ṗ = -∂H/∂q`.
Also evaluates the O(h⁴) cubic Hermite continuous extension on `nplot` points per step.
Serves as a failing negative control for canonical symplecticity and long-time energy drift.
"""
function rk4_control(spec::ODEProblemSpec, T::Float64, h::Float64; nplot::Int = 41)
    D = spec.D
    H_fn = spec.hamiltonian
    function rhs(t, z)
        g = ForwardDiff.gradient(zz -> H_fn(t, view(zz, 1:D), view(zz, (D + 1):(2D))), z)
        return vcat(g[(D + 1):(2D)], -g[1:D])
    end
    nsteps = round(Int, T / h)
    ts = [k * h for k in 0:nsteps]
    qs = Vector{Vector{Float64}}(undef, nsteps + 1)
    ps = Vector{Vector{Float64}}(undef, nsteps + 1)
    zs = Vector{Vector{Float64}}(undef, nsteps + 1)
    dzs = Vector{Vector{Float64}}(undef, nsteps + 1)
    z = vcat(copy(spec.q0), copy(spec.p0))
    zs[1] = copy(z)
    qs[1] = copy(spec.q0)
    ps[1] = copy(spec.p0)
    for k in 1:nsteps
        tk = ts[k]
        k1 = rhs(tk, z)
        dzs[k] = k1
        k2 = rhs(tk + 0.5h, z .+ 0.5h .* k1)
        k3 = rhs(tk + 0.5h, z .+ 0.5h .* k2)
        k4 = rhs(tk + h, z .+ h .* k3)
        z = z .+ (h / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        zs[k + 1] = copy(z)
        qs[k + 1] = z[1:D]
        ps[k + 1] = z[(D + 1):(2D)]
    end
    dzs[nsteps + 1] = rhs(ts[end], zs[end])

    # Cubic Hermite continuous extension between macro steps
    n_sub = max(nplot, 2)
    n_fine = nsteps * (n_sub - 1) + 1
    ts_fine = Vector{Float64}(undef, n_fine)
    qs_fine = Vector{Vector{Float64}}(undef, n_fine)
    ps_fine = Vector{Vector{Float64}}(undef, n_fine)
    ts_fine[1] = ts[1]
    qs_fine[1] = copy(qs[1])
    ps_fine[1] = copy(ps[1])
    idx = 1
    for k in 1:nsteps
        z0 = zs[k]
        z1 = zs[k + 1]
        d0 = dzs[k]
        d1 = dzs[k + 1]
        t0 = ts[k]
        for j in 2:n_sub
            τ = (j - 1) / (n_sub - 1)
            τ2 = τ * τ
            τ3 = τ2 * τ
            h00 = 2τ3 - 3τ2 + 1.0
            h10 = τ3 - 2τ2 + τ
            h01 = -2τ3 + 3τ2
            h11 = τ3 - τ2
            zf = h00 .* z0 .+ (h * h10) .* d0 .+ h01 .* z1 .+ (h * h11) .* d1
            idx += 1
            ts_fine[idx] = t0 + τ * h
            qs_fine[idx] = zf[1:D]
            ps_fine[idx] = zf[(D + 1):(2D)]
        end
    end
    return (; ts, qs, ps, ts_fine, qs_fine, ps_fine)
end

function rk4_step_map(spec::ODEProblemSpec, h::Float64)
    D = spec.D
    H_fn = spec.hamiltonian
    function rhs(t, z)
        g = ForwardDiff.gradient(zz -> H_fn(t, view(zz, 1:D), view(zz, (D + 1):(2D))), z)
        return vcat(g[(D + 1):(2D)], -g[1:D])
    end
    return function (z::AbstractVector{Float64})
        k1 = rhs(0.0, z)
        k2 = rhs(0.5h, z .+ 0.5h .* k1)
        k3 = rhs(0.5h, z .+ 0.5h .* k2)
        k4 = rhs(h, z .+ h .* k3)
        return z .+ (h / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
    end
end

# ---- 7. Allocation & wall-clock performance measurement ----------------------

const _PERF_SINK = Ref{Any}(nothing)

function _measure_residual_bytes(b, x, s, params, int; n::Int = 10)
    residual!(b, x, s, params, int)
    return (@allocated for _ in 1:n
        residual!(b, x, s, params, int)
    end) ÷ n
end

"""
    measure_step_performance(spec, method_builder, h; nsteps = 10, nrepeats = 5, solver_kwargs = (;))

Measure warm wall-clock time and heap allocations of `integrate` on one prebuilt
`GeometricIntegrator`, divided by `nsteps`. The figures exclude the construction of the
integrator and include the cost of one run (solution storage, run setup), so figures
compare per step only at equal `nsteps`.
- Pins `BLAS.set_num_threads(1)` for reproducible dense linear-algebra timings.
- Warms up the integrator and `residual!` kernel before taking measurements.
- Records:
  - `median_ms_per_step`, `min_ms_per_step` (over `nrepeats` full `nsteps`-step runs),
  - `min_bytes_per_step` (minimum `@allocated` over `nrepeats` divided by `nsteps`),
  - `residual_bytes` (minimum `@allocated` of one `residual!` call on the warm cache),
  - `iters_last` (Newton iteration count on the last step, where available),
  - `retcode` (the first retcode other than `Success` of the timed runs, else `Success`;
    otherwise the timings include unconverged steps),
  - `n_failed`, `max_residual` (the largest number of failed steps and the largest residual
    of one timed run).
"""
function measure_step_performance(
        spec::ODEProblemSpec,
        method_builder,
        h::Float64;
        nsteps::Int = 10,
        nrepeats::Int = 5,
        solver_kwargs = (;)
)
    BLAS.set_num_threads(1)
    T = nsteps * h
    pr = spec.build_lode(spec.q0, spec.p0; timespan = (0.0, T), timestep = h)

    # Warm-up run (compiles integrate!, residual!, initial_guess!, etc.)
    meth = method_builder()
    int = GeometricIntegrator(pr, meth; solver_kwargs...)
    _PERF_SINK[] = integrate(int)

    times_ms = Vector{Float64}(undef, nrepeats)
    bytes_run = Vector{Int}(undef, nrepeats)
    outcomes = Any[]
    for r in 1:nrepeats
        GC.gc()
        t_el = @elapsed begin
            b_al = @allocated begin
                _PERF_SINK[] = integrate(int)
            end
            bytes_run[r] = b_al
        end
        times_ms[r] = 1e3 * t_el / nsteps
        push!(outcomes, solver_outcome(_PERF_SINK[]))
    end
    worst = worst_outcome(outcomes)

    # Isolated `residual!` allocation check
    res_bytes = -1
    iters_last = -1
    try
        last_iters = Ref{Int}(-1)
        integrate(int; callback = (run, n, st) -> begin
            if hasproperty(st, :iterations)
                last_iters[] = Int(st.iterations)
            end
        end)
        iters_last = last_iters[]
        if !(meth isa FreeKnotSpline)
            sol = GeometricSolution(pr)
            solstep = solutionstep(int, sol[0])
            reset!(solstep, timesteps(sol)[1])
            s = current(solstep)
            params = GeometricIntegratorsBase.parameters(pr)
            x_sol = copy(nlsolution(int))
            b_buf = similar(x_sol)
            res_bytes = _measure_residual_bytes(b_buf, x_sol, s, params, int)
        end
    catch
        res_bytes = -1
    end

    return (;
        nsteps = nsteps,
        nrepeats = nrepeats,
        median_ms_per_step = median(times_ms),
        min_ms_per_step = minimum(times_ms),
        min_bytes_per_step = minimum(bytes_run) / nsteps,
        residual_bytes = res_bytes,
        iters_last = iters_last,
        retcode = worst.retcode,
        n_failed = worst.n_failed,
        max_residual = worst.max_residual
    )
end

# ---- 8. Residuals of the curve of one step, coordinate errors and evaluations ----

# The nodes and weights of the Gauss rule on [0, 1] with `order` nodes. Each rule is computed once and
# stored, because 79 nodes take about 0.1 s. QuadratureRules computes in `BigFloat`, so the weights
# depend on its precision. The caller must not change the arrays.
const GAUSS_RULES = Base.Lockable(Dict{NTuple{2, Int}, NTuple{2, Vector{Float64}}}())

function gauss_rule(order::Int)
    @lock GAUSS_RULES get!(GAUSS_RULES[], (order, precision(BigFloat))) do
        rule = QuadratureRules.GaussLegendreQuadrature(Float64, order)
        (QuadratureRules.nodes(rule), QuadratureRules.weights(rule))
    end
end

"""
    composite_rule(breaks, panels, order) -> (; τ, w, lengths)

A Gauss rule with `order` nodes on each interval between `panels + 1` equidistant points of [0, 1]
and the points `breaks`, at which the integrand may have a kink. A break that is `NaN`, outside
(0, 1), or at most 1e-9 after another point or before the end is skipped. `order` is at most 90,
because above it the Gauss weights of QuadratureRules lose their accuracy.
"""
function composite_rule(breaks, panels::Int, order::Int)
    panels >= 1 && 1 <= order <= 90 || throw(ArgumentError(
        "a composite rule needs at least 1 panel and 1 to 90 nodes, got $panels and $order"))
    c, b = gauss_rule(order)
    edges = [0.0]
    for x in sort!(vcat(collect(1:(panels - 1)) ./ panels, Float64.(collect(breaks))))
        edges[end] + 1e-9 < x < 1 - 1e-9 && push!(edges, x)
    end
    lengths = diff(push!(edges, 1.0))
    τ = reduce(vcat, [edges[k] .+ lengths[k] .* c for k in eachindex(lengths)])
    w = reduce(vcat, [l .* b for l in lengths])
    return (; τ, w, lengths)
end

"""
    fine_rule(T = Float64; breaks = (), panels = 8, order = 8) -> (; τ, w, primitive)

The [`composite_rule`](@ref) with `order` nodes on each interval, 64 nodes with the defaults.
`primitive * f.(τ)` holds the integrals of `f` from 0 to each node.
"""
function fine_rule(::Type{T} = Float64; breaks = (), panels::Int = 8,
        order::Int = 8) where {T <: AbstractFloat}
    (; τ, w, lengths) = composite_rule(breaks, panels, order)
    unit = composite_rule((), 1, order)
    c, b = big.(unit.τ), unit.w
    # the integrals of the Lagrange polynomials of the nodes c from 0 to each node, in `BigFloat`,
    # because the matrix of the powers is too ill-conditioned for `Float64` at a high order
    inner = Matrix{Float64}([c[i]^j / j for i in 1:order, j in 1:order] /
                            [c[i]^(j - 1) for i in 1:order, j in 1:order])
    primitive = zeros(length(τ), length(τ))
    for k in eachindex(lengths)
        at = ((k - 1) * order + 1):(k * order)
        primitive[at, at] = lengths[k] .* inner
        primitive[(k * order + 1):end, at] .= transpose(lengths[k] .* b)
    end
    return (; τ = T.(τ), w = T.(w), primitive = T.(primitive))
end

"""
    dual_residual(problem, t, h, Q, V; rule = fine_rule(eltype(Q))) -> (; dual, relative)

The residual of the Euler–Lagrange equation of a `LODEProblem` along one curve q(t + τh), given by
the D × M matrices of its values `Q` and its velocities `V` = dq/dt at the nodes of `rule`, a
[`fine_rule`](@ref).

- `dual` is the largest value of ∫ (∂L/∂q̇ ⋅ δq̇ + ∂L/∂q ⋅ δq) dt over the variations δq that vanish at
  both ends of the step and have ∫ |δq̇|² dt = 1. It is the L² norm in time of
  ∂L/∂q̇ - ∫ ∂L/∂q dt minus its mean.
- `relative` is `dual` over the L² norm in time of ∂L/∂q̇ and ∫ ∂L/∂q dt together.

Both are `NaN` for a curve on which the residual is not finite.

It is no error bound in general. It bounds the distance to an exact curve only for a regular
Lagrangian, a step so short that the second variation of the action is positive near the curve, and
a residual that is small against that positive constant.
"""
function dual_residual(
        problem, t::Real, h::Real, Q::AbstractMatrix{T}, V::AbstractMatrix{T};
        rule = fine_rule(T)) where {T <: AbstractFloat}
    D, M = size(Q)
    size(V) == (D, M) && M == length(rule.τ) || throw(DimensionMismatch(
        "Q and V need $(length(rule.τ)) columns and one size, got $(size(Q)) and $(size(V))"))
    fs = GeometricIntegratorsBase.functions(problem)
    params = GeometricIntegratorsBase.parameters(problem)
    P, F = zeros(T, D, M), zeros(T, D, M)
    for j in 1:M
        tj = T(t) + rule.τ[j] * T(h)
        fs.ϑ(view(P, :, j), tj, view(Q, :, j), view(V, :, j), params)
        fs.f(view(F, :, j), tj, view(Q, :, j), view(V, :, j), params)
    end
    I = T(h) .* (F * transpose(rule.primitive))
    root = sqrt.(rule.w)
    W = P .- I
    W .-= W * rule.w
    W .*= transpose(root)
    all(isfinite, W) || return (; dual = T(NaN), relative = T(NaN))
    size_W = norm(W)
    whole = hypot(norm(P .* transpose(root)), norm(I .* transpose(root)))
    return (; dual = sqrt(abs(T(h))) * size_W,
        relative = iszero(whole) ? zero(T) : size_W / whole)
end

"""
    coordinate_errors(q_num, q_ref, amplitude = coordinate_amplitudes(q_ref))

The largest error of each coordinate over the states, divided by its amplitude. A coordinate with
the amplitude 0 gives `NaN`, and one with a number that is not finite in `q_num` gives `Inf`. The
reference must be finite, and the amplitudes finite and not negative.
"""
function coordinate_errors(q_num::AbstractVector{<:AbstractVector{<:Real}},
        q_ref::AbstractVector{<:AbstractVector{<:Real}},
        amplitude::AbstractVector{<:Real} = coordinate_amplitudes(q_ref))
    length(q_num) == length(q_ref) || throw(DimensionMismatch(
        "$(length(q_num)) states against $(length(q_ref)) of the reference"))
    isempty(q_ref) && throw(ArgumentError("an error needs at least 1 state"))
    all(q -> length(q) == length(amplitude), Iterators.flatten((q_num, q_ref))) ||
        throw(DimensionMismatch("a state has not the $(length(amplitude)) coordinates of the " *
                                "amplitudes"))
    all(q -> all(isfinite, q), q_ref) ||
        throw(ArgumentError("the reference holds a number that is not finite"))
    all(a -> isfinite(a) && a >= 0, amplitude) ||
        throw(ArgumentError("an amplitude is negative or not finite: $amplitude"))
    return map(eachindex(amplitude)) do k
        iszero(amplitude[k]) && return NaN
        e = maximum(abs(Float64(a[k]) - Float64(b[k])) for (a, b) in zip(q_num, q_ref))
        isfinite(e) ? e / Float64(amplitude[k]) : Inf
    end
end

"""Half the range of each coordinate over the states `qs`."""
function coordinate_amplitudes(qs::AbstractVector{<:AbstractVector{<:Real}})
    isempty(qs) && throw(ArgumentError("an amplitude needs at least 1 state"))
    return map(eachindex(first(qs))) do k
        low, high = extrema(q -> Float64(q[k]), qs)
        (high - low) / 2
    end
end

"""
    EvaluationCounter

`values` counts the calls of the force ∂L/∂q, and `partials` the directional derivatives that these
calls carry in `ForwardDiff.Dual` numbers. The second number depends on the chunk size of
ForwardDiff, so it is a count of work and no property of a method.
"""
mutable struct EvaluationCounter
    values::Int
    partials::Int
end

# GeometricEquations takes a force only when it is a `Function`.
struct CountedForce{F} <: Function
    f::F
    counter::EvaluationCounter
end

dual_width(::Type) = 0
dual_width(::Type{<:ForwardDiff.Dual{T, V, N}}) where {T, V, N} = N

function (c::CountedForce)(f, t, q, v, params)
    c.counter.values += 1
    c.counter.partials += max(dual_width(eltype(q)), dual_width(eltype(v)))
    return c.f(f, t, q, v, params)
end

"""
    counted_problem(problem::LODEProblem) -> (problem, counter)

The same problem with a force that counts its calls in an [`EvaluationCounter`](@ref). In a run of
`ode_features.jl` with `diagnostics = true` this counter also holds the calls of the diagnostics;
the records of the steps hold those of the steps alone.
"""
function counted_problem(problem::LODEProblem)
    e, counter = GeometricIntegratorsBase.equation(problem), EvaluationCounter(0, 0)
    counted = LODEProblem(
        e.ϑ, CountedForce(e.f, counter), e.g, e.ω, e.lagrangian, problem.timespan,
        problem.timestep, problem.ics; v̄ = e.v̄, f̄ = CountedForce(e.f̄, counter),
        invariants = e.invariants, parameters = problem.parameters, periodicity = e.periodicity)
    return counted, counter
end

# ---- 9. Self-checks and failing negative controls ----------------------------

function run_ode_diagnostics_selfchecks()
    catalog, _ = build_ode_problem_catalog()
    @testset "ODE Benchmark Diagnostics & Negative Controls" begin
        # 1. Energy oscillation vs drift
        t = collect(0.0:0.1:100.0)
        E_osc = 1.0 .+ 1e-4 .* sin.(t)
        ed_osc = energy_oscillation_and_drift(t, E_osc)
        @test ed_osc.osc_amplitude ≈ 1e-4 atol = 2e-5
        @test abs(ed_osc.drift_slope) < 1e-6
        # Negative control: linear secular drift
        E_drift = 1.0 .+ 1e-3 .* t
        ed_drift = energy_oscillation_and_drift(t, E_drift)
        @test ed_drift.drift_slope ≈ 1e-3 rtol = 1e-10
        @test ed_drift.osc_amplitude < 1e-12

        # 2. Exact Kepler oracle vs VPRKGauss(8) & Kepler invariants
        kep = catalog[:kepler_e07]
        ts_k = collect(0.0:0.1:2.0)
        ref_k = compute_reference(kep, ts_k; check_refinement = true)
        @test ref_k.refinement_diff < 1e-13
        kd = kepler_diagnostics(ts_k, ref_k.qs, ref_k.ps)
        @test kd.max_Lz_err < 1e-14
        @test kd.max_e_err < 1e-14
        @test kd.max_precession < 1e-13
        # Negative control: perturbed momentum breaks Lz and precession
        ps_bad = [p .+ [0.05, 0.0] for p in ref_k.ps]
        kd_bad = kepler_diagnostics(ts_k, ref_k.qs, ps_bad)
        @test kd_bad.max_Lz_err > 1e-2

        # 3. Periodic Toda Lax-pair invariants (passing vs perturbed negative control)
        toda4 = catalog[:toda_lattice_4]
        pr_t = toda4.build_lode(toda4.q0, toda4.p0; timespan = (0.0, 4.0), timestep = 0.05)
        sol_t = integrate(pr_t, VPRKGauss(4))
        _, qt, pt = _extract_qp(sol_t)
        ld = toda_lax_drift(qt, pt; α = 0.64)
        @test ld.max_invariants_err < 1e-12
        # Negative control: break Toda integrability by shifting q[1]
        qt_bad = copy(qt)
        qt_bad[end] = qt[end] .+ [0.2, 0.0, 0.0, 0.0]
        ld_bad = toda_lax_drift(qt_bad, pt; α = 0.64)
        @test ld_bad.max_invariants_err > 1e-2

        # 4. Symplecticity & time-reversibility: VPRKGauss(2) passes, RK4 fails
        ho = catalog[:harmonic_oscillator]
        step_vp = canonical_step_map(ho, () -> VPRKGauss(2), 0.5)
        s_vp = symplecticity_defect(step_vp, ho.q0, ho.p0)
        @test s_vp.defect < 1e-10
        @test s_vp.det_err < 1e-10
        legs_vp = Any[]
        rev_vp = time_reversibility_defect(
            ho, () -> VPRKGauss(2), 0.5; nsteps = 4, outcomes = legs_vp)
        @test rev_vp < 1e-13
        @test worst_outcome(legs_vp).n_unconverged == 0
        @test worst_outcome(legs_vp).retcode == "Success"

        # Negative control: a solve capped at one Newton iteration is counted as unconverged,
        # in the two legs of the reversibility audit and in each run of the step map
        pp = catalog[:perturbed_pendulum]
        solves_cap = Any[]
        capped = (solver_kwargs = (max_iterations = 1,), outcomes = solves_cap)
        time_reversibility_defect(pp, () -> VPRKGauss(2), 0.5; nsteps = 4, capped...)
        @test worst_outcome(solves_cap).n_unconverged == 2
        @test worst_outcome(solves_cap).retcode == "MaxIters"
        @test worst_outcome(solves_cap).n_failed == 4
        canonical_step_map(pp, () -> VPRKGauss(2), 0.5; capped...)(vcat(pp.q0, pp.p0))
        @test worst_outcome(solves_cap).n_unconverged == 3

        # Negative control: RK4 on nonlinear PerturbedPendulum is NOT symplectic (h=1.0 -> O(h^5))
        step_rk4 = rk4_step_map(pp, 1.0)
        s_rk4 = symplecticity_defect(step_rk4, pp.q0, pp.p0)
        @test s_rk4.defect > 1e-4

        # 5. Jacobian rank audit detects #195 rank deficiency on ShallowNet(ReLU^3, S=4)
        relu3(x) = max(zero(x), x)^3
        b_r3 = ShallowNetBasis{Float64}(relu3, 4)
        rk_sn = jacobian_rank_audit(
            ho, () -> ShallowNet(b_r3, GaussLegendreQuadrature(4)), 0.5;
            solver_kwargs = (regularization_factor = 1e-5,))
        @test rk_sn.n_unknowns == 13
        @test rk_sn.rank <= 6
        @test rk_sn.nullity >= 7
        @test rk_sn.gap_orders > 8.0

        # 6. Performance helper runs cleanly and measures residual_bytes
        perf_vp = measure_step_performance(
            ho, () -> VPRKGauss(2), 0.5; nsteps = 4, nrepeats = 3)
        @test perf_vp.median_ms_per_step > 0.0
        @test perf_vp.residual_bytes >= 0
        @test perf_vp.retcode == "Success"
        @test perf_vp.n_failed == 0
        perf_cap = measure_step_performance(pp, () -> VPRKGauss(2), 0.5; nsteps = 4,
            nrepeats = 1, solver_kwargs = (max_iterations = 1,))
        @test perf_cap.retcode == "MaxIters"
        @test perf_cap.n_failed == 4
        @test perf_cap.max_residual > perf_vp.max_residual

        # 7. A row expected `:failed` matches only its expected error; negative controls: another
        # error, and a stale marking on a row that ends `:ok`
        failed_row(status, err_msg) = (; status, expected_status = :failed,
            expected_error = "the reduced action has no minimum in z", err_msg)
        msg_expected = "FreeKnotSpline: the reduced action has no minimum in z at t = 0.0."
        msg_other = "MethodError: no method matching"
        @test isempty(ode_unexpected([failed_row(:failed, msg_expected)]))
        @test length(ode_unexpected([failed_row(:failed, msg_other)])) == 1
        @test length(ode_unexpected([failed_row(:ok, "")])) == 1

        # 8. The solver outcome in a record and in its row of the summary: a free run, and as
        # negative control a run whose steps all stop at one Newton iteration
        mktempdir() do dir
            run_case(stem; kwargs...) = run_ode_case(pp, stem, :vprk, "VPRKGauss(2)",
                () -> VPRKGauss(2); T = 5.0, h = 0.5, runs_dir = dir, kwargs...)
            free = run_case("free")
            cap = run_case("capped"; solver_kwargs = (max_iterations = 1,),
                expected_status = :unconverged)
            threw = run_case("threw"; solver_kwargs = (no_such_option = 1,),
                expected_status = :failed)
            rk4 = run_control_case(pp, "rk4", :rk4; T = 5.0, h = 0.5, runs_dir = dir)
            pred = run_control_case(
                pp, "pred", :predictor_im10; T = 5.0, h = 0.5, runs_dir = dir)
            # a residual that is not a number, and a record without the outcome fields
            no_number = merge(cap, (; max_residual = NaN))
            bare = NamedTuple(k => v
            for (k, v) in pairs(free)
            if k ∉ (:n_failed, :n_solves, :max_residual, :refinement_diff))

            path = write_summary_markdown(joinpath(dir, "summary.md"), "Self-check",
                Any[free, cap, threw, rk4, pred, no_number, bare])
            table = [strip.(split(l, "|")[2:(end - 1)])
                     for l in readlines(path) if startswith(l, "|")]
            column(name) = [row[findfirst(==(name), table[1])] for row in table[3:end]]
            @test column("Failed solves") ==
                  ["0/10", "10/10", "—", "—", "0/100", "10/10", "—"]
            @test column("Retcode")[[1, 2, 4, 5]] ==
                  ["Success", "MaxIters", "ok", "Success"]
            @test column("Max residual") ==
                  [_fmt_e(free.max_residual), _fmt_e(cap.max_residual), "—", "—",
                _fmt_e(pred.max_residual), "NaN", "—"]
            @test column("Ref. diff") ==
                  [fill(_fmt_e(free.refinement_diff), 6); "—"]
            @test cap.max_residual > 1e3 * free.max_residual
            @test all(r -> r.refinement_diff < 1e-11, (free, cap, threw, rk4, pred))
            @test (cap.status, threw.status, rk4.status, pred.status) ==
                  (:unconverged, :failed, :ok, :ok)
            @test threw.retcode != "Success"

            # Negative control: a predictor whose own step solves fail
            pred_fails = run_control_case(
                pp, "pred-fails", :predictor_im10; T = 300.0, h = 100.0, runs_dir = dir)
            @test pred_fails.status == :unconverged
            @test pred_fails.retcode == "MaxIters"
            @test 0 < pred_fails.n_failed <= pred_fails.n_solves == 30
            @test isfinite(pred_fails.max_phase_err)

            # Singleton grids (`nsteps == 0`) on an exact-solution problem skip the reference
            # refinement check instead of indexing `ts[2]`
            rk4_zero = run_control_case(
                ho, "rk4-zero", :rk4; T = 0.0, h = 0.5, runs_dir = dir)
            rk4_short = run_control_case(
                ho, "rk4-short", :rk4; T = 0.2, h = 0.5, runs_dir = dir)
            ode_zero = run_ode_case(
                ho, "ode-zero", :vprk, "VPRKGauss(2)", () -> VPRKGauss(2);
                T = 0.0, h = 0.5, runs_dir = dir, expected_status = :failed)
            @test (rk4_zero.status, rk4_short.status) == (:ok, :ok)
            @test (rk4_zero.n_solves, rk4_short.n_solves, ode_zero.n_solves) == (0, 0, 0)
            @test (rk4_zero.refinement_diff, rk4_short.refinement_diff,
                ode_zero.refinement_diff) == (0.0, 0.0, 0.0)
            @test ode_zero.status == :failed
            @test isfile(joinpath(dir, "ode-zero.jld2"))

            # An empty selection of problems runs nothing, and the summary of the long-time runs
            # is written with these runs only
            study(; kwargs...) = run_study_structure(; runs_dir = dir, results_dir = dir,
                problems_subset = Symbol[], kwargs...)
            longtime_summary = joinpath(dir, "summary_longtime.md")
            @test isempty(study(; longtime = false).struct_rows)
            @test !isfile(longtime_summary)
            @test isempty(study().longtime_recs)
            @test isfile(longtime_summary)
            @test isempty(run_study_convergence(; runs_dir = dir, results_dir = dir,
                problems_subset = Symbol[]))
        end

        # 9. The outcome of several runs: the first failed return code and the largest counts
        three = [(; retcode, n_failed, max_residual)
                 for (retcode, n_failed, max_residual) in (
            ("Success", 0, 1e-15), ("Stalled", 2, 1e-3), ("MaxIters", 5, 1e-6))]
        @test worst_outcome(three) ==
              (; retcode = "Stalled", n_unconverged = 2, n_failed = 5, max_residual = 1e-3)
        @test isequal(worst_outcome([]),
            (; retcode = "Success", n_unconverged = 0,
                n_failed = -1, max_residual = NaN))
        # A row whose status round-off decides may end `:ok` or `:unconverged` and no other way;
        # negative control: any other row keeps its one expected status
        n_unexpected(status, expected_status) = length(ode_unexpected([(;
            status, expected_status, err_msg = "")]))
        @test n_unexpected(:ok, :ok_or_unconverged) == 0
        @test n_unexpected(:unconverged, :ok_or_unconverged) == 0
        @test n_unexpected(:failed, :ok_or_unconverged) == 1
        @test n_unexpected(:diverged, :ok_or_unconverged) == 1
        @test n_unexpected(:ok, :unconverged) == 1

        # 10. The status of a structure row, and the labels of the `VISE` rows
        @test structure_status(String[], 0) == :ok
        @test structure_status(String[], 1) == :unconverged
        @test structure_status(["rank: SingularException(1)"], 0) == :failed
        @test structure_status(["rank: SingularException(1)"], 1) == :failed
        @test occursin("start near the exact", vise_label(:harmonic_oscillator, "VISE"))
        @test vise_label(:morse_oscillator, "VISE") == "VISE"

        # 11. The `ShallowNetAD ReLU³ (S=4)` and `ShallowNetADRev ReLU³ (S=4)` rows on Kepler's
        # problem whose status round-off decides (#208) are marked so; negative control: every other
        # row of the three runs keeps one expected status. The studies run on a few problems only,
        # each into an empty directory
        round_off(rows) = [r.stem for r in rows if r.expected_status == :ok_or_unconverged]
        mktempdir() do dir
            rows = run_study_core(; runs_dir = dir, results_dir = dir,
                problems_subset = [:kepler_e09, :kepler_e07, :henon_heiles_chaotic])
            @test round_off(rows) ==
                  ["core-kepler_e09-snad-relu3-s4", "core-kepler_e09-snadrev-relu3-s4"]
            @test [r.expected_reason for r in rows if occursin(r"snad(rev)?-relu3", r.stem)] ==
                  ["#208", "#208", "", "", "", ""]
        end
        mktempdir() do dir
            rows = run_study_convergence(; runs_dir = dir, results_dir = dir,
                problems_subset = [:kepler_e07])
            @test round_off(rows) == ["conv-kepler_e07-snadrev-relu3-h0p025"]
            ladder = filter(r -> occursin("snadrev-relu3", r.stem), rows)
            @test [r.h for r in ladder] == [0.025, 0.05, 0.1, 0.2, 0.4]
            @test [r.expected_status for r in ladder] ==
                  [:ok_or_unconverged, :ok, :ok, :unconverged, :unconverged]
            @test [r.expected_reason for r in ladder] == ["#208", "", "", "#208", "#208"]
        end
        mktempdir() do dir
            rows = run_study_structure(; runs_dir = dir, results_dir = dir,
                problems_subset = [:kepler_e07], longtime = false).struct_rows
            @test round_off(rows) == ["struct-kepler_e07-snadrev-relu3"]
            table = readlines(joinpath(dir, "summary_structure.md"))
            line = only(filter(contains("| ShallowNetADRev ReLU³ (S=4) |"), table))
            @test !occursin("(exp:", line)
        end
    end
end
