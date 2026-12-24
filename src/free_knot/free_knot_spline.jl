@doc raw"""
    FreeKnotSpline(S; quadrature = QuadratureRules.GaussLegendreQuadrature(4),
        descent_iterations = 100, newton_iterations = 50)

Variational integrator on a cubic spline with `S` free interior knots per step.

On a step ``[t_n, t_n + h]``, with ``t \in [0, 1]`` the scaled time, every degree of freedom
``d`` is

```math
q_d(t) = \sum_{j=0}^{3} a_{jd}\, t^j + \sum_{i=1}^{S} c_{id}\, (t - \tau_i)_+^3 ,
```

an explicit cubic plus `S` truncated cubics. The knots ``\tau_i`` are shared by all degrees of
freedom. The unknowns are ``(a, c, \tau, \tilde p)``, ``4D + SD + S + D`` of them, and the step
solves the discrete Euler–Lagrange system

```math
\nabla_\theta \bigl[ \tilde p \cdot q(1) - \bar p \cdot q(0) - A(\theta) \bigr] = 0 , \qquad
q(0) = \bar q ,
```

with ``\theta = (a, c, \tau)`` and the action ``A = h \int_0^1 L(t_n + h t, q, \dot q / h)\, dt``.
`quadrature` is applied to **each piece between consecutive knots**, so its nodes move with the
knots. On a piecewise cubic, that rule is smooth in ``\tau``; a rule on the whole step is not, and
its free knots fit the quadrature error instead of the dynamics. The residual is the exact
gradient of the discrete action, taken by ForwardDiff, so the motion of the nodes is included.

# The solve

Plain Newton on this system reaches the accurate stationary point from uniform knots only and
collapses from other seeds: the knots merge, move to the ends, or leave the step, all of which are
stationary too. Each step therefore runs four stages:

1. The cubic step (``S = 0``), by Newton from ``a_1 = h \bar v``. Its endpoint ``Q = q(1)`` is
   fixed for stages 2 and 3.
2. For given knots, the action with fixed endpoints ``q(0) = \bar q``, ``q(1) = Q`` is minimised
   over ``(a_1, a_2, c)`` by Newton. This is the reduced action ``f(\tau)``.
3. ``f`` is minimised over the knots, from uniform knots, by Newton with the absolute-eigenvalue
   Hessian and a step cap. A step is accepted on Armijo, or where the Hessian is positive
   definite, when it halves the gradient of ``f``: near the minimum the decrease of ``f`` is below
   its round-off. The knots are parametrised by their gaps,
   ``\tau_i = \sum_{j \le i} e^{\varphi_j} / \sum_{j \le S+1} e^{\varphi_j}``, so they stay ordered
   and inside ``(0, 1)``.
4. Newton on the full system from that point. This also frees ``q(1)``.

The Newton solves of stages 1, 2 and 4 are `GeometricSolvers.Newton` with the truncated SVD.
Each succeeds when the max norm of the residual is at most the tolerance of the step, or on the
step-size and rate tests of the default `GeometricSolvers.Options`, which can end it above that
tolerance. A solve that ends otherwise is accepted when its best iterate has a max-norm residual
of at most ``10^4`` times the tolerance.

For a short step the action with fixed endpoints is a minimum in the trajectory when `h > 0`
and a maximum when `h < 0`, so stage 3 minimises `sign(h) * A` towards the best spline and
cannot settle on a collapsed point, which lies level with the cubic. Where the reduced action is flat, the minimum lies on the boundary of the knot simplex
instead, and the descent drives a knot towards an end of the step or towards its neighbour.

A step that is too long for the problem lies outside the method's range. Where the potential
grows without bound, the action with fixed endpoints is unbounded below in the trajectory, and
stage 2 may find no minimum in ``(a_1, a_2, c)`` within reach of its start: the step then raises
"the reduced action has no minimum in z". With `S = 2`, the Morse oscillator ``D = a = m = 1``
from ``q = -0.65``, ``p = 0`` does so at ``h = 2``.

# Dropped knots

The step drops a knot that it does not determine. At the solution of stage 4, two conditions
together mark such a knot:

1. The Jacobian of the full system is singular to working precision: its smallest singular
   value is at most ``n \varepsilon \sigma_1``, the size of the rounding of ``J``, with ``n`` its
   order, ``\varepsilon`` the machine epsilon and ``\sigma_1`` its largest singular value.
2. A knot is degenerate: it lies within ``2^{-8}`` of an end of the step or of its neighbour, or
   outside the step, or its truncated cubic, whose largest value on the step is
   ``|c_{id}| (1 - \tau_i)^3``, is at most ``\varepsilon \max |a|`` in every degree of freedom,
   below the rounding of ``q``.

Near the end ``t = 1`` a truncated cubic vanishes on all but a sliver of the step, and near
``t = 0`` or its neighbour it coincides with the cubic or with the neighbour's truncated cubic. In
a step that the cubic solves exactly, such as that of a free particle, no knot carries a truncated
cubic.

The first condition alone does not mark such a knot. For a short step the Jacobian is singular to
working precision with live knots too: its smallest singular value falls like ``h^8``, from
``3 \cdot 10^{-11} \sigma_1`` at ``h = 0.5`` to ``2 \cdot 10^{-18} \sigma_1`` at ``h = 0.0625`` on
the harmonic oscillator with `S = 2`. The step keeps such knots. The gap
``2^{-8} \approx 3.9 \cdot 10^{-3}`` separates the two cases in the measured steps, with `S = 2`,
4 and 6 on the harmonic oscillator, the pendulum, the perturbed pendulum and the Morse
oscillator: a knot at an end of the step or merged with its neighbour had a gap of at most
``7.6 \cdot 10^{-4}``, and a live knot at ``h \ge 0.0625`` a gap of at least
``4 \cdot 10^{-2}``.

A step that drops a knot warns and solves stages 2 to 4 again with one knot fewer, from uniform
knots, down to the cubic step of stage 1, which has no knot. The result stored in the cache,
`nlsolution`, keeps the layout of `S` knots: each dropped knot is at ``\tau = 1`` with ``c = 0``,
whose truncated cubic vanishes on the step, so it is the same spline. The step raises an error if
a solve of stage 1, 2 or 4 does not converge.

# Requirements

The problem must be a Lagrangian problem whose Lagrangian `l(t, q, v, params)` accepts
`ForwardDiff.Dual` arguments. Of the problem's functions, the step evaluates `l` and the initial
guess `v̄` only. It does not evaluate `ϑ`, `f` or `ω`, so nothing checks them against `l`.

# Arguments

  - `S`: the number of free interior knots, at least 1.

# Keywords

  - `quadrature`: the rule applied on each piece. Gauss 4 integrates the action of a
    quadratic Lagrangian exactly on a piecewise cubic.
  - `descent_iterations`: the cap on stage 3.
  - `newton_iterations`: the cap on each Newton solve of stages 1, 2 and 4.

# The outcome of a step

A step returns the `GeometricSolvers.SolverStatus` of its worst inner solve, with the iterations
of all of them. A code that ends a run is worse than any other failure, a failure is worse than
`SUCCESS`, and within each the larger residual is worse. Each Newton solve of stages 1, 2 and 4
that returns an iterate counts, also in an attempt whose knot is then dropped. So a run ends with
another return code than `Success`, and throws under `on_failure = :error`, where an inner solve
was accepted above its tolerance without passing another stopping test.

The outcome states whether the inner solves met their stopping test. It states neither the accuracy
of the step nor that its knots are a minimum of the reduced action.

# Note

This is a research method. Each step allocates and runs nested ForwardDiff, so it is much slower
than the network integrators. The integrator does not use the framework's nonlinear solver: its
solver is `nothing`, and a GeometricSolvers method passed as the `solver` keyword of
`GeometricIntegrator` raises an `ArgumentError` at the construction.
"""
struct FreeKnotSpline{QT} <: LODEMethod
    S::Int
    quadrature::QT
    descent_iterations::Int
    newton_iterations::Int

    function FreeKnotSpline(S::Int;
            quadrature = QuadratureRules.GaussLegendreQuadrature(4),
            descent_iterations::Int = 100, newton_iterations::Int = 50)
        S ≥ 1 || throw(ArgumentError("FreeKnotSpline needs at least one knot, got S = $S."))
        new{typeof(quadrature)}(S, quadrature, descent_iterations, newton_iterations)
    end
end

nknots(method::FreeKnotSpline) = method.S

GeometricIntegratorsBase.isexplicit(::Union{FreeKnotSpline, Type{<:FreeKnotSpline}}) = false
GeometricIntegratorsBase.isimplicit(::Union{FreeKnotSpline, Type{<:FreeKnotSpline}}) = true

"""
    FreeKnotSplineCache{ST}

The unknowns of the last step, `x = (vec(a), vec(c), τ, p̃)`, with `a` of size `4 × D` and `c`
of size `S × D`.
"""
struct FreeKnotSplineCache{ST} <: IODEIntegratorCache{ST}
    x::Vector{ST}

    function FreeKnotSplineCache{ST}(D::Int, S::Int) where {ST}
        new{ST}(zeros(ST, 4D + S * D + S + D))
    end
end

GeometricIntegratorsBase.nlsolution(cache::FreeKnotSplineCache) = cache.x

# The step solves with its own `dense_newton`, so the integrator holds no solver. Its cache has an
# `nlsolution`, the unknowns of the last step, for which GeometricIntegratorsBase refuses
# `solver = nothing` on any other method. A solver passed by the caller would never run, so it is
# refused.
function GeometricIntegratorsBase.initsolver(
        ::Nothing, ::FreeKnotSpline, ::CacheDict, p; options...)
    nothing
end

function GeometricIntegratorsBase.initsolver(
        ::GeometricSolvers.NonlinearMethod, ::FreeKnotSpline, ::CacheDict, p; options...)
    throw(ArgumentError("FreeKnotSpline runs its own Newton solves and takes no solver; " *
                        "leave out the `solver` keyword."))
end

function GeometricIntegratorsBase.Cache{ST}(
        problem::AbstractProblemIODE, method::FreeKnotSpline; kwargs...) where {ST}
    FreeKnotSplineCache{ST}(length(vec(initial_conditions(problem).q)), nknots(method))
end

@inline function GeometricIntegratorsBase.CacheType(
        ST, ::AbstractProblemIODE, ::FreeKnotSpline)
    FreeKnotSplineCache{ST}
end

# ---- the ansatz -------------------------------------------------------------------------------

relu3(z) = max(zero(z), z)^3
drelu3(z) = 3 * max(zero(z), z)^2

# θ = (vec(a), vec(c), τ): a is 4 × D, c is S × D.
spline_a(θ, D) = reshape(view(θ, 1:(4D)), 4, D)
spline_c(θ, S, D) = reshape(view(θ, (4D + 1):(4D + S * D)), S, D)
spline_τ(θ, S, D) = view(θ, (4D + S * D + 1):(4D + S * D + S))

"q(t) of every degree of freedom, at the scaled time `t`."
function spline_q(θ, S, D, t)
    a, c, τ = spline_a(θ, D), spline_c(θ, S, D), spline_τ(θ, S, D)
    [a[1, d] + a[2, d] * t + a[3, d] * t^2 + a[4, d] * t^3 +
     sum(c[i, d] * relu3(t - τ[i]) for i in 1:S; init = zero(eltype(θ))) for d in 1:D]
end

"dq/dt of every degree of freedom, at the scaled time `t`."
function spline_dq(θ, S, D, t)
    a, c, τ = spline_a(θ, D), spline_c(θ, S, D), spline_τ(θ, S, D)
    [a[2, d] + 2a[3, d] * t + 3a[4, d] * t^2 +
     sum(c[i, d] * drelu3(t - τ[i]) for i in 1:S; init = zero(eltype(θ))) for d in 1:D]
end

"""
    spline_action(θ, S, D, ξ, β, l, t̄, h, params)

`h ∫₀¹ L(t̄ + h t, q, q̇/h) dt`, with the rule `(ξ, β)` on `[0, 1]` applied on every piece
between consecutive knots inside `(0, 1)`.
"""
function spline_action(θ, S, D, ξ, β, l, t̄, h, params)
    T = eltype(θ)
    edges = vcat(zero(T), sort!([τ for τ in spline_τ(θ, S, D) if 0 < τ < 1]), one(T))
    s = zero(T)
    for k in 1:(length(edges) - 1)
        lo, w = edges[k], edges[k + 1] - edges[k]
        for j in eachindex(ξ, β)
            t = lo + w * ξ[j]
            s += h * w * β[j] *
                 l(t̄ + h * t, spline_q(θ, S, D, t), spline_dq(θ, S, D, t) / h,
                     params)
        end
    end
    s
end

"""
    spline_residual(x, S, D, ξ, β, l, t̄, h, params, q̄, p̄)

The discrete Euler–Lagrange system of [`FreeKnotSpline`](@ref) at `x = (θ, p̃)`: the gradient
of `p̃ ⋅ q(1) − p̄ ⋅ q(0) − A(θ)` with respect to `θ`, then `q̄ − q(0)`.
"""
function spline_residual(x, S, D, ξ, β, l, t̄, h, params, q̄, p̄)
    n = length(x) - D
    p̃ = x[(n + 1):end]
    G(θ) = sum(p̃ .* spline_q(θ, S, D, one(eltype(θ)))) -
           sum(p̄ .* spline_q(θ, S, D, zero(eltype(θ)))) -
           spline_action(θ, S, D, ξ, β, l, t̄, h, params)
    θ = x[1:n]
    vcat(ForwardDiff.gradient!(similar(θ), G, θ), q̄ .- spline_q(θ, S, D, zero(eltype(θ))))
end

# ---- the reduced action with fixed endpoints -------------------------------------------------

"Knots from gaps: `τᵢ = Σ_{j≤i} e^{φⱼ} / Σ_{j≤S+1} e^{φⱼ}` with `φ_{S+1} = 0`."
function knots_from_gaps(φ)
    e = exp.(vcat(φ, zero(eltype(φ))))
    cumsum(e)[1:(end - 1)] ./ sum(e)
end

"""
    spline_theta(z, φ, S, D, q̄, Q)

`θ` from `z = (a₁, a₂, vec(c))` and the gaps `φ`, with `a₀ = q̄` and `a₃` chosen so that
`q(1) = Q`.
"""
function spline_theta(z, φ, S, D, q̄, Q)
    τ = knots_from_gaps(φ)
    a₁, a₂ = z[1:D], z[(D + 1):(2D)]
    c = reshape(z[(2D + 1):end], S, D)
    a₃ = [Q[d] - q̄[d] - a₁[d] - a₂[d] - sum(c[i, d] * (1 - τ[i])^3 for i in 1:S)
          for d in 1:D]
    T = promote_type(eltype(z), eltype(φ))
    a = permutedims(hcat(T.(q̄), a₁, a₂, a₃))
    vcat(vec(a), vec(c), τ)
end

"""
    dense_newton(F, x, tol, iterations, statuses = GeometricSolvers.SolverStatus{real(eltype(x))}[])

Newton on the square system `F = 0` from `x`, by `GeometricSolvers.Newton` with the truncated
SVD, so that a rank-deficient Jacobian takes the minimum-norm step. The solve succeeds when
`|F|∞ ≤ tol`, and also on the step-size and rate tests of the default `GeometricSolvers.Options`,
which can end it above `tol` once the iterate stops moving. Otherwise it ends after `iterations`
steps, or at an earlier stop such as a stall, on the iterate of the smallest `|F|₂` that it met.
The iterate of the solve is returned when the solve succeeds, or when its `|F|∞` is at most
`10⁴ tol`, the round-off floor of a step; `nothing` otherwise. A NaN or negative `tol` returns
`nothing`, and a negative `iterations` acts as `0`. A solve that returns its iterate appends its
`GeometricSolvers.SolverStatus` to `statuses`.
"""
function dense_newton(F, x, tol, iterations,
        statuses = GeometricSolvers.SolverStatus{real(eltype(x))}[])
    tol ≥ 0 || return nothing
    problem = GeometricSolvers.NonlinearProblem((r, y, p) -> copyto!(r, F(y)))
    method = GeometricSolvers.Newton(;
        linsolve = GeometricSolvers.SVDFactorization(), best = true)
    options = GeometricSolvers.Options(eltype(x); f_abstol = tol, f_reltol = 0,
        norm = GeometricSolvers.MaxNorm(), max_iterations = max(iterations, 0))
    y, status = GeometricSolvers.solve(problem, copy(x), method, nothing; options)
    status.code === GeometricSolvers.SUCCESS || maximum(abs, F(y)) ≤ 10_000 * tol ||
        return nothing
    push!(statuses, status)
    y
end

"""
    worst_status(T, statuses)

The status of a step from the `statuses` of its inner solves, as a
`GeometricSolvers.SolverStatus{T}`. It is that of the worst solve, with the iterations of all of
them. A code that ends a run (`SINGULAR` or `NONFINITE`) is worse than any other failure, a
failure is worse than `SUCCESS`, and within each the larger residual is worse.
"""
function worst_status(::Type{T}, statuses) where {T}
    worst = argmax(statuses) do s
        (GeometricIntegratorsBase.isfatal(s), s.code !== GeometricSolvers.SUCCESS, s.fnorm)
    end
    fields = map(fieldnames(typeof(worst))) do name
        name === :iterations ? sum(s -> s.iterations, statuses) : getfield(worst, name)
    end
    GeometricSolvers.SolverStatus{T}(fields...)
end

"""
    reduced_derivatives(A, z, φ)

The gradient and the Hessian of `f(φ) = min_z A(z, φ)` at `(z, φ)`, by the Schur complement of
the Hessian of `A` in `(z, φ)`. `z` need not be the exact minimiser: the gradient carries the
first-order correction for a residual `∇_z A`.
"""
function reduced_derivatives(A, z, φ)
    nz = length(z)
    y = vcat(z, φ)
    Ay(y) = A(y[1:nz], y[(nz + 1):end])
    g = ForwardDiff.gradient!(similar(y), Ay, y)
    H = ForwardDiff.hessian!(similar(y, length(y), length(y)), Ay, y)
    Hzz, Hzφ = H[1:nz, 1:nz], H[1:nz, (nz + 1):end]
    Hzz⁻¹Hzφ = Hzz \ Hzφ
    gr = g[(nz + 1):end] - Hzz⁻¹Hzφ' * g[1:nz]
    Hr = Symmetric(H[(nz + 1):end, (nz + 1):end] - Hzφ' * Hzz⁻¹Hzφ)
    gr, Hr
end

"""
    descend_knots(A, z, φ, iterations, newton_iterations, tol, statuses)

Minimise `f(φ) = min_z A(z, φ)` by Newton on `φ` with the reduced Hessian, made positive by the
absolute value of its eigenvalues, and a step cap of 1, for at most `iterations` steps. The inner
minimum is warm-started from the last `z`.

A trial step is accepted on either of two tests:

  - **Armijo on `f`**, while `f` resolves the decrease. It stops doing so near the minimum: `f`
    exceeds the action of the exact solution by about the squared error, so the gain of the
    knots over the cubic falls below the round-off of `f` once the step is accurate.
  - **The reduced gradient halves**, where the reduced Hessian is positive definite. The gradient
    comes from automatic differentiation and resolves the minimum where `f` does not.

The descent ends when neither test accepts a step of any length. Each inner solve that returns an
iterate appends its status to `statuses`, also where its trial step is then refused.
"""
function descend_knots(A, z, φ, iterations, newton_iterations, tol, statuses)
    inner(z, φ) = dense_newton(
        y -> ForwardDiff.gradient!(similar(y), w -> A(w, φ), y), z, tol, newton_iterations,
        statuses)
    z = inner(z, φ)
    z === nothing && return nothing
    fφ = A(z, φ)
    gr, Hr = reduced_derivatives(A, z, φ)
    for _ in 1:iterations
        λ, V = eigen(Hr)
        convex = minimum(λ) > 0
        d = -V * ((V' * gr) ./ max.(abs.(λ), sqrt(eps(eltype(λ))) * maximum(abs, λ)))
        s = min(one(eltype(d)), inv(maximum(abs, d)))
        accepted = false
        while s * maximum(abs, d) > eps(eltype(d))
            φtrial = φ + s * d
            ztrial = inner(z, φtrial)
            if ztrial !== nothing
                ftrial = A(ztrial, φtrial)
                grtrial, Hrtrial = reduced_derivatives(A, ztrial, φtrial)
                if ftrial < fφ + s * dot(gr, d) / 10_000 ||
                   (convex && norm(grtrial) < norm(gr) / 2)
                    z, φ, fφ, gr, Hr = ztrial, φtrial, ftrial, grtrial, Hrtrial
                    accepted = true
                    break
                end
            end
            s /= 2
        end
        accepted || break
    end
    z, φ
end

"""
    singular(J)

Whether the square matrix `J` is singular to working precision: its smallest singular value is
at most `n ε σ₁`, with `n` its order, `ε` the machine epsilon and `σ₁` its largest singular value.
The rounding of the `n`-term sums that form `J` perturbs it by about `n ε ‖J‖₂`, which moves each
singular value by as much (Weyl), so a smaller singular value is not resolved.
"""
function singular(J)
    σ = svdvals(J)
    σ[end] ≤ length(σ) * eps(eltype(σ)) * σ[1]
end

# The gap below which a knot counts as at an end of the step or merged with its neighbour. A
# degenerate knot had a gap of at most 7.6e-4 in the measured steps, a live knot at h ≥ 0.0625 a
# gap of at least 4e-2; the docstring of `FreeKnotSpline` names the steps.
const KNOT_GAP = 2.0^-8

"""
    degenerate(x, S, D)

Whether a knot of the unknowns `x` of a step with `S` knots is degenerate: within `KNOT_GAP` of
an end of the step or of its neighbour, outside the step, or with a truncated cubic whose largest
value on the step, `|c| (1 - τ)³`, is at most `ε max|a|` in every degree of freedom, below the
rounding of `q`.
"""
function degenerate(x, S, D)
    T = eltype(x)
    τ, c, a = spline_τ(x, S, D), spline_c(x, S, D), spline_a(x, D)
    minimum(diff(vcat(zero(T), sort(τ), one(T)))) ≤ T(KNOT_GAP) && return true
    any(1:S) do i
        maximum(abs, view(c, i, :)) * max(zero(T), 1 - τ[i])^3 ≤ eps(T) * maximum(abs, a)
    end
end

"""
    undetermined(F, x, S, D)

Whether the system `F = 0` does not determine a knot of its solution `x` with `S` knots: a knot
of `x` is [`degenerate`](@ref) and the Jacobian of `F` at `x` is [`singular`](@ref). The
Jacobian is formed only where a knot is degenerate.
"""
undetermined(F, x, S, D) = degenerate(x, S, D) && singular(ForwardDiff.jacobian(F, x))

"""
    knot_step(S, D, cubic, q̄, p̄, ξ, β, l, t̄, h, params, tol, m, statuses)

Stages 2 to 4 of a step with `S` knots, from the cubic step `cubic`. Returns the unknowns
`x = (vec(a), vec(c), τ, p̃)` of the full system, or `nothing` where the full system does not
determine a knot of `x` ([`undetermined`](@ref)): a knot that has reached an end of the step,
merged with its neighbour or left the step, or that carries no truncated cubic. The inner solves
append their statuses to `statuses`.
"""
function knot_step(S, D, cubic, q̄, p̄, ξ, β, l, t̄, h, params, tol, m, statuses)
    T = eltype(q̄)
    Q = spline_q(cubic[1:(4D)], 0, D, one(T))
    p̃ = cubic[(4D + 1):end]

    # 2. and 3. descent on the reduced action with q(1) = Q, from uniform knots.
    # For a negative step `h < 0`, `A = h ∫ L dt` has a negative-definite kinetic term and
    # the stationary point is a maximum rather than a minimum; multiplying by `sign(h)` makes
    # stage 3 minimise the positive-definite objective `|h| ∫ L dt`.
    A(z, φ) = sign(h) *
              spline_action(spline_theta(z, φ, S, D, q̄, Q), S, D, ξ, β, l, t̄, h, params)
    z₀ = vcat(cubic[2:4:(4D)], cubic[3:4:(4D)], zeros(T, S * D))
    descent = descend_knots(
        A, z₀, zeros(T, S), m.descent_iterations, m.newton_iterations, tol, statuses)
    descent === nothing &&
        error("FreeKnotSpline: the reduced action has no minimum in z at t = $t̄.")
    z, φ = descent

    # 4. Newton on the full system
    F(x) = spline_residual(x, S, D, ξ, β, l, t̄, h, params, q̄, p̄)
    x = dense_newton(
        F, vcat(spline_theta(z, φ, S, D, q̄, Q), p̃), tol, m.newton_iterations, statuses)
    x === nothing &&
        error("FreeKnotSpline: the full Newton solve did not converge at t = $t̄.")
    undetermined(F, x, S, D) ? nothing : x
end

# The unknowns of a step with `s` knots in the layout of `S ≥ s` knots: each missing knot at
# τ = 1 with c = 0, whose truncated cubic vanishes on the step, so the spline is the same.
function pad_knots(x, s, S, D)
    s == S && return x
    T = eltype(x)
    c = zeros(T, S, D)
    c[1:s, :] .= spline_c(x, s, D)
    vcat(x[1:(4D)], vec(c), spline_τ(x, s, D), ones(T, S - s), x[(end - D + 1):end])
end

# ---- one step -------------------------------------------------------------------------------

function GeometricIntegratorsBase.integrate_step!(
        sol, history, params, int::GeometricIntegrator{
            <:FreeKnotSpline, <:AbstractProblemIODE})
    local m = method(int)
    local S = nknots(m)
    local h = timestep(int)
    local t̄ = sol.t - h
    local q̄, p̄ = copy(vec(sol.q)), copy(vec(sol.p))
    local D = length(q̄)
    local T = eltype(q̄)
    local ξ = T.(QuadratureRules.nodes(m.quadrature))
    local β = T.(QuadratureRules.weights(m.quadrature))
    local l = equations(int).l
    local tol = 16 * eps(T) * (1 + maximum(abs, q̄) + maximum(abs, p̄))
    # the statuses of the inner solves of the step, those of an attempt that drops a knot included
    local statuses = GeometricSolvers.SolverStatus{real(T)}[]

    # 1. the cubic step, from the velocity guess of the problem
    v̄ = zeros(T, D)
    GeometricBase.initialguess(problem(int)).v(v̄, t̄, sol.q, sol.p, params)
    cubic = dense_newton(x -> spline_residual(x, 0, D, ξ, β, l, t̄, h, params, q̄, p̄),
        vcat(vec(permutedims(hcat(q̄, h .* v̄, zeros(T, D, 2)))), p̄), tol,
        m.newton_iterations, statuses)
    cubic === nothing && error("FreeKnotSpline: the cubic step did not converge at t = $t̄.")

    # 2. to 4. with S knots, and with one knot fewer each time the step does not determine a
    # knot, down to the cubic step
    s = S
    x = knot_step(s, D, cubic, q̄, p̄, ξ, β, l, t̄, h, params, tol, m, statuses)
    while x === nothing
        @warn "FreeKnotSpline: at t = $t̄ the $s-knot step does not determine a knot: a " *
              "knot is degenerate and the full system singular to working precision; it is " *
              "solved again with $(s - 1) knots."
        s -= 1
        x = s == 0 ? cubic :
            knot_step(s, D, cubic, q̄, p̄, ξ, β, l, t̄, h, params, tol, m, statuses)
    end

    copyto!(nlsolution(int), pad_knots(x, s, S, D))
    sol.q .= reshape(spline_q(x[1:(end - D)], s, D, one(T)), size(sol.q))
    sol.p .= reshape(x[(end - D + 1):end], size(sol.p))
    return worst_status(T, statuses)
end
