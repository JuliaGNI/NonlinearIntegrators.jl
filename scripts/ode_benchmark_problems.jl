# Benchmark problem registry, analytic/high-order symplectic reference oracles,
# and Hamiltonian/invariant evaluators for the NonlinearIntegrators.jl ODE benchmark.
#
# Covers all five problems from the NVI and VISE papers plus seven harder stress-test
# regimes (chaotic Hénon–Heiles, high-eccentricity Kepler e=0.7 & e=0.9, Double Pendulum,
# strongly anharmonic Morse oscillator, stiff spring pendulum, perturbed pendulum with a phase
# in time) and a 16-DOF Toda lattice scaling benchmark.

using GeometricEquations
using GeometricIntegrators
using GeometricProblems
using LinearAlgebra

# ---- Problem descriptor ------------------------------------------------------

struct ODEProblemSpec{FB, FH, FE}
    id::Symbol
    label::String
    category::Symbol          # :paper or :stress
    D::Int
    default_T::Float64
    default_h::Float64
    h_ladder::Vector{Float64}
    h_ref::Float64
    q0::Vector{Float64}
    p0::Vector{Float64}
    build_lode::FB            # (q0, p0; timespan, timestep) -> LODEProblem
    hamiltonian::FH           # (t, q, p) -> Float64
    exact_solution::FE        # nothing or (t_vec, q0, p0) -> (qs, ps)
    notes::String
end

# ---- Custom 1-DOF regular Pendulum LODEProblem (matches NVI paper & GeometricProblems.Pendulum) ----
# L(q, v) = (m l^2 / 2) v^2 - m g l cos(q)  =>  H(q, p) = p^2 / (2 m l^2) + m g l cos(q)
# Stable equilibrium at q = π; NVI paper IC q0 = acos(0.4), p0 = 0 oscillates around q = π.

function _pendulum_ϑ!(p, t, q, v, params)
    p[1] = params.m * params.l^2 * v[1]
    nothing
end

function _pendulum_f!(f, t, q, v, params)
    f[1] = params.m * params.l * params.g * sin(q[1])
    nothing
end

function _pendulum_g!(g, t, q, v, λ, params)
    g[1] = λ[1]
    nothing
end

function _pendulum_ω!(ω, t, q, v, params)
    ω[1, 1] = zero(eltype(ω))
    nothing
end

function _pendulum_v̄!(v, t, q, p, params)
    v[1] = p[1] / (params.m * params.l^2)
    nothing
end

function _pendulum_l(t, q, v, params)
    params.m * params.l^2 * v[1]^2 / 2 - params.m * params.g * params.l * cos(q[1])
end

function _pendulum_h(t, q, p, params)
    p[1]^2 / (2 * params.m * params.l^2) + params.m * params.g * params.l * cos(q[1])
end

function build_pendulum_lode(
        q0::AbstractVector{T} = [acos(0.4)],
        p0::AbstractVector{T} = [0.0];
        timespan = (0.0, 100.0),
        timestep = 0.5,
        parameters = (m = 1.0, l = 1.0, g = 1.0)
) where {T}
    LODEProblem(
        _pendulum_ϑ!,
        _pendulum_f!,
        _pendulum_g!,
        _pendulum_ω!,
        _pendulum_l,
        timespan,
        timestep,
        collect(T, q0),
        collect(T, p0);
        v̄ = _pendulum_v̄!,
        f̄ = _pendulum_f!,
        parameters = parameters,
        invariants = (h = _pendulum_h,)
    )
end

# ---- Custom 2-DOF Kepler LODEProblem (high-eccentricity perihelion stress test) ----
# L(q, v) = 1/2 (v1^2 + v2^2) + μ / sqrt(q1^2 + q2^2)
# H(q, p) = 1/2 (p1^2 + p2^2) - μ / sqrt(q1^2 + q2^2)

function _kepler_ϑ!(p, t, q, v, params)
    p[1] = v[1]
    p[2] = v[2]
    nothing
end

function _kepler_f!(f, t, q, v, params)
    r2 = q[1]^2 + q[2]^2
    r3 = r2 * sqrt(r2)
    c = -params.μ / r3
    f[1] = c * q[1]
    f[2] = c * q[2]
    nothing
end

function _kepler_g!(g, t, q, v, λ, params)
    g[1] = λ[1]
    g[2] = λ[2]
    nothing
end

function _kepler_ω!(ω, t, q, v, params)
    fill!(ω, zero(eltype(ω)))
    nothing
end

function _kepler_v̄!(v, t, q, p, params)
    v[1] = p[1]
    v[2] = p[2]
    nothing
end

function _kepler_l(t, q, v, params)
    (v[1]^2 + v[2]^2) / 2 + params.μ / sqrt(q[1]^2 + q[2]^2)
end

function _kepler_h(t, q, p, params)
    (p[1]^2 + p[2]^2) / 2 - params.μ / sqrt(q[1]^2 + q[2]^2)
end

function build_kepler_lode(
        q0::AbstractVector{T},
        p0::AbstractVector{T};
        timespan = (0.0, 20π),
        timestep = 0.05,
        parameters = (μ = 1.0,)
) where {T}
    LODEProblem(
        _kepler_ϑ!,
        _kepler_f!,
        _kepler_g!,
        _kepler_ω!,
        _kepler_l,
        timespan,
        timestep,
        collect(T, q0),
        collect(T, p0);
        v̄ = _kepler_v̄!,
        f̄ = _kepler_f!,
        parameters = parameters,
        invariants = (h = _kepler_h,)
    )
end

# ---- Stiff spring pendulum ---------------------------------------------------
# A mass m on a spring of the stiffness K and the rest length l, in the plane, with gravity along
# -q₂: L(q, v) = m |v|² / 2 - K (|q| - l)² / 2 - m g q₂. The spring oscillates with the frequency
# √(K / m), the pendulum with about √(g / l).

function _spring_pendulum_ϑ!(p, t, q, v, params)
    p[1] = params.m * v[1]
    p[2] = params.m * v[2]
    nothing
end

function _spring_pendulum_f!(f, t, q, v, params)
    r = hypot(q[1], q[2])
    pull = params.K * (r - params.l) / r
    f[1] = -pull * q[1]
    f[2] = -pull * q[2] - params.m * params.g
    nothing
end

function _spring_pendulum_g!(g, t, q, v, λ, params)
    g[1] = λ[1]
    g[2] = λ[2]
    nothing
end

function _spring_pendulum_ω!(ω, t, q, v, params)
    fill!(ω, zero(eltype(ω)))
    nothing
end

function _spring_pendulum_v̄!(v, t, q, p, params)
    v[1] = p[1] / params.m
    v[2] = p[2] / params.m
    nothing
end

function _spring_pendulum_potential(q, params)
    params.K * (hypot(q[1], q[2]) - params.l)^2 / 2 + params.m * params.g * q[2]
end

function _spring_pendulum_l(t, q, v, params)
    params.m * (v[1]^2 + v[2]^2) / 2 - _spring_pendulum_potential(q, params)
end

function _spring_pendulum_h(t, q, p, params)
    (p[1]^2 + p[2]^2) / (2 * params.m) + _spring_pendulum_potential(q, params)
end

const SPRING_PENDULUM_PARAMETERS = (m = 1.0, l = 1.0, g = 1.0, K = 1000.0)

function build_spring_pendulum_lode(
        q0::AbstractVector{T} = [1.05, 0.0],
        p0::AbstractVector{T} = [0.0, 0.0];
        timespan = (0.0, 6.0),
        timestep = 0.15,
        parameters = SPRING_PENDULUM_PARAMETERS
) where {T}
    LODEProblem(
        _spring_pendulum_ϑ!,
        _spring_pendulum_f!,
        _spring_pendulum_g!,
        _spring_pendulum_ω!,
        _spring_pendulum_l,
        timespan,
        timestep,
        collect(float(T), q0),
        collect(float(T), p0);
        v̄ = _spring_pendulum_v̄!,
        f̄ = _spring_pendulum_f!,
        parameters = map(float(T), parameters),
        invariants = (h = _spring_pendulum_h,)
    )
end

# ---- Perturbed pendulum with a phase that depends on time --------------------
# The perturbed pendulum of `GeometricProblems.PerturbedPendulum` with the phase φ(t) = φ₀ + Ω t:
# L(t, q, v) = v² / 2 + ω² cos(q) + A(t) q v + A(t)² q² / 2,
# H(t, q, p) = p² / 2 - ω² cos(q) - A(t) q p, with
# A(t) = ε (3 sin(2φ(t)) + 7 sin(3φ(t))) / 10. H depends on time, so it is not conserved.

function _phase_pendulum_A(t, params)
    φ = params.φ₀ + params.Ω * t
    params.ε * (3 * sin(2φ) + 7 * sin(3φ)) / 10
end

function _phase_pendulum_ϑ!(p, t, q, v, params)
    p[1] = v[1] + _phase_pendulum_A(t, params) * q[1]
    nothing
end

function _phase_pendulum_f!(f, t, q, v, params)
    A = _phase_pendulum_A(t, params)
    f[1] = -params.ω^2 * sin(q[1]) + A * v[1] + A^2 * q[1]
    nothing
end

function _phase_pendulum_g!(g, t, q, v, λ, params)
    g[1] = _phase_pendulum_A(t, params) * λ[1]
    nothing
end

function _phase_pendulum_ω!(ω, t, q, v, params)
    ω[1, 1] = zero(eltype(ω))
    nothing
end

function _phase_pendulum_v̄!(v, t, q, p, params)
    v[1] = p[1] - _phase_pendulum_A(t, params) * q[1]
    nothing
end

function _phase_pendulum_l(t, q, v, params)
    A = _phase_pendulum_A(t, params)
    v[1]^2 / 2 + params.ω^2 * cos(q[1]) + A * q[1] * v[1] + A^2 * q[1]^2 / 2
end

function _phase_pendulum_h(t, q, p, params)
    p[1]^2 / 2 - params.ω^2 * cos(q[1]) - _phase_pendulum_A(t, params) * q[1] * p[1]
end

const PHASE_PENDULUM_PARAMETERS = (ω = 0.5, ε = 0.5, φ₀ = π / 3, Ω = 1.0)

function build_phase_pendulum_lode(
        q0::AbstractVector{T} = [0.5],
        p0::AbstractVector{T} = [0.0];
        timespan = (0.0, 100.0),
        timestep = 0.5,
        parameters = PHASE_PENDULUM_PARAMETERS
) where {T}
    LODEProblem(
        _phase_pendulum_ϑ!,
        _phase_pendulum_f!,
        _phase_pendulum_g!,
        _phase_pendulum_ω!,
        _phase_pendulum_l,
        timespan,
        timestep,
        collect(float(T), q0),
        collect(float(T), p0);
        v̄ = _phase_pendulum_v̄!,
        f̄ = _phase_pendulum_f!,
        parameters = map(float(T), parameters)
    )
end

# ---- Exact solutions ---------------------------------------------------------

function exact_harmonic_oscillator(
        ts::AbstractVector{<:Real},
        q0::AbstractVector{<:Real},
        p0::AbstractVector{<:Real};
        m::Float64 = 1.0,
        k::Float64 = 0.5
)
    ω = sqrt(k / m)
    q_init = Float64(q0[1])
    p_init = Float64(p0[1])
    t0 = Float64(ts[1])
    qs = Vector{Vector{Float64}}(undef, length(ts))
    ps = Vector{Vector{Float64}}(undef, length(ts))
    for (i, ti) in enumerate(ts)
        τ = Float64(ti) - t0
        c, s = cos(ω * τ), sin(ω * τ)
        qs[i] = [q_init * c + (p_init / (m * ω)) * s]
        ps[i] = [-m * ω * q_init * s + p_init * c]
    end
    return qs, ps
end

# Exact Kepler orbit started at perihelion q0 = (a(1-e), 0), p0 = (0, sqrt(μ(1+e)/(a(1-e)))),
# with semi-major axis a = 1, μ = 1 (period 2π). Solved via Newton on Kepler's equation
# E - e sin(E) = M to 1e-15.
function exact_kepler_perihelion(
        ts::AbstractVector{<:Real},
        e::Float64;
        a::Float64 = 1.0,
        μ::Float64 = 1.0
)
    n_mean = sqrt(μ / a^3)
    t0 = Float64(ts[1])
    s1me2 = sqrt(1.0 - e^2)
    qs = Vector{Vector{Float64}}(undef, length(ts))
    ps = Vector{Vector{Float64}}(undef, length(ts))
    for (i, ti) in enumerate(ts)
        M = mod(n_mean * (Float64(ti) - t0), 2π)
        # Solve E - e sin(E) = M
        E = M + e * sin(M) + 0.5 * e^2 * sin(2M)
        for _ in 1:40
            f = E - e * sin(E) - M
            df = 1.0 - e * cos(E)
            dE = f / df
            E -= dE
            abs(dE) ≤ 1e-15 * max(1.0, abs(E)) && break
        end
        cE, sE = cos(E), sin(E)
        r = a * (1.0 - e * cE)
        qs[i] = [a * (cE - e), a * s1me2 * sE]
        fac = sqrt(μ * a) / r
        ps[i] = [-fac * sE, fac * s1me2 * cE]
    end
    return qs, ps
end

# ---- Problem catalog ---------------------------------------------------------

function build_ode_problem_catalog()
    # 1. Harmonic Oscillator (NVI & VISE)
    ho_params = (m = 1.0, k = 0.5)
    ho_spec = ODEProblemSpec(
        :harmonic_oscillator,
        "Harmonic Oscillator",
        :paper,
        1,
        100.0,
        0.5,
        [0.125, 0.25, 0.5, 1.0, 2.0, 5.0],
        0.005,
        [0.5],
        [0.0],
        (q0, p0; timespan, timestep) -> GeometricProblems.HarmonicOscillator.lodeproblem(
            collect(Float64, q0), collect(Float64, p0);
            timespan = timespan, timestep = timestep, parameters = ho_params
        ),
        (t, q, p) -> GeometricProblems.HarmonicOscillator.hamiltonian(t, q, p, ho_params),
        (ts, q0, p0) -> exact_harmonic_oscillator(ts, q0, p0; m = 1.0, k = 0.5),
        "NVI & VISE benchmark; m=1, k=0.5, q0=0.5, p0=0; exact analytic solution."
    )

    # 2. Pendulum (NVI)
    pend_params = (m = 1.0, l = 1.0, g = 1.0)
    pend_spec = ODEProblemSpec(
        :pendulum,
        "Mathematical Pendulum",
        :paper,
        1,
        100.0,
        0.5,
        [0.125, 0.25, 0.5, 1.0, 2.0, 5.0],
        0.005,
        [acos(0.4)],
        [0.0],
        (q0, p0; timespan, timestep) -> build_pendulum_lode(
            q0, p0; timespan = timespan, timestep = timestep, parameters = pend_params
        ),
        (t, q, p) -> _pendulum_h(t, q, p, pend_params),
        nothing,
        "NVI benchmark; H = p^2/2 + cos(q), q0 = acos(0.4), p0 = 0 (oscillates about q = π)."
    )

    # 3. Perturbed Pendulum (VISE)
    pp_params = GeometricProblems.PerturbedPendulum.default_parameters()
    pp_spec = ODEProblemSpec(
        :perturbed_pendulum,
        "Perturbed Pendulum",
        :paper,
        1,
        100.0,
        0.5,
        [0.125, 0.25, 0.5, 1.0, 2.0, 5.0],
        0.005,
        [0.5],
        [0.0],
        (q0, p0; timespan, timestep) -> GeometricProblems.PerturbedPendulum.lodeproblem(
            collect(Float64, q0), collect(Float64, p0);
            timespan = timespan, timestep = timestep, parameters = pp_params
        ),
        (t, q, p) -> GeometricProblems.PerturbedPendulum.hamiltonian(t, q, p, pp_params),
        nothing,
        "VISE benchmark; the term A q q̇ of the Lagrangian, with constant A, is a total derivative, " *
        "so only A² q²/2 changes the equation of motion, and A q q̇ sets the initial velocity p0 - A q0; " *
        "ω=0.5, ε=0.5, φ=π/3, q0=0.5, p0=0."
    )

    # 4. Hénon–Heiles (quasi-periodic, NVI & VISE)
    hh_params = (λ = 1.0,)
    hh_qp_spec = ODEProblemSpec(
        :henon_heiles_qp,
        "Hénon–Heiles (Quasi-Periodic)",
        :paper,
        2,
        60.0,
        0.5,
        [0.125, 0.25, 0.5, 1.0, 2.0, 5.0],
        0.005,
        [0.1, 0.1],
        [0.1, 0.1],
        (q0, p0; timespan, timestep) -> GeometricProblems.HenonHeilesPotential.lodeproblem(
            collect(Float64, q0), collect(Float64, p0);
            timespan = timespan, timestep = timestep, parameters = hh_params
        ),
        (t, q, p) -> GeometricProblems.HenonHeilesPotential.hamiltonian(t, q, p, hh_params),
        nothing,
        "NVI & VISE benchmark; λ=1, q0=p0=(0.1,0.1), E ≈ 0.02067 ≪ 1/6 (quasi-periodic)."
    )

    # 5. Toda Lattice N=4 (NVI)
    toda_params = (α = 0.64,)
    q0_toda4 = GeometricProblems.TodaLattice.compute_initial_q(0.3, 4)
    p0_toda4 = zeros(4)
    toda4_spec = ODEProblemSpec(
        :toda_lattice_4,
        "Toda Lattice (N=4)",
        :paper,
        4,
        50.0,
        0.5,
        [0.125, 0.25, 0.5, 1.0, 2.0],
        0.005,
        q0_toda4,
        p0_toda4,
        (q0, p0; timespan, timestep) -> GeometricProblems.TodaLattice.lodeproblem(
            4, collect(Float64, q0), collect(Float64, p0);
            timespan = timespan, timestep = timestep, parameters = toda_params
        ),
        (t, q, p) -> GeometricProblems.TodaLattice.hamiltonian(t, q, p, toda_params, 4),
        nothing,
        "NVI benchmark; N=4 periodic Toda lattice, α=0.64, cubic spline bump IC; 4 Lax invariants."
    )

    # 6. Hénon–Heiles (Chaotic, stress test)
    # q0 = (0.0, -0.15), p0 = (0.48, 0.25) -> E ≈ 0.158825 < E_c = 1/6 ≈ 0.166667
    hh_ch_spec = ODEProblemSpec(
        :henon_heiles_chaotic,
        "Hénon–Heiles (Chaotic)",
        :stress,
        2,
        60.0,
        0.25,
        [0.0625, 0.125, 0.25, 0.5, 1.0],
        0.005,
        [0.0, -0.15],
        [0.48, 0.25],
        (q0, p0; timespan, timestep) -> GeometricProblems.HenonHeilesPotential.lodeproblem(
            collect(Float64, q0), collect(Float64, p0);
            timespan = timespan, timestep = timestep, parameters = hh_params
        ),
        (t, q, p) -> GeometricProblems.HenonHeilesPotential.hamiltonian(t, q, p, hh_params),
        nothing,
        "Stress test; λ=1, E ≈ 0.1588 < 1/6 (chaotic sea near escape threshold)."
    )

    # 7. High-Eccentricity Kepler e = 0.7 (stress test)
    e07 = 0.7
    kepler07_spec = ODEProblemSpec(
        :kepler_e07,
        "Kepler Problem (e=0.7)",
        :stress,
        2,
        40.0,
        0.1,
        [0.025, 0.05, 0.1, 0.2, 0.4],
        0.002,
        [1.0 - e07, 0.0],
        [0.0, sqrt((1.0 + e07) / (1.0 - e07))],
        (q0, p0; timespan, timestep) -> build_kepler_lode(
            q0, p0; timespan = timespan, timestep = timestep, parameters = (μ = 1.0,)
        ),
        (t, q, p) -> _kepler_h(t, q, p, (μ = 1.0,)),
        (ts, q0, p0) -> exact_kepler_perihelion(ts, e07),
        "Stress test; eccentric Kepler e=0.7, μ=1, exact period 2π, tracks H, Lz, LRL precession."
    )

    # 8. Extreme-Eccentricity Kepler e = 0.9 (stress test)
    e09 = 0.9
    kepler09_spec = ODEProblemSpec(
        :kepler_e09,
        "Kepler Problem (e=0.9)",
        :stress,
        2,
        20.0,
        0.05,
        [0.0125, 0.025, 0.05, 0.1],
        0.001,
        [1.0 - e09, 0.0],
        [0.0, sqrt((1.0 + e09) / (1.0 - e09))],
        (q0, p0; timespan, timestep) -> build_kepler_lode(
            q0, p0; timespan = timespan, timestep = timestep, parameters = (μ = 1.0,)
        ),
        (t, q, p) -> _kepler_h(t, q, p, (μ = 1.0,)),
        (ts, q0, p0) -> exact_kepler_perihelion(ts, e09),
        "Stress test; extreme eccentricity e=0.9 (perihelion r=0.1, v=√19), sharp curvature spike."
    )

    # 9. Double Pendulum (stress test, non-separable M(q), #191 probe)
    dp_params = GeometricProblems.DoublePendulum.default_parameters()
    q0_dp = collect(Float64, GeometricProblems.DoublePendulum.θ₀)
    p0_dp = collect(Float64, GeometricProblems.DoublePendulum.p₀)
    dp_spec = ODEProblemSpec(
        :double_pendulum,
        "Double Pendulum",
        :stress,
        2,
        20.0,
        0.05,
        [0.025, 0.05, 0.1, 0.2, 0.5],
        0.001,
        q0_dp,
        p0_dp,
        (q0, p0; timespan, timestep) -> GeometricProblems.DoublePendulum.lodeproblem(
            collect(Float64, q0), collect(Float64, p0);
            timespan = timespan, timestep = timestep, parameters = dp_params
        ),
        (t, q, p) -> GeometricProblems.DoublePendulum.hamiltonian(t, q, p, dp_params),
        nothing,
        "Stress test; configuration-dependent mass matrix M(q), strong chaos, probes #191."
    )

    # 10. Strongly Anharmonic Morse Oscillator (stress test)
    morse_params = (m = 1.0, D = 1.0, a = 1.0, r₀ = 0.0)
    morse_spec = ODEProblemSpec(
        :morse_oscillator,
        "Morse Oscillator (Anharmonic)",
        :stress,
        1,
        60.0,
        0.25,
        [0.0625, 0.125, 0.25, 0.5, 1.0],
        0.005,
        [-0.65],
        [0.0],
        (q0, p0; timespan, timestep) -> GeometricProblems.MorseOscillator.lodeproblem(
            collect(Float64, q0), collect(Float64, p0);
            timespan = timespan, timestep = timestep, parameters = morse_params
        ),
        (t, q, p) -> GeometricProblems.MorseOscillator.hamiltonian(t, q, p, morse_params),
        nothing,
        "Stress test; D=1, a=1, q0=-0.65 (E ≈ 0.838 D): steep repulsive wall vs flat dissociation tail."
    )

    # 11. Toda Lattice N=16 (DOF & allocation scaling)
    q0_toda16 = GeometricProblems.TodaLattice.compute_initial_q(0.3, 16)
    p0_toda16 = zeros(16)
    toda16_spec = ODEProblemSpec(
        :toda_lattice_16,
        "Toda Lattice (N=16)",
        :stress,
        16,
        20.0,
        0.25,
        [0.125, 0.25, 0.5],
        0.005,
        q0_toda16,
        p0_toda16,
        (q0, p0; timespan, timestep) -> GeometricProblems.TodaLattice.lodeproblem(
            16, collect(Float64, q0), collect(Float64, p0);
            timespan = timespan, timestep = timestep, parameters = toda_params
        ),
        (t, q, p) -> GeometricProblems.TodaLattice.hamiltonian(t, q, p, toda_params, 16),
        nothing,
        "Scaling stress test; N=16 periodic Toda lattice, α=0.64 (high-D unknown and allocation scaling)."
    )

    # 12. Stiff spring pendulum (stress test, two time scales)
    spring_spec = ODEProblemSpec(
        :spring_pendulum,
        "Stiff Spring Pendulum (K=1000)",
        :stress,
        2,
        6.0,
        0.15,
        [0.0375, 0.075, 0.15, 0.3, 0.6],
        0.0025,
        [1.05, 0.0],
        [0.0, 0.0],
        (q0, p0; timespan, timestep) -> build_spring_pendulum_lode(
            q0, p0; timespan = timespan, timestep = timestep
        ),
        (t, q, p) -> _spring_pendulum_h(t, q, p, SPRING_PENDULUM_PARAMETERS),
        nothing,
        "Stress test; m=l=g=1, K=1000, the spring stretched by 5 % and at rest: " *
        "fast period 2π/√K = 0.199, h_ladder from 0.19 to 3.0 fast periods."
    )

    # 13. Perturbed pendulum with the phase φ₀ + Ω t (stress test, explicit time)
    phase_spec = ODEProblemSpec(
        :perturbed_pendulum_phase,
        "Perturbed Pendulum with Phase in Time",
        :stress,
        1,
        100.0,
        0.5,
        [0.125, 0.25, 0.5, 1.0, 2.0],
        0.005,
        [0.5],
        [0.0],
        (q0, p0; timespan, timestep) -> build_phase_pendulum_lode(
            q0, p0; timespan = timespan, timestep = timestep
        ),
        (t, q, p) -> _phase_pendulum_h(t, q, p, PHASE_PENDULUM_PARAMETERS),
        nothing,
        "Stress test; explicit time in the Lagrangian, ω=0.5, ε=0.5, φ(t) = π/3 + t, q0=0.5, " *
        "p0=0. The energy is not conserved."
    )

    specs = [
        ho_spec, pend_spec, pp_spec, hh_qp_spec, toda4_spec,
        hh_ch_spec, kepler07_spec, kepler09_spec, dp_spec, morse_spec, toda16_spec,
        spring_spec, phase_spec
    ]
    return Dict(s.id => s for s in specs), [s.id for s in specs]
end

"""
    with_initial_state(spec, q0, p0)

The problem `spec` with other initial data and no exact solution, so that `compute_reference`
integrates its reference.
"""
function with_initial_state(
        spec::ODEProblemSpec, q0::AbstractVector{<:Real}, p0::AbstractVector{<:Real})
    length(q0) == length(p0) == spec.D || throw(DimensionMismatch(
        "$(spec.id) has $(spec.D) degrees of freedom, got $(length(q0)) and $(length(p0)) values"))
    return ODEProblemSpec(spec.id, spec.label, spec.category, spec.D, spec.default_T,
        spec.default_h, spec.h_ladder, spec.h_ref, collect(Float64, q0), collect(Float64, p0),
        spec.build_lode, spec.hamiltonian, nothing, spec.notes)
end

# ---- Independent Reference Oracle (analytic or 16th-order VPRKGauss(8)) -----

function _extract_qp(sol)
    n = length(sol.t)
    ts = Vector{Float64}(undef, n)
    qs = Vector{Vector{Float64}}(undef, n)
    ps = Vector{Vector{Float64}}(undef, n)
    for (i, k) in enumerate(eachindex(sol.t))
        ts[i] = Float64(sol.t[k])
        qs[i] = collect(Float64, sol.q[k])
        ps[i] = collect(Float64, sol.p[k])
    end
    return ts, qs, ps
end

"""
    compute_reference(spec, ts; check_refinement = false, nplot = 41)

Compute high-accuracy reference `(qs, ps)` sampled at the exact time grid `ts`, along with
a dense intra-step trajectory `(ts_fine, qs_fine, ps_fine)` of at least `nplot` points per
macrostep for plotting. Uses the analytic closed-form oracle when available, otherwise
`VPRKGauss(8)` (order 16 symplectic) at step `h_ref` subdividing each macrostep `h` evenly.
"""
function compute_reference(
        spec::ODEProblemSpec,
        ts::AbstractVector{<:Real};
        check_refinement::Bool = false,
        nplot::Int = 41
)
    n_sub_plot = max(nplot - 1, 1)
    if spec.exact_solution !== nothing
        qs, ps = spec.exact_solution(ts, spec.q0, spec.p0)
        ts_fine = collect(range(
            Float64(ts[1]), Float64(ts[end]); length = (length(ts) - 1) * n_sub_plot + 1))
        qs_fine, ps_fine = spec.exact_solution(ts_fine, spec.q0, spec.p0)
        ref_diff = 0.0
        if check_refinement
            # Cross-check exact formula against VPRKGauss(8) on a short prefix
            ncheck = min(length(ts), 5)
            h_mac = Float64(ts[2] - ts[1])
            nsub = max(1, ceil(Int, h_mac / spec.h_ref))
            h_sub = h_mac / nsub
            pr = spec.build_lode(
                spec.q0, spec.p0; timespan = (Float64(ts[1]), Float64(ts[ncheck])),
                timestep = h_sub)
            s = integrate(pr, VPRKGauss(8))
            _, qn, _ = _extract_qp(s)
            ref_diff = maximum(norm(qn[1 + (k - 1) * nsub] .- qs[k], Inf) for k in 1:ncheck)
        end
        return (; qs, ps, ts_fine, qs_fine, ps_fine, oracle_kind = :exact,
            refinement_diff = ref_diff)
    end

    t0 = Float64(ts[1])
    T = Float64(ts[end])
    h_mac = Float64(ts[2] - ts[1])
    nsub = max(1, ceil(Int, h_mac / spec.h_ref))
    h_sub = h_mac / nsub

    pr = spec.build_lode(spec.q0, spec.p0; timespan = (t0, T), timestep = h_sub)
    sol = integrate(pr, VPRKGauss(8))
    t_all, q_all, p_all = _extract_qp(sol)
    n_out = length(ts)
    qs = [q_all[1 + (k - 1) * nsub] for k in 1:n_out]
    ps = [p_all[1 + (k - 1) * nsub] for k in 1:n_out]
    # Keep at least `nplot` points per macro step (up to full `h_sub` resolution) for smooth plotting
    stride = max(1, fld(nsub, n_sub_plot))
    fine_idx = collect(1:stride:length(t_all))
    fine_idx[end] == length(t_all) || push!(fine_idx, length(t_all))
    ts_fine = t_all[fine_idx]
    qs_fine = q_all[fine_idx]
    ps_fine = p_all[fine_idx]

    ref_diff = NaN
    if check_refinement
        nsub2 = 2 * nsub
        h_sub2 = h_mac / nsub2
        pr2 = spec.build_lode(spec.q0, spec.p0; timespan = (t0, T), timestep = h_sub2)
        sol2 = integrate(pr2, VPRKGauss(8))
        _, q_all2, _ = _extract_qp(sol2)
        qs2 = [q_all2[1 + (k - 1) * nsub2] for k in 1:n_out]
        ref_diff = maximum(norm(qs2[k] .- qs[k], Inf) for k in 1:n_out)
    end

    return (; qs, ps, ts_fine, qs_fine, ps_fine, oracle_kind = :vprk_gauss8,
        refinement_diff = ref_diff)
end
