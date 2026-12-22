using Test
using LinearAlgebra
using ForwardDiff
using QuadratureRules
using CompactBasisFunctions: Lagrange, nbasis
using NonlinearIntegrators
using GeometricBase
using GeometricIntegrators: CGVI
using GeometricIntegratorsBase
using GeometricIntegratorsBase: solutionstep, nlsolution, residual!, initial_guess!, current
using GeometricSolutions: GeometricSolution, ReturnCode, timesteps
using GeometricProblems.HarmonicOscillator
using GeometricProblems.PerturbedPendulum
using GeometricProblems.CoupledHarmonicOscillator
using GeometricProblems.DoublePendulum

@testset "TemporalELMBasis" begin
    @testset "closed-form activation derivatives match ForwardDiff" begin
        zs = [-2.1, -0.7, 0.0, 0.45, 1.8]
        for fam in TEMPORAL_ELM_FEATURES
            fam === :chebykan && continue
            for z in zs
                val, deriv = NonlinearIntegrators._elm_activation_val_deriv(fam, z)
                fd = ForwardDiff.derivative(
                    x -> NonlinearIntegrators._elm_activation_val_deriv(fam, x)[1], z)
                # Two closed forms of one derivative: a few ULPs apart.
                @test isapprox(deriv, fd; rtol = 8 * eps(), atol = 8 * eps())
                @test isfinite(val)
            end
        end
    end

    @testset "two-pass weighted SVD+QR orthonormality ($T)" for T in (Float64, Float32)
        quad = GaussLegendreQuadrature(T, 8)
        w = collect(QuadratureRules.weights(quad))
        for fam in TEMPORAL_ELM_FEATURES
            b = TemporalELMBasis{T}(fam, 6, quad)
            @test nbasis(b) == b.r
            @test b.r ≥ 1
            # Householder QR of the `R × r` weighted block leaves a Gram defect of order
            # `R r eps(T)`; the measured defect is at most `3.5 eps(T)` for every family.
            tol = T(length(w) * b.r) * eps(T)
            G = b.Φ' * Diagonal(w) * b.Φ
            @test maximum(abs, G - I) < tol
            # Bubble endpoints vanish identically at τ = 0 and τ = 1
            ends = NonlinearIntegrators.evaluate_elm_basis(b, T[0, 1])
            @test maximum(abs, ends) == zero(T)
            # Consistency `Σⱼ bⱼ Φτ[j, m] = Φₘ(1) - Φₘ(0) = 0`, to the rank cut of the basis
            # relative to the weighted norm of `Φτ`; a constant offset of `Φτ` must fail.
            cut = max(b.rtol, T(min(length(w), 6)) * eps(T)) * norm(sqrt.(w) .* b.Φτ)
            @test norm(b.Φτ' * w) ≤ cut
            @test norm((b.Φτ .+ T(0.1))' * w) > cut
        end
    end

    @testset "Φτ is the τ-derivative of Φ" begin
        # The central difference of `evaluate_elm_basis` differs from `Φτ` by `C δ²`, so the
        # defect falls by `100` from `δ = 1e-4` to `δ = 1e-5`. Round-off adds `1e-4` of the
        # defect at `δ = 1e-5`. A wrong `Φτ` leaves a defect that does not fall with `δ`.
        quad = GaussLegendreQuadrature(Float64, 8)
        c = collect(QuadratureRules.nodes(quad))
        function defect_decades(b, Φτ)
            d = map((1e-4, 1e-5)) do δ
                fd = (NonlinearIntegrators.evaluate_elm_basis(b, c .+ δ) .-
                      NonlinearIntegrators.evaluate_elm_basis(b, c .- δ)) ./ (2δ)
                maximum(abs, fd .- Φτ)
            end
            return log10(d[1] / d[2])
        end
        for fam in TEMPORAL_ELM_FEATURES
            b = TemporalELMBasis{Float64}(fam, 6, quad)
            @test abs(defect_decades(b, b.Φτ) - 2) < 0.05
            # Must fail: a relative error of `1e-6` in `Φτ`.
            @test abs(defect_decades(b, b.Φτ .* (1 + 1e-6)) - 2) ≥ 0.05
        end
    end

    @testset "constructor validation" begin
        q64 = GaussLegendreQuadrature(Float64, 4)
        @test_throws r"^ArgumentError: TemporalELMBasis requires Float32 or Float64" TemporalELMBasis{
            Float16}(:chebykan, 3, GaussLegendreQuadrature(Float16, 4))
        @test_throws r"^ArgumentError: TemporalELMBasis: features must be one of" TemporalELMBasis{
            Float64}(:unknown_feature, 3, q64)
        @test_throws r"^ArgumentError: TemporalELMBasis: nfeatures must be at least 1" TemporalELMBasis{
            Float64}(:chebykan, 0, q64)
        @test_throws r"^ArgumentError: TemporalELMBasis: rtol must be finite and in \[0, 1\)" TemporalELMBasis{
            Float64}(:chebykan, 3, q64; rtol = 1.0)
        @test_throws r"^ArgumentError: TemporalELM: record_grid_points must be at least 2" TemporalELM(
            q64; record_grid_points = 1)
    end
end

@testset "TemporalELM" begin
    @testset "traits reach the framework" begin
        m = TemporalELM(GaussLegendreQuadrature(Float64, 8); features = :chebykan, nfeatures = 6)
        for obj in (m, typeof(m))
            @test GeometricIntegratorsBase.isexplicit(obj) === false
            @test GeometricIntegratorsBase.isimplicit(obj) === true
            @test GeometricIntegratorsBase.issymmetric(obj) === missing
            @test GeometricIntegratorsBase.issymplectic(obj) === true
        end
    end

    @testset "exact variational gradient on non-separable PerturbedPendulum" begin
        params = (ω = 0.7, ϵ = 0.6, ϕ = 0.9)
        h = 0.5
        prob = PerturbedPendulum.lodeproblem([0.43], [0.27];
            timespan = (0.0, h), timestep = h, parameters = params)
        quad = GaussLegendreQuadrature(Float64, 8)
        w = collect(QuadratureRules.weights(quad))
        c = collect(QuadratureRules.nodes(quad))

        for fam in (:chebykan, :silu, :tanh)
            m = TemporalELM(quad; features = fam, nfeatures = 6)
            int = GeometricIntegrator(prob, m)
            sol = GeometricSolution(prob)
            ss = solutionstep(int, sol[0])
            GeometricIntegratorsBase.reset!(ss, timesteps(sol)[1])
            s = current(ss)
            pms = GeometricIntegratorsBase.parameters(prob)
            initial_guess!(s, nothing, pms, int)
            x = nlsolution(int) .+ 0.03 .* collect(1:length(nlsolution(int)))
            b = similar(x)
            residual!(b, x, s, pms, int)

            # Independent discrete action gradient in `[q_{n+1}; a]`
            q̄ = collect(s.q)
            p̄ = collect(s.p)
            r = nbasis(m)
            Φ = m.basis.Φ
            Φτ = m.basis.Φτ
            lfn = prob.functions.l
            tₙ = s.t - h
            function action_obj(y)
                q1 = y[1]
                acc = zero(eltype(y))
                for j in eachindex(w, c)
                    qb = sum(Φ[j, k] * y[1 + k] for k in 1:r)
                    vb = sum(Φτ[j, k] * y[1 + k] for k in 1:r)
                    qj = (1 - c[j]) * q̄[1] + c[j] * q1 + qb
                    vj = (q1 - q̄[1] + vb) / h
                    acc += h * w[j] * lfn(tₙ + h * c[j], [qj], [vj], pms)
                end
                return acc
            end
            # Both sides sum the same 8 quadrature terms in another order, so they agree to
            # `8 eps()` of the largest term, which the largest bubble gradient bounds.
            # Interior bubble residual `b[2:end] = ∂S_d / ∂a`
            g_a = ForwardDiff.gradient(action_obj, x)[2:end]
            tol = 8 * eps() * maximum(abs, g_a)
            @test maximum(abs, b[2:end] .- g_a) < tol
            # Left discrete Legendre transform `b[1] = p̄ + ∂S_d / ∂q̄`
            dSd_dq0 = ForwardDiff.derivative(
                q0 -> begin
                    acc = zero(typeof(q0))
                    for j in eachindex(w, c)
                        qb = sum(Φ[j, k] * x[1 + k] for k in 1:r)
                        vb = sum(Φτ[j, k] * x[1 + k] for k in 1:r)
                        qj = (1 - c[j]) * q0 + c[j] * x[1] + qb
                        vj = (x[1] - q0 + vb) / h
                        acc += h * w[j] * lfn(tₙ + h * c[j], [qj], [vj], pms)
                    end
                    acc
                end, q̄[1])
            @test abs(b[1] - (p̄[1] + dSd_dq0)) < tol
        end
    end

    @testset "accuracy on HarmonicOscillator and CoupledHarmonicOscillator ($T)" for T in (Float64,
        Float32)
        quad = GaussLegendreQuadrature(T, 8)
        m = TemporalELM(quad; features = :chebykan, nfeatures = 6)
        params = HarmonicOscillator.default_parameters(T)
        prob = HarmonicOscillator.lodeproblem(T[0.5], T[0.0];
            timespan = (zero(T), T(2.0)), timestep = T(0.5), parameters = params)
        sol, ivs = integrate(prob, m)
        @test sol.retcode == ReturnCode.Success
        @test eltype(sol.q[end]) == T
        @test length(ivs) == 4
        @test size(ivs[1]) == (41, 1)
        qref = HarmonicOscillator.exact_solution_q(
            2.0, 0.5, 0.0, 0.0, HarmonicOscillator.default_parameters(Float64))
        # The degree-7 trial space with 8 Gauss nodes leaves a truncation error below
        # `eps(Float64)` at `h = 1/2`, so round-off bounds the error: each of the 4 Newton solves
        # stops at a residual of at most `32 eps(T)`, and `‖J⁻¹‖ ≈ h` maps it to `q`.
        @test abs(Float64(sol.q[end][1]) - qref) < 4 * 32 * T(0.5) * eps(T)

        # 2-DOF CoupledHarmonicOscillator
        cprob = CoupledHarmonicOscillator.lodeproblem(T[0.5, 0.2], T[0.0, 0.1];
            timespan = (zero(T), T(1.0)), timestep = T(0.25))
        csol, civs = integrate(cprob, TemporalELM(quad; features = :silu, nfeatures = 6))
        @test csol.retcode == ReturnCode.Success
        @test length(civs) == 4
        @test size(civs[1]) == (41, 2)
    end

    @testset "default f_abstol converges every step on DoublePendulum ($T)" for T in (Float64,
        Float32)
        # The residual floor of the step solve on the double pendulum is at most 750 eps(T), the
        # largest of the benchmark problems (`scripts/temporal_elm_tolerance_floor.jl`), and the
        # default `f_abstol` is ten times that floor.
        params = map(T, DoublePendulum.default_parameters())
        prob = DoublePendulum.lodeproblem(T.(DoublePendulum.θ₀), T.(DoublePendulum.p₀);
            timespan = (zero(T), T(5)), timestep = T(0.05), parameters = params)
        m = TemporalELM(GaussLegendreQuadrature(T, 8); features = :chebykan, nfeatures = 6)
        function failed_steps(; options...)
            codes = []
            sol, _ = integrate(prob, m;
                callback = (run, n, status) -> push!(codes, status.code), options...)
            return sol.retcode,
            count(!=(NonlinearIntegrators.GeometricSolvers.SUCCESS), codes),
            length(codes)
        end
        retcode, nfailed, nsteps = failed_steps()
        @test retcode == ReturnCode.Success
        @test nsteps == 100
        @test nfailed == 0

        # Must fail: GeometricIntegratorsBase's `8 eps(T)` lies below the floor, and 20 of the 100
        # step solves in `Float64` and 32 in `Float32` end unconverged.
        retcode8, nfailed8, _ = failed_steps(; f_abstol = 8 * eps(T))
        @test retcode8 != ReturnCode.Success
        @test nfailed8 ≥ 5
    end

    @testset "two degrees of freedom against RK4 on CoupledHarmonicOscillator" begin
        # Reference: classical RK4 on Hamilton's equations of the same problem, an independent
        # method. Its error is bounded by the difference between 1000 and 2000 steps. The
        # integrator's error is round-off, as in the one-dimensional case: 4 Newton solves to a
        # residual of at most `32 eps()`, mapped to the state by `‖J⁻¹‖ ≈ h`.
        params = CoupledHarmonicOscillator.default_parameters(Float64)
        H(z) = CoupledHarmonicOscillator.hamiltonian(0.0, z[1:2], z[3:4], params)
        function rk4(z, n)
            dt = 1 / n
            rhs(z) = (g = ForwardDiff.gradient(H, z); [g[3], g[4], -g[1], -g[2]])
            for _ in 1:n
                k1 = rhs(z)
                k2 = rhs(z .+ dt / 2 .* k1)
                k3 = rhs(z .+ dt / 2 .* k2)
                k4 = rhs(z .+ dt .* k3)
                z = z .+ dt / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4)
            end
            return z
        end
        z0 = [0.5, 0.2, 0.0, 0.1]
        zref = rk4(z0, 2000)
        h = 0.25
        tol = 4 * 32 * h * eps() + maximum(abs, rk4(z0, 1000) .- zref)

        prob = CoupledHarmonicOscillator.lodeproblem(z0[1:2], z0[3:4];
            timespan = (0.0, 1.0), timestep = h, parameters = params)
        sol, _ = integrate(prob,
            TemporalELM(GaussLegendreQuadrature(Float64, 8); features = :chebykan, nfeatures = 6))
        @test sol.retcode == ReturnCode.Success
        @test maximum(abs, [sol.q[end]; sol.p[end]] .- zref) < tol
    end

    @testset "symplecticity and time-reversibility on non-separable PerturbedPendulum" begin
        params = (ω = 0.7, ϵ = 0.6, ϕ = 0.9)
        h = 0.4
        z0 = [0.43, 0.27]
        J = [0.0 1.0; -1.0 0.0]
        ε = 1e-5
        quad = GaussLegendreQuadrature(Float64, 8)

        # Each step's Newton solve stops at a residual of at most the default `f_abstol`,
        # `7500 eps()`, and `‖J⁻¹‖ ≈ h` maps it to an error `η` of the step map. The central
        # difference adds `O(ε²)` to `DΦ` and `η / ε` from round-off; the reversibility defect is
        # the error of two steps.
        η = 7500 * h * eps()
        tol_symplectic = 10 * (ε^2 + η / ε)
        tol_reversible = 2η

        function step_map(m, z, dt)
            pr = PerturbedPendulum.lodeproblem([z[1]], [z[2]];
                timespan = (0.0, dt), timestep = dt, parameters = params)
            s, _ = integrate(pr, m)
            return [s.q[end][1], s.p[end][1]]
        end
        # Canonical symplecticity defect `‖DΦᵀ J DΦ - J‖∞` of a map `Φ` at `z0`.
        function symplecticity_defect(Φ)
            DΦ = zeros(2, 2)
            for j in 1:2
                e = zeros(2)
                e[j] = ε
                DΦ[:, j] = (Φ(z0 .+ e) .- Φ(z0 .- e)) ./ (2ε)
            end
            return maximum(abs, DΦ' * J * DΦ - J)
        end

        for fam in TEMPORAL_ELM_FEATURES
            m = TemporalELM(quad; features = fam, nfeatures = 6)
            @test symplecticity_defect(z -> step_map(m, z, h)) < tol_symplectic

            # Must fail: damping `p` by `1 - δ` scales `det DΦ`, so the defect is `δ`.
            δ = 10 * tol_symplectic
            damped(z) = step_map(m, z, h) .* [1, 1 - δ]
            @test symplecticity_defect(damped) > tol_symplectic

            # Forward + backward time-reversibility: Φ_{-h}(Φ_h(z0)) == z0
            zback = step_map(m, step_map(m, z0, h), -h)
            @test maximum(abs, zback .- z0) < tol_reversible
        end

        # Must fail: the right Radau rule is not symmetric, and its reversibility defect is
        # `1.6e-3` with 3 nodes.
        radau = TemporalELM(RadauLegendreQuadrature(Float64, 3, Val(:right));
            features = :chebykan, nfeatures = 3)
        zback = step_map(radau, step_map(radau, z0, h), -h)
        @test maximum(abs, zback .- z0) > tol_reversible
    end

    @testset "observed order on HarmonicOscillator" begin
        # With `:chebykan`, the trial space is the polynomials of degree `s = nfeatures + 1`.
        # For `s = 3` and 4 Gauss nodes the quadrature integrates the harmonic oscillator's
        # action exactly, and the order is `2s = 6`. On a Gauss rule the method is symmetric, so
        # the observed order deviates by `O(h²)`: `0.005` between `h = 1/2` and `h = 1/4`. Round-off is
        # `1e-15` against an error of `1.7e-12` at `h = 1/8`.
        params = HarmonicOscillator.default_parameters(Float64)
        qref = HarmonicOscillator.exact_solution_q(2.0, 0.5, 0.0, 0.0, params)
        function observed_orders(m)
            errs = map((0.5, 0.25, 0.125)) do h
                prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
                    timespan = (0.0, 2.0), timestep = h, parameters = params)
                sol, _ = integrate(prob, m)
                abs(sol.q[end][1] - qref)
            end
            return [log2(errs[i] / errs[i + 1]) for i in 1:2]
        end
        orders = observed_orders(
            TemporalELM(GaussLegendreQuadrature(Float64, 4); features = :chebykan, nfeatures = 2))
        @test all(p -> abs(p - 6) < 0.05, orders)

        # Must fail: 2 Gauss nodes do not integrate the degree-6 action, and the order drops to 2.
        orders_2 = observed_orders(
            TemporalELM(GaussLegendreQuadrature(Float64, 2); features = :chebykan, nfeatures = 2))
        @test all(p -> abs(p - 6) ≥ 0.05, orders_2)

        # The other families span no polynomial bubble, so they do not hold the quadratic
        # bubble `4τ(1 - τ)` of the exact solution, and the order is 2, as for the chord alone.
        # The deviation is `O(h²)`: at most `0.035` between `h = 1/4` and `h = 1/8`. Round-off
        # is `1e-15` against an error of at least `1.3e-10` at `h = 1/16`.
        function observed_orders_fine(m)
            errs = map((0.25, 0.125, 0.0625)) do h
                prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
                    timespan = (0.0, 2.0), timestep = h, parameters = params)
                sol, _ = integrate(prob, m)
                abs(sol.q[end][1] - qref)
            end
            return [log2(errs[i] / errs[i + 1]) for i in 1:2]
        end
        for fam in TEMPORAL_ELM_FEATURES
            fam === :chebykan && continue
            m = TemporalELM(GaussLegendreQuadrature(Float64, 8); features = fam, nfeatures = 6)
            @test all(p -> abs(p - 2) < 0.1, observed_orders_fine(m))

            # Must fail: adding `0.1 (Φᵀ w)ᵀ` to every row of `Φτ` breaks `Σⱼ wⱼ Φτ[j, m] = 0`
            # covariantly under orthogonal rotations of the basis, and the method has no order.
            # The control negates the order criterion while rejecting non-finite outputs.
            inconsistent = deepcopy(m.basis)
            w = collect(QuadratureRules.weights(m.basis.quadrature))
            inconsistent.Φτ .+= 0.1 .* (m.basis.Φ' * w)'
            orders_inc = observed_orders_fine(TemporalELM(inconsistent))
            @test all(isfinite, orders_inc)
            @test any(p -> abs(p - 2) ≥ 0.1, orders_inc)
        end
    end

    @testset "`:chebykan` with r features spans the polynomials of degree r + 1" begin
        # One step of `TemporalELM` against one step of `CGVI` of degree `degree`, both on the 8
        # nodes of one rule. The two methods hold the same trial space in different bases, so the
        # steps differ by round-off: at most `4 eps(T)` measured. The step `h = 2` is long enough
        # that another degree gives another step in `Float64`, by at least `2e4 eps`; in `Float32`
        # that difference lies within the bound, so the control runs in `Float64` only.
        function distance_to_cgvi(::Type{T}, r, degree) where {T}
            rule = GaussLegendreQuadrature(T, 8)
            prob = PerturbedPendulum.lodeproblem(T[0.43], T[0.27];
                timespan = (T(0), T(2)), timestep = T(2),
                parameters = (ω = T(0.7), ϵ = T(0.6), ϕ = T(0.9)))
            elm, _ = integrate(prob, TemporalELM(rule; features = :chebykan, nfeatures = r))
            nodes = QuadratureRules.nodes(GaussLegendreQuadrature(T, degree + 1))
            cgvi = integrate(prob, CGVI(Lagrange(nodes), rule))
            @test elm.retcode == ReturnCode.Success
            @test cgvi.retcode == ReturnCode.Success
            Δq = abs(elm.q[end][1] - cgvi.q[end][1])
            Δp = abs(elm.p[end][1] - cgvi.p[end][1])
            return max(Δq, Δp)
        end
        for T in (Float64, Float32), r in (3, 5, 6)

            @test distance_to_cgvi(T, r, r + 1) ≤ 32 * eps(T)
        end
        # Must fail: `CGVI` of degree 7 has a larger trial space than 3 or 5 features.
        for r in (3, 5)
            @test distance_to_cgvi(Float64, r, 7) > 32 * eps(Float64)
        end
    end

    @testset "record_finer_solution! reads nlsolution and residual! accepts SubArray" begin
        quad = GaussLegendreQuadrature(Float64, 8)
        m = TemporalELM(quad; features = :tanh, nfeatures = 6)
        prob = PerturbedPendulum.lodeproblem([0.43], [0.27];
            timespan = (0.0, 0.5), timestep = 0.5,
            parameters = (ω = 0.7, ϵ = 0.6, ϕ = 0.9))
        int = GeometricIntegrator(prob, m)
        sol = GeometricSolution(prob)
        ss = solutionstep(int, sol[0])
        GeometricIntegratorsBase.reset!(ss, timesteps(sol)[1])
        s = current(ss)
        pms = GeometricIntegratorsBase.parameters(prob)
        initial_guess!(s, nothing, pms, int)
        x = nlsolution(int)

        # 5-arg `residual!` works with a non-Vector `AbstractVector` view buffer
        buf = zeros(length(x) + 2)
        b_vec = similar(x)
        residual!(b_vec, x, s, pms, int)
        residual!(view(buf, 1:length(x)), x, s, pms, int)
        @test view(buf, 1:length(x)) == b_vec

        # Evaluating a rejected trial point leaves `cache.q̃` at `x_trial[1:D]`, while
        # `record_finer_solution!` must still record the right endpoint from `nlsolution(int)`.
        x_trial = x .+ 1.0
        residual!(b_vec, x_trial, s, pms, int)
        NonlinearIntegrators.record_finer_solution!(s, int)
        sv = GeometricIntegratorsBase.cache(int).stage_values
        @test sv[1, 1] == s.q[1]
        @test sv[end, 1] == x[1]
    end
end
