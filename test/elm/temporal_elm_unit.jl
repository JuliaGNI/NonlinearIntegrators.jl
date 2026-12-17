using Test
using LinearAlgebra
using ForwardDiff
using QuadratureRules
using CompactBasisFunctions: nbasis
using NonlinearIntegrators
using GeometricBase
using GeometricIntegratorsBase
using GeometricIntegratorsBase: solutionstep, nlsolution, residual!, initial_guess!, current
using GeometricSolutions: GeometricSolution, ReturnCode, timesteps
using GeometricProblems.HarmonicOscillator
using GeometricProblems.PerturbedPendulum
using GeometricProblems.CoupledHarmonicOscillator

@testset "TemporalELMBasis" begin
    @testset "closed-form activation derivatives match ForwardDiff" begin
        zs = [-2.1, -0.7, 0.0, 0.45, 1.8]
        for fam in TEMPORAL_ELM_FEATURES
            fam === :chebykan && continue
            for z in zs
                val, deriv = NonlinearIntegrators._elm_activation_val_deriv(fam, z)
                fd = ForwardDiff.derivative(
                    x -> NonlinearIntegrators._elm_activation_val_deriv(fam, x)[1], z)
                @test isapprox(deriv, fd; rtol = 1e-12, atol = 1e-12)
                @test isfinite(val)
            end
        end
    end

    @testset "two-pass weighted SVD+QR orthonormality ($T)" for T in (Float64, Float32)
        quad = GaussLegendreQuadrature(T, 8)
        w = collect(QuadratureRules.weights(quad))
        tol = T === Float64 ? 1e-14 : 1.0f-5
        for fam in TEMPORAL_ELM_FEATURES
            b = TemporalELMBasis{T}(fam, 6, quad)
            @test nbasis(b) == b.r
            @test b.r ≥ 1
            G = b.Φ' * Diagonal(w) * b.Φ
            @test maximum(abs, G - I) < tol
            # Bubble endpoints vanish identically at τ = 0 and τ = 1
            ends = NonlinearIntegrators.evaluate_elm_basis(b, T[0, 1])
            @test maximum(abs, ends) == zero(T)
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
            # Interior bubble residual `b[2:end] = ∂S_d / ∂a`
            g_a = ForwardDiff.gradient(action_obj, x)[2:end]
            @test isapprox(b[2:end], g_a; rtol = 1e-12, atol = 1e-12)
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
            @test isapprox(b[1], p̄[1] + dSd_dq0; rtol = 1e-12, atol = 1e-12)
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
        @test abs(Float64(sol.q[end][1]) - qref) < (T === Float64 ? 1e-13 : 1e-5)

        # 2-DOF CoupledHarmonicOscillator
        cprob = CoupledHarmonicOscillator.lodeproblem(T[0.5, 0.2], T[0.0, 0.1];
            timespan = (zero(T), T(1.0)), timestep = T(0.25))
        csol, civs = integrate(cprob, TemporalELM(quad; features = :silu, nfeatures = 6))
        @test csol.retcode == ReturnCode.Success
        @test length(civs) == 4
        @test size(civs[1]) == (41, 2)
    end

    @testset "symplecticity and time-reversibility on non-separable PerturbedPendulum" begin
        params = (ω = 0.7, ϵ = 0.6, ϕ = 0.9)
        h = 0.4
        z0 = [0.43, 0.27]
        J = [0.0 1.0; -1.0 0.0]
        ε = 1e-6
        quad = GaussLegendreQuadrature(Float64, 8)

        for fam in (:chebykan, :silu, :mish, :tanh)
            m = TemporalELM(quad; features = fam, nfeatures = 6)
            function step_map(z, dt)
                pr = PerturbedPendulum.lodeproblem([z[1]], [z[2]];
                    timespan = (0.0, dt), timestep = dt, parameters = params)
                s, _ = integrate(pr, m)
                return [s.q[end][1], s.p[end][1]]
            end
            # Canonical symplecticity: ‖DΦᵀ J DΦ - J‖∞
            DΦ = zeros(2, 2)
            for j in 1:2
                e = zeros(2)
                e[j] = ε
                DΦ[:, j] = (step_map(z0 .+ e, h) .- step_map(z0 .- e, h)) ./ (2ε)
            end
            @test maximum(abs, DΦ' * J * DΦ - J) < 1e-8

            # Forward + backward time-reversibility: Φ_{-h}(Φ_h(z0)) == z0
            z1 = step_map(z0, h)
            zback = step_map(z1, -h)
            @test maximum(abs, zback .- z0) < 1e-13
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
