# The plotting API: `continuous_solution` and `Trajectory` in `src/`, `plot_solution`,
# `plot_convergence` and `plot_theme` in the `NonlinearIntegratorsPlots` extension.
#
# Loading CairoMakie activates the `Makie` weakdep and with it the extension — the same idiom
# `GeometricProblems/test/plots_tests.jl` and `ElectromagneticFields` use. The `plot_*` tests are
# smoke tests: each must build and return a `Figure` without error, which is what a plot function
# can usefully be asserted to do.
#
# `continuous_solution` is *not* smoke-tested. It is arithmetic with two off-by-one traps in it —
# the duplicated step boundary and the assumed grid size — so it gets real assertions, including
# against a non-default `record_grid_points`, which is the case a re-hardcoded 41 would fail.

using Test
using NonlinearIntegrators
include(joinpath(@__DIR__, "helpers", "testsetup.jl"))

using CairoMakie
using GeometricSolutions: GeometricSolution
import GeometricSolutions
import GeometricEquations

# `import`, not `using`: `testsetup.jl` does `using GeometricProblems.HarmonicOscillator`, which
# already brings a `plot_solution` into this scope. That clash is the reason these live in a
# submodule at all, so the test reaches them the way a caller in the same position has to.
import NonlinearIntegrators.Diagnostics as NIP
# The diagnostics this extension does not duplicate.
import GeometricProblems.Diagnostics as GPD

# The error series of a `plot_convergence` figure, in order, and which of the points of each has
# an open marker, one filled with the background of the axis.
convergence_axis(fig) = only(filter(c -> c isa Axis, fig.content))
convergence_series(fig) = filter(p -> p isa ScatterLines, convergence_axis(fig).scene.plots)
function open_markers(fig)
    background = Makie.to_color(convergence_axis(fig).backgroundcolor[])
    map(convergence_series(fig)) do series
        markers = only(filter(p -> p isa Scatter, series.plots))
        fills = Makie.to_color(markers.color[])
        fills isa AbstractVector ? fills .== background :
        fill(fills == background, length(markers[1][]))
    end
end

@testset "$(rpad("Plotting", 80))" begin
    params = HarmonicOscillator.default_parameters(Float64)
    h = 0.1
    nsteps = 5
    prob = HarmonicOscillator.lodeproblem([0.5], [0.0];
        timespan = (0.0, h * nsteps), timestep = h, parameters = params)
    # The ansatz spans the exact solution and `init_w` starts Newton at it, so this run is
    # accurate to the residual floor — the same setup `vise_unit.jl` relies on.
    method = VISE(build_vise_basis(Float64), gauss(Float64, 4),
        Float64[0.5, sqrt(0.5), 0.0])
    sol, internal_values, _ = integrate(prob, method)

    @testset "continuous_solution" begin
        G = size(internal_values[1], 1)
        @test G == 41

        t, q = continuous_solution(internal_values, h)

        # One point per interior grid point per step: the left endpoint of each step is dropped
        # because it repeats the previous step's right endpoint.
        @test length(t) == nsteps * (G - 1)
        @test length(q) == length(t)
        @test issorted(t)
        @test all(isfinite, q)

        # The grid starts one sub-step in, not at t₀, and ends exactly at the final time.
        @test t[1] ≈ h / (G - 1)
        @test t[end] ≈ h * nsteps
        @test all(≈(h / (G - 1)), diff(t))

        # Every step boundary is hit exactly once, and the value there agrees with the discrete
        # solution — this is what fails if row 1 is kept, or if the grid spacing is wrong.
        for n in 1:nsteps
            k = n * (G - 1)
            @test t[k] ≈ n * h
            @test q[k] ≈ collect(sol.q[:, 1])[n + 1] atol=1e-10
        end

        # The tuple `integrate` returns is accepted directly, in both of its shapes.
        t2, q2 = continuous_solution((sol, internal_values), h)
        @test t2 == t && q2 == q
        t3, q3 = continuous_solution((sol, internal_values, nothing), h)
        @test t3 == t && q3 == q

        # `t₀` shifts the whole grid.
        t4, _ = continuous_solution(internal_values, h; t₀ = 7.0)
        @test t4 ≈ t .+ 7.0
    end

    @testset "continuous_solution honours record_grid_points" begin
        # With the grid size read off the array this is 5 × 20 points; with a hard-coded 41 the
        # returned `t` and `q` disagree in length, or the indexing runs off the end.
        method21 = VISE(build_vise_basis(Float64), gauss(Float64, 4),
            Float64[0.5, sqrt(0.5), 0.0]; record_grid_points = 21)
        _, internal21, _ = integrate(prob, method21)
        @test size(internal21[1], 1) == 21

        t, q = continuous_solution(internal21, h)
        @test length(t) == nsteps * 20
        @test length(q) == length(t)
        @test t[1] ≈ h / 20
        @test t[end] ≈ h * nsteps
    end

    @testset "figure naming" begin
        # The names asserted here are the ones a talk deck and a paper already `\\includegraphics`,
        # so these are not examples of the scheme — they are the scheme's current output, and a
        # change that improves a name still breaks a document until that document is edited too.
        @test figure_stem("harmonic-oscillator", "vise", 1.0) ==
              "harmonic-oscillator-vise-h1.0"
        @test figure_stem("perturbed-pendulum", "vise", 5.0) ==
              "perturbed-pendulum-vise-h5.0"
        @test figure_stem("harmonic-oscillator", network_label(4, 8, "relu3"), 2.0) ==
              "harmonic-oscillator-S4R8Q16relu3-h2.0"
        @test figure_stem("harmonic-oscillator", network_label(4, 4, "relu3"), 4.0) ==
              "harmonic-oscillator-S4R4Q8relu3-h4.0"
        @test figure_stem("perturbed-pendulum", network_label(6, 10, "tanh"), 10.0) ==
              "perturbed-pendulum-S6R10Q20tanh-h10.0"
        @test figure_stem("double-pendulum", network_label(8, 8, "tanh"), 0.5) ==
              "double-pendulum-S8R8Q16tanh-h0.5"
        @test figure_stem("henon-heiles", network_label(6, 10, "tanh"), 5.0) ==
              "henon-heiles-S6R10Q20tanh-h5.0"
        @test figure_stem("harmonic-oscillator",
            network_label(5, 24, "tanh"; S₁ = 5), 5.0) ==
              "harmonic-oscillator-Dense5x5R24Q48tanh-h5.0"

        @test study_stem("harmonic-oscillator", "convergence", "nvi") ==
              "harmonic-oscillator-convergence-nvi"
        @test study_stem("perturbed-pendulum", "convergence", "vise") ==
              "perturbed-pendulum-convergence-vise"
        @test study_stem("perturbed-pendulum", "fourier", "T1000") ==
              "perturbed-pendulum-fourier-T1000"
        @test study_stem("henon-heiles", "fourier", "T300") == "henon-heiles-fourier-T300"

        @test window_stem("perturbed-pendulum-fourier-T1000", 200) ==
              "perturbed-pendulum-fourier-T1000-t200"
        # A final time arrives as a Float64 and must not print as one, or the name carries a
        # spurious `.0` that nothing else in the scheme has.
        @test window_stem("harmonic-oscillator-S6R6Q12tanh-h5.0", 2000.0) ==
              "harmonic-oscillator-S6R6Q12tanh-h5.0-t2000"
        # ...and a window that is *not* a whole number of time units keeps its digits. `Int(upto)`
        # raised `InexactError` here instead, which is a name taking down the figure it names.
        @test window_stem("harmonic-oscillator-vise-h1.0", 2.5) ==
              "harmonic-oscillator-vise-h1.0-t2.5"

        @test number_label(2000.0) == "2000"
        @test number_label(2000) == "2000"
        @test number_label(0.03125) == "0.03125"
        @test number_label(0.5) == "0.5"

        # `Q` is a label, `R` a constructor argument, and `Q = 2R` always because the quadrature is
        # Gauss. Asserting it is what keeps a legend from claiming `Q16` at `R = 10`, which is the
        # mislabelling one published figure actually carried.
        @test network_label(6, 10, "tanh") == "S6R10Q20tanh"
        @test galerkin_label(8) == "CGVI(8)"
        @test galerkin_label(2) == "CGVI(2)"
    end

    @testset "continuous_solution rejects what it cannot do" begin
        @test_throws ArgumentError continuous_solution(Matrix{Float64}[], h)
        @test_throws ArgumentError continuous_solution([zeros(1, 1)], h)
        @test_throws ArgumentError continuous_solution(internal_values, h; dof = 2)
        # A ragged record is a bug upstream, not something to average over.
        @test_throws ArgumentError continuous_solution(
            [internal_values[1], zeros(7, 1)], h)
        @test_throws ArgumentError continuous_solution((sol,), h)
    end

    @testset "relative_invariant_error from a solution" begin
        ham = HarmonicOscillator.hamiltonian
        err = relative_invariant_error(sol, ham, prob.parameters)

        # One value per stored step, including `t₀` — where it is exactly zero by construction.
        @test length(err) == NI.ntime(sol) + 1
        @test err[1] == 0
        @test all(isfinite, err)
        @test all(≥(0), err)

        # The same thing the vector method computes, only with the series gathered for you. This
        # is the composition four scripts wrote out by hand.
        H = [ham(sol.t[n], sol.q[n], sol.p[n], prob.parameters) for n in 0:NI.ntime(sol)]
        @test err == relative_invariant_error(H)
    end

    @testset "coarse_grid_error" begin
        # The exact solution on a ten-times-finer grid, rather than a high-order solve: it is the
        # reference `coarse_grid_error` is designed to be handed, and using the analytic one keeps
        # this test measuring the error reduction instead of another integrator.
        substeps = 10
        ref = HarmonicOscillator.exact_solution(
            HarmonicOscillator.podeproblem([0.5], [0.0];
            timespan = (0.0, h * nsteps), timestep = h / substeps,
            parameters = params))
        @test NI.ntime(ref) == NI.ntime(sol) * substeps

        err = coarse_grid_error(sol, ref, substeps)
        @test isfinite(err)
        @test err ≥ 0
        # The VISE ansatz spans the exact solution, so this run sits at the solver's residual
        # floor rather than at a discretisation error.
        @test err < 1e-8

        # ...and a second-order method at the same step does not. The ordering is the claim; the
        # magnitudes are the method's business.
        imp_err = coarse_grid_error(integrate(prob, ImplicitMidpoint()), ref, substeps)
        @test imp_err > err
        @test isfinite(imp_err)

        # A solution against itself is exact, and the all-zero-reference guard returns 0 rather
        # than 0/0.
        @test coarse_grid_error(sol, sol, 1) == 0.0

        # The subsampling is the whole reason this exists instead of `relative_maximum_error`, so
        # a reference that is not `substeps` times finer is an error and not a silent stride.
        @test_throws ArgumentError coarse_grid_error(sol, ref, 7)
        @test_throws ArgumentError coarse_grid_error(sol, ref, 1)
    end

    @testset "plot functions return a Figure" begin
        ham = HarmonicOscillator.hamiltonian
        imp = integrate(prob, ImplicitMidpoint())
        exact = HarmonicOscillator.exact_solution(
            HarmonicOscillator.podeproblem([0.5], [0.0];
            timespan = (0.0, h * nsteps), timestep = h / 10, parameters = params))

        @test NIP.plot_solution(sol, internal_values) isa Figure
        @test NIP.plot_solution((sol, internal_values, nothing)) isa Figure
        @test NIP.plot_solution(sol, nothing) isa Figure
        @test NIP.plot_solution(sol, internal_values;
            hamiltonian = ham, parameters = prob.parameters,
            reference = exact,
            comparisons = ["Implicit midpoint" => imp],
            training_region = 0.2,
            label = "VISE") isa Figure
        @test NIP.plot_solution(sol, internal_values; latex = false) isa Figure

        @test NIP.plot_solution(sol, internal_values; title = "a title") isa Figure
        @test NIP.plot_solution(sol, internal_values; figsize = (700, 300)) isa Figure

        # The single-solution diagnostics this extension deliberately does *not* implement, checked
        # here so that a `GeometricProblems` change which broke them for a `lodeproblem` shows up in
        # this suite rather than in a caller's figure.
        @test HarmonicOscillator.plot_phase_portrait(sol) isa Figure

        # `plot_energy_error` passes `p` to the invariant only for a solution that is a
        # `SolutionPODE` or a `SolutionPDAE`. The solution of a `LODEProblem` is a `SolutionPODE`
        # from GeometricSolutions 0.6.7 on; with the q-only branch, the three-argument
        # `HarmonicOscillator.hamiltonian(t, q, params)` indexes `q[2]` on a one-element vector.
        @test typeof(sol.problem) <: GeometricEquations.LODEProblem
        @test sol isa GeometricSolutions.SolutionPODE
        @test GPD.plot_energy_error(sol; energy = ham) isa Figure
    end

    @testset "plot_solution with more than one degree of freedom" begin
        prob2 = CoupledHarmonicOscillator.lodeproblem(;
            timespan = (0.0, h * nsteps), timestep = h)
        sol2 = integrate(prob2, ImplicitMidpoint())
        @test length(sol2.q[0]) == 2
        @test NIP.plot_solution(sol2, nothing) isa Figure
        @test NIP.plot_solution(sol2, nothing;
            hamiltonian = CoupledHarmonicOscillator.hamiltonian,
            parameters = prob2.parameters) isa Figure
    end

    @testset "the error panel bridges a sample the log axis cannot take" begin
        # A representation that conserves its invariant to round-off hits an exact `0` repeatedly,
        # not only at `t₀` — the global Fourier fit of the perturbed pendulum does so at 22 of its
        # 101 samples. Masking those with `NaN` and keeping the full time vector, which is what
        # this did first, breaks the polyline at every one of them, and the panel comes out as
        # fragments and isolated dots instead of a curve. Dropping the sample from the *time*
        # vector as well is what bridges it, and asserted here rather than left to the eye,
        # because the difference between a fragmented panel and a whole one is invisible while
        # only `t₀` is zero.
        t = collect(0.0:1.0:6.0)
        err = [0.0, 1e-16, 0.0, 2e-16, 3e-16, 0.0, 1e-16]
        traj = Trajectory("round-off", t, [sin.(t)], [cos.(t)]; invariant_error = err)
        fig = NIP.plot_solution(traj)

        # `q`, `p`, error — the error panel is the last, and the only logarithmic one.
        ax_err = filter(x -> x isa Axis, fig.content)[end]
        @test ax_err.yscale[] === log10

        # One plot, carrying every plottable sample and nothing else: no `NaN` to break it, and
        # each surviving point still at its own time.
        @test length(ax_err.scene.plots) == 1
        points = ax_err.scene.plots[1][1][]
        @test length(points) == count(>(0), err)
        @test all(p -> isfinite(p[1]) && isfinite(p[2]), points)
        @test [p[1] for p in points] == t[findall(>(0), err)]
    end

    @testset "plot_theme" begin
        # The shared theme is something the caller applies, not something the extension installs.
        # Asserted because it is copied from `GeometricExamples/src/common.jl` by hand, and a figure
        # made with a theme that has quietly drifted is exactly the kind of difference nobody
        # notices until two of them sit side by side.
        @test NIP.plot_theme() isa Theme
        @test NIP.plot_theme().fontsize[] == 18
        @test NIP.plot_theme().Axis.xlabelsize[] == 22
        @test NIP.plot_theme().Axis.ylabelsize[] == 22
        @test NIP.plot_theme().Axis.xticklabelsize[] == 16
        @test NIP.plot_theme().Axis.titlesize[] == 20
        @test NIP.plot_theme().Lines.linewidth[] == 2
        @test NIP.plot_theme().Scatter.markersize[] == 10

        # And the figures build under it, which is how they are actually made.
        @test with_theme(NIP.plot_theme()) do
            NIP.plot_solution(sol, internal_values)
        end isa Figure
    end

    @testset "plot_convergence" begin
        hs = [0.1, 0.2, 0.4, 0.8]
        errs = [hs .^ 2, hs .^ 3]

        @test NIP.plot_convergence(hs, errs; labels = ["second", "third"]) isa Figure
        @test NIP.plot_convergence(hs, errs;
            labels = ["second", "third"],
            linestyles = [:solid, :dash],
            reference_orders = (2, 3),
            title = "test") isa Figure
        # Per-series step vectors, for a study where not every configuration ran everywhere.
        @test NIP.plot_convergence([hs, hs[1:3]], [hs .^ 2, hs[1:3] .^ 3];
            labels = ["a", "b"]) isa Figure
        # A series that failed at some steps must not take the whole figure down with it: a
        # logarithmic axis cannot plot a zero or a NaN.
        @test NIP.plot_convergence(hs, [[NaN, 0.0, 0.04, 0.16]];
            labels = ["partial"]) isa Figure
        @test NIP.plot_convergence(hs, [hs .^ 2]; labels = ["only"],
            reference_orders = ()) isa Figure

        @test_throws ArgumentError NIP.plot_convergence(hs, errs; labels = ["one label"])

        # A marked point is open: filled with the background. The first series has a point that
        # is not drawn before the marked one, so a mark that is not moved with its point shows.
        gap = [[NaN, 0.04, 0.16, 0.64], hs .^ 3]
        marked = NIP.plot_convergence(hs, gap; labels = ["a", "b"],
            unconverged = [[true, false, true, false], falses(4)])
        @test open_markers(marked) == [[false, true, false], falses(4)]
        @test open_markers(NIP.plot_convergence(hs, gap; labels = ["a", "b"])) ==
              [falses(3), falses(4)]
        # the open marker is drawn in the colour of its series
        a, b = convergence_series(marked)
        @test Makie.to_color(a.strokecolor[]) == Makie.to_color(a.color[])
        @test a.strokewidth[] > 0
        @test b.strokewidth[] == 0
        # and the legend shows that series with a filled marker
        entries = last(only(only(filter(c -> c isa Legend, marked.content)).entrygroups[]))
        marker = only(filter(e -> e isa MarkerElement, first(entries).elements))
        @test Makie.to_color(marker.attributes[:markercolor][]) == Makie.to_color(a.color[])

        @test_throws r"^ArgumentError: series \"b\" has 3 convergence marks against 4 errors" NIP.plot_convergence(
            hs, gap; labels = ["a", "b"], unconverged = [falses(4), falses(3)])
        @test_throws r"^ArgumentError: 1 vectors of convergence marks against 2 series" NIP.plot_convergence(
            hs, gap; labels = ["a", "b"], unconverged = [falses(4)])
    end

    @testset "figures from an archive" begin
        # Dictionaries and not `.jld2` files, because that is what `figures` takes: it composes
        # figures out of the archive's flat keys and knows nothing about how they were stored or
        # which study produced them. So this covers the renderer's whole contract without a solve.
        t = collect(0.0:1.0:4.0)
        series(f) = [f.(t)]
        solution = Dict{String, Any}(
            "kind" => "solution",
            "stem" => "harmonic-oscillator-vise-h1.0",
            "label" => "VISE",
            "problem_label" => "Harmonic oscillator",
            "timestep" => 1.0,
            "final_time" => 4.0,
            "dimension" => 1,
            "t" => t,
            "q" => series(sin),
            "p" => series(cos),
            "continuous_t" => t,
            "continuous_q" => series(sin),
            "hamiltonian_error" => [0.0, 1e-12, 2e-12, 1e-12, 3e-12],
            "reference_t" => t,
            "reference_q" => series(sin),
            "reference_p" => series(cos),
            "reference_substeps" => 40,
            "comparisons" => Dict{String, Any}(
                "Implicit midpoint" => Dict{String, Any}(
                "t" => t, "q" => series(sin), "p" => series(cos),
                "hamiltonian_error" => fill(1e-8, length(t)))))

        drawn = NIP.figures(solution)
        @test first.(drawn) == ["harmonic-oscillator-vise-h1.0"]
        @test last(only(drawn)) isa Figure

        # `windows` is the one-run-over-several-intervals case: a figure per window on top of the
        # whole-run one, each named by `window_stem`. The fractional window is the regression
        # guard — naming it used to raise `InexactError`, and so did the title.
        windowed = merge(solution, Dict{String, Any}("windows" => [2.0, 2.5]))
        figs = NIP.figures(windowed)
        @test first.(figs) == ["harmonic-oscillator-vise-h1.0",
            "harmonic-oscillator-vise-h1.0-t2",
            "harmonic-oscillator-vise-h1.0-t2.5"]
        @test all(pair -> last(pair) isa Figure, figs)

        # A global fit steps nothing, so its archive has no `"timestep"` and its title carries no
        # `Δt`. That absence is what lets these share one figure function with the stepped runs.
        stepless = copy(solution)
        delete!(stepless, "timestep")
        @test last(only(NIP.figures(stepless))) isa Figure

        # Where the problem has a closed-form solution the archive carries `exact_*` instead, and
        # that is the series drawn as the reference.
        exact = merge(solution,
            Dict{String, Any}("exact_t" => t, "exact_q" => series(sin),
                "exact_p" => series(cos)))
        @test last(only(NIP.figures(exact))) isa Figure

        convergence = Dict{String, Any}(
            "kind" => "convergence",
            "stem" => "harmonic-oscillator-convergence-nvi",
            "title" => "Neural against polynomial Galerkin",
            "timesteps" => [0.25, 0.5, 1.0],
            "labels" => ["S4R8Q16relu3", "CGVI(2)"],
            "linestyles" => ["solid", "dash"],
            "errors" => [[1e-6, 4e-6, 1.6e-5], [1e-3, 4e-3, 1.6e-2]],
            "reference_orders" => [2, 4])
        @test first.(NIP.figures(convergence)) == ["harmonic-oscillator-convergence-nvi"]
        @test last(only(NIP.figures(convergence))) isa Figure
        # an archive without the solver outcome, as `run_oga_seeds.jl` writes it, has no marks
        @test open_markers(last(only(NIP.figures(convergence)))) == [falses(3), falses(3)]

        # Each point whose return code is not `Success` is marked.
        outcome = merge(convergence,
            Dict{String, Any}(
                "retcodes" => [["Success", "MaxIters", "Success"], fill("Success", 3)],
                "failed_steps" => [[0, 4, 0], zeros(Int, 3)],
                "max_residuals" => [[1e-15, 1e-6, 1e-15], fill(1e-15, 3)]))
        @test open_markers(last(only(NIP.figures(outcome)))) ==
              [[false, true, false], falses(3)]

        # A configuration that failed at every step contributes no line, so it is named in the
        # title — the difference between an omission and a result.
        absent = merge(convergence,
            Dict{String, Any}("errors" => [[NaN, NaN, NaN], [1e-3, 4e-3, 1.6e-2]]))
        @test last(only(NIP.figures(absent))) isa Figure

        # The two schema keys are what make a run directory readable without a registry, so
        # neither is optional, and a kind this extension does not draw is refused rather than
        # guessed at.
        @test_throws ArgumentError NIP.figures(Dict{String, Any}("stem" => "x"))
        @test_throws ArgumentError NIP.figures(Dict{String, Any}("kind" => "solution"))
        @test_throws ArgumentError NIP.figures(
            Dict{String, Any}("kind" => "phase-portrait", "stem" => "x"))
    end
end
