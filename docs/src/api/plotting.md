# Plotting

```@autodocs
Modules = [NonlinearIntegrators]
Pages = ["/src/plots.jl"]
```

The figure functions live in the `Diagnostics` submodule rather than at the top level, because
`plot_solution` and `plot_convergence` are names `GeometricProblems` already exports — see the
`NonlinearIntegrators.Diagnostics` docstring below.

The methods behind these are in the `NonlinearIntegratorsPlots` extension, and `docs/Project.toml`
carries no Makie backend, so what is rendered here is the interface each one promises.

```@autodocs
Modules = [NonlinearIntegrators.Diagnostics]
```
