# Other Integrators

The integrators whose ansatz is a symbolic expression, a spline with free knots or a fixed basis of
extreme-learning-machine features, and the explicit splitting of a sum of ridge functions into
their exact flows.

```@autodocs
Modules = [NonlinearIntegrators]
Pages = [
    "/vise/vise_basis.jl",
    "/vise/vise.jl",
    "/free_knot/free_knot_spline.jl",
    "/elm/temporal_elm_basis.jl",
    "/elm/temporal_elm.jl",
    "/splitting/ridge_splitting.jl",
]
```
