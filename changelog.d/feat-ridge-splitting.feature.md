- **Add `RidgeSplitting`, an explicit symplectic integrator for a Hamiltonian that is a finite sum
  of ridge functions `ϕᵢ(wᵢᵀ z)`, separable or not.** `RidgeSplitting(W, dϕ, splitting)` composes
  the exact shear flows of the ridges with a splitting method of GeometricIntegrators.jl,
  `Strang()` by default or `TripleJump()` for order four. It is explicit, symplectic in `(q, p)`
  and nonlinear in its parameters, and every polynomial Hamiltonian is a finite sum of ridges.
  GeometricIntegrators.jl becomes a dependency, for its splitting methods.
