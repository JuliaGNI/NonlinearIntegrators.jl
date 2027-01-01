- **Add `RidgeSplitting`, an explicit symplectic integrator for a Hamiltonian that is a finite sum
  of ridge functions `ϕᵢ(wᵢᵀ z)`, separable or not.** `RidgeSplitting(W, dϕ, splitting)` composes
  the exact shear flows of the ridges with a splitting method, `Strang()` of
  GeometricIntegratorsBase.jl by default, or for example `TripleJump()` of GeometricIntegrators.jl
  for order four. It is explicit, symplectic in `(q, p)` and nonlinear in its parameters, and every
  polynomial Hamiltonian is a finite sum of ridges.
