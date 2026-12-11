# Ag(100) at oblique incidence

`ag100_theta12_phi30.npz` holds the data needed to evaluate the reference
intensities of `TensorLEEDCalculator` for a TensErLEED reference calculation
of Ag(100) at `BEAM_INCIDENCE = THETA 12, PHI 30` (`THEO_ENERGIES = 45 300 3`,
`LMAX = 6-11`, 10 beams). It is used by `tests/test_oblique_incidence.py`.

Arrays:

- `energies`, `v0r`, `v0i`: kinetic energies, real inner potential per
  energy and imaginary inner potential, all in Hartree, from the tensor file.
- `ref_amps`: complex reference amplitudes, shape (energies, beams).
- `beam_indices`: (h, k) of the beams in calculator order.
- `reciprocal_unit_cell`: as `TensorLEEDCalculator.reciprocal_unit_cell`
  (atomic units).
- `theta_deg`, `phi_deg`: incidence angles in degrees.
- `theo_energies`, `theo_intensities`: the `OUT/THEOBEAMS.csv` of the same
  reference calculation (incident energy in eV; zero for beams that have
  not emerged), columns in the same beam order.

Production: the reference calculation was run with `viperleed calc` (TensErLEED
backend, tensors kept). A one-off script then read `Tensors_001.zip` with the
plugin's `setup_tl_calculator` (which uses `read_tensor_zip` and
`process_tensors`) and stored the calculator's `ref_calc_params`, `ref_amps`,
`beam_indices` and `reciprocal_unit_cell`, together with THEOBEAMS, in a
compressed npz. The tensor file itself is not committed.
