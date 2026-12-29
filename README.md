
# `viperleed-jax`

`viperleed-jax` is a plugin for the `viperleed.calc` Python package. It
computes tensor-LEED intensities on the fly with
[JAX](https://docs.jax.dev), which allows gradient-based structure
optimization and GPU acceleration. The `viperleed.calc` repository is
available under <https://github.com/viperleed/viperleed>.

ViPErLEED is an open-source package for quantitative low-energy electron
diffraction [LEED-*I*(*V*)]. Information on all parts of the ViPErLEED project
can be found at <https://www.viperleed.org>.

## Installation and use
`viperleed-jax` needs Python 3.11 or later. Install it in the same Python
environment as `viperleed` (version 0.16.0 or later), e.g., with
`python -m pip install viperleed-jax`. `viperleed` finds it automatically:
`viperleed-jax` registers itself as a plugin via entry points (group
`viperleed.plugins`). Plugins can be disabled with the `--no-plugins`
command-line option of `viperleed`.

`viperleed-jax` provides a search backend for `viperleed.calc`. Select it in
the `PARAMETERS` file with
```
BACKEND search = viperleed-jax    ! also: jax, vlj
```
All other steps (e.g., the reference calculation, which produces the tensors
that `viperleed-jax` needs) still use their usual backends (TensErLEED by
default). With the `viperleed-jax` search backend:
- No delta amplitudes are needed: amplitude changes are computed on the fly
  from the tensors. Ranges in `RUN` (e.g., `RUN = 1-3`) and the default `RUN`
  skip the `DELTA-AMPLITUDES` section (2); if you list section 2 explicitly,
  it is skipped with a warning.
- The search also computes the *R* factor of the best structure: `viperleed`
  does not run superpos and the *R* factor (sections 31 and 12) after it.
  These sections cannot be requested on their own (e.g., `RUN = 31`).
- `viperleed-jax` has no error calculation. The core one (section 5)
  cannot follow a `viperleed-jax` search in the same run, as it needs the inner
  potential shift from a TensErLEED *R* factor: run it separately, with
  `RUN = 5`.
- As for the TensErLEED search, `viperleed` runs the search once for each
  block of the `DISPLACEMENTS` file, and repeats loops of blocks. Each block
  starts from the result of the previous one. If a search finds nothing better
  than its start, the start is kept, with a warning. The `DISPLACEMENTS` file
  is read with the new `DISPLACEMENTS` parser of `viperleed`
  (`viperleed.calc.files.new_displacements`). `OFFSETS` are left to
  `viperleed`, which applies them once per run, for all search backends.
- Calculations with multiple structural domains are not supported.
- `MAX_TL_DISPLACEMENT` is checked by `viperleed` after each search block, as
  for the TensErLEED search (e.g., a new reference calculation runs, then the
  search continues with the new tensors), not during the search.
- The intermediate results of each optimizer (`POSCAR_*_intermediate`,
  `VIBROCC_*_intermediate`, `*_history.npz`) and the tree views of the
  parameter space (`parameter_space_*.pdf`, if `graphviz` is installed) are
  stored in `SUPP`.
- The `multiprocessing` start method is set to `spawn`, unless another one
  was already selected (forking after JAX started may deadlock).

### Parameters
The following parameters can be added to the `PARAMETERS` file. They are used
only if the `viperleed-jax` search backend is selected (otherwise they are
ignored with a warning). Each of them may be given on several lines.

- `VLJ_ALGO` (alias `VLJ_ALGORITHM`): the optimization algorithm(s), one or
  two of `CMAES`, `SLSQP`, `LBFGSB`, and `BFGS`. With two, the second one
  starts from the best structure found so far. Default:
  `VLJ_ALGO = CMAES, SLSQP`. With an
  algorithm as a flag, set its options as comma-separated `option value`
  pairs:
  - `CMAES`: `pop` (population size, default 30), `max_gens` (alias `gens`,
    maximum number of generations, default 200), `ftol` (alias `tol`,
    convergence threshold on the standard deviation of the best *R* over the
    last `convergence_gens` generations, default 1e-3), `convergence_gens`
    (default 5).
  - `SLSQP`, `BFGS`: `grad` (use gradients from automatic differentiation
    rather than finite differences, default `True`). `grad_damping` is
    deprecated and has no effect.
  - `LBFGSB`: `grad`, as for `SLSQP`. Prefer it to `BFGS`, which may leave the
    ranges of the parameters.

  ```
  VLJ_ALGO = CMAES, BFGS
  VLJ_ALGO CMAES = pop 50, gens 100, ftol 1e-4
  VLJ_ALGO SLSQP = grad False
  ```
- `VLJ_BATCH`: batch sizes for parallelizing over `energies` and `atoms`.
  Larger batches are faster but need more memory; `-1` (default) means all.
  ```
  VLJ_BATCH = energies 26, atoms 20
  ```
- `VLJ_CONFIG`: comma-separated `option value` pairs:
  - `precondition` (default `True`): precondition the second algorithm with
    the covariance matrix estimated by CMA-ES.
  - `recalc_ref_t_matrices` (default `False`): recalculate the t-matrices of
    the reference structure instead of using those of the tensors.
  - `t-leed-l_max` (alias `lmax`, default `-1`): angular-momentum cutoff of
    the tensor-LEED calculation; `-1` uses the one of the reference
    calculation.
  - `use_symmetry` (default `True`): use symmetry to compute t-matrices and
    propagators.
  - `occ_norm` (`mirror`, default, or `project`): how occupations whose sum
    exceeds 1 are brought back.
  - `preoptimize_v0r` (default `True`): pre-optimize the inner-potential
    shift before the main optimization.

  ```
  VLJ_CONFIG = precondition False, recalc_ref_t_matrices True
  ```

The values are stored in `rpars.backend_settings['viperleed-jax']` (see
`viperleed_jax.plugin.parameters.get_settings`).

For GPU support, see the documentation.

## Documentation
<https://www.viperleed.org/projects/viperleed-jax/>

## Reporting bugs
The preferred method of contacting the developers is via GitHub issues.
