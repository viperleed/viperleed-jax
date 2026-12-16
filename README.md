
# `viperleed-jax`

`viperleed-jax` is a plugin for the `viperleed.calc` Python package. It
computes tensor-LEED intensities on the fly with
[JAX](https://docs.jax.dev), which allows gradient-based structure
optimization and GPU acceleration. The `viperleed.calc` repository is
available under <https://github.com/viperleed/viperleed>.

ViPErLEED is an open-source package for quantitative low-energy electron
diffraction [LEED-*I*(*V*)]. Information on all parts of the ViPErLEED project
can be found at <https://www.viperleed.org>.

## Installation
`viperleed-jax` needs Python 3.11 or later and, at the moment, the
`viperleed-jax-plugin` branch of `viperleed`:

```console
python -m pip install "viperleed @ git+https://github.com/viperleed/viperleed.git@viperleed-jax-plugin"
git clone https://github.com/viperleed/viperleed-jax.git
python -m pip install -e ./viperleed-jax joblib
```

See the documentation for details and for GPU support.

## Documentation
<https://www.viperleed.org/projects/viperleed-jax/>

## Reporting bugs
The preferred method of contacting the developers is via GitHub issues.
