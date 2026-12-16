# DEnoising SPEctRA in pyThon with wavElets (DESPERATE)

DESPERATE is a Python library for processing and denoising NMR spectra

## Continuation
I will attempt to maintain DESPERATE here as a continuation of rschurko/DESPERATE.

## Requirements
- Python 3.10 or newer (tested with 3.13)
- NumPy, SciPy, matplotlib, PyWavelets

The example scripts in `Experimental Datasets/` and `simulations/` also use nmrglue and
tabulate; the library itself does not.

## Installation
DESPERATE is not on PyPI yet. Clone the repository and put its `src` folder on the Python path:

```python
import sys
sys.path.insert(0, "/path/to/DESPERATE/src")

from desperate import processing, wavelet
from desperate.io import load_fid
```

Scripts written for earlier versions keep working unchanged: add the repository's `functions`
folder to the path and `import functions as proc`, `import wavelet_denoise as wave`,
`import simpson`, as before.

## Features
The code is in `src/desperate/`, one module per topic:

- `io`: read TopSpin data (`load_fid` for 1D fid, `load_ser` for 2D ser, `read_acqus`) and build
  referenced frequency axes (`freq_axis_f2`, `freq_axis_f1`)
- `processing`: zero-filling, apodisation, Fourier transforms, phasing, automatic phasing (to
  second order), SNR, signal regions and polynomial baseline correction (`baseline_poly`)
- `wavelet`: stationary wavelet denoising; `wavelet_denoise` and `wavelet_denoise2` for 1D and
  2D spectra
- `denoise`: Cadzow and PCA denoising
- `cpmg`: (W)CPMG echo trains: `coadd` with optional echo alignment by cross-correlation,
  T2 and saturation-recovery fits
- `relaxation`: regularised multi-exponential inversion (`rmea1d`, `rmea2d`), L-curve, pore size
- `mqmas`: MQMAS shearing (`mqproc`) and the isotropic F1 axis (`fiso`)
- `pureshift`: TSE-PSYCHE pure-shift processing
- `simpson`: reading and processing SIMPSON simulations
- `simulate`: simulated J-coupled spectra
- `plotting`: contour and MATLAB-style mesh plots, 2D plots, and a manual phasing widget
- `functions`: every function under its original name, for code written for `functions.py`

Example 1D and 2D simulated and experimental datasets with processing scripts are included in
`simulations/` and `Experimental Datasets/`.

## Citing
If you use DESPERATE please cite the following:
A.R. Altenhof, H. E. Mason, and R.W. Schurko, 2022. DESPERATE: A Python Library for Processing and Denoising NMR Spectra. J. Magn. Reson. 346, 107320 DOI:10.1016/j.jmr.2022.107320

## Creators
- Harris Mason
- Adam Altenhof
- Rob Schurko

## Contact
Please contact adamaltenhof@gmail.com with any quesitons, feedback, or suggestions.

## Support
This software was supported (in part) by the National Science Foundation Chemical Measurement and Imaging Program, with partial co-funding from the Solid State and Materials Chemistry Program (NSF-2003854).

## License
MIT, see LICENCE.txt.

`rmea1d` and `rmea2d` in src/desperate/relaxation.py are adapted from the RMEA package (Simple MATLAB and
Python Scripts for Multi-Exponential Analysis), © 2024 Technical University of Denmark,
by Armin Afrough, Rasoul Mokhtari and Karen L. Feilberg, and are distributed under the
3-Clause BSD License in LICENSES/RMEA-BSD-3-Clause.txt. If you use them, please also cite:
A. Afrough, R. Mokhtari, and K. L. Feilberg, 2024. Simple MATLAB and Python Scripts for
Multi-Exponential Analysis. Magn. Reson. Chem. DOI:10.1002/mrc.5453

[//]: # ()
