# pch-quad

Computes the theoretical photon counting histogram (PCH) of a single fluorescent
species from the brightness and number given by a number-and-brightness (B&N)
analysis. The average over the PSF is a one-dimensional numerical integral
(`scipy.integrate.quad_vec`).

## Usage

Requires Python 3 with `numpy`, `scipy` (1.4 or later) and `pandas`. Tested with
Python 3.13 and scipy 1.18.1.

To get one curve from known parameters:

```python
from pch_quad import pch

k, freq = pch(eps=20.0, n_R=1.5, bkg=20.0, n_frames=10000)
```

| Parameter  | Meaning                                                           |
|------------|-------------------------------------------------------------------|
| `eps`      | B&N brightness, photons per molecule per time bin                 |
| `n_R`      | B&N number of molecules                                           |
| `bkg`      | Poisson background (dark counts + fast free dye), photons per bin |
| `n_frames` | number of time bins in the measurement                            |

To analyse measured data, put `essential_data.csv` in the working directory, set
the column names and backgrounds in `CONDITIONS` at the bottom of `pch_quad.py`,
and run

```
python pch_quad.py
```

The CSV has the time in the first column and the photon counts of one condition
in each further column. The script prints `eps` and `n_R` with 95% confidence
intervals and chi^2, and writes the model curve of each condition to
`pch_<condition>.csv`.

To run the checks: `python test_pch_quad.py`.

## Method

1. B&N analysis:
   `eps = (var - mean) / (mean - bkg)`, `n_R = (mean - bkg) / eps`.
2. One molecule in the reference volume V0. With the axes scaled so that the 3D
   Gaussian PSF is `W = exp(-rho^2)`, and V0 the sphere `rho < R`,

   ```
   p(k; 1) = (3 / R^3) * Integral_0^R rho^2 Poisson(k; eps0 exp(-rho^2)) d(rho)
   eps0 = eps / gamma,   gamma = 2^(-3/2)
   ```

   `rho^2` is the volume element of a homogeneous solution, and `gamma` follows
   from the PSF. Neither may be adjusted to fit the data.
3. The number of molecules in V0 is Poisson distributed. The distributions for
   0, 1, 2, ... molecules are successive convolutions of `p(k; 1)`.
4. Convolution with the Poisson background, then multiplication by `n_frames`.

V0 is a computational device. It must only be large enough: the default
`L_MAX = R^2 = 12` is converged, whereas 6 is too small.

## Assumptions

- One species with a single brightness, in a homogeneous solution.
- One-photon excitation with a 3D Gaussian detection profile.
- The background is Poisson distributed.
- Molecules do not move within a time bin. If the bin is not short compared with
  the diffusion time, `eps` and `n_R` are apparent values: motion lowers `eps` and
  raises `n_R` by the same factor. The curve still has the measured mean and
  variance, but its shape is then an approximation.
- The bootstrap treats time bins as independent. If the bin is short compared with
  the diffusion time, the confidence intervals are too narrow.

Because `eps` and `n_R` come from the mean and variance of the same data, the model
always reproduces those two. Only the shape of the histogram tests the model.

## Differences from `pch_analysis.py`

- The PSF average uses adaptive quadrature in `rho` instead of a 4000-point
  midpoint grid. The model is the same.
- Multi-component models are removed.
- Expected frequencies use the actual number of time bins, not a fixed number.
- `pch` warns if probability is lost above `MAX_PHOTON`.
- chi^2 includes empty bins and the high-count tail, and merges bins with a low
  expected count. Its values are not comparable with those of `pch_analysis.py`.
