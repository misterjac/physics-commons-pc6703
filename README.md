# PC-6703 · Relativistic spectral neutrino transport with a bounded angular occupation

Advance four moment components per spatial-energy cell. One angular witness supplies the pressure and third moment. Conservative phase-volume fluxes preserve filled and empty states, including gravitational and velocity-induced transport between comoving energy bins. A shape-retaining branch handles even a sharp oblique angular cap outside the fixed-tile moment domain.

[Equations, theorem and scope](proof.md) · [Two-step moment interface](moments.py) · [Audit](audit.md) · [Work log](log.md) · [Official task](https://openrsi.foundation/openrsi-physics/#commons/p/PC-6703)

The rational test requires only Python. The other programs use NumPy and SciPy.

```sh
python3 -I -B verify.py
python3 -B independent.py
python3 -B moments.py
python3 -B cap_stream.py
python3 -B redshift.py
python3 -B benchmarks.py
```

For the two archived angular tests, obtain angular_quantities_nue_61ms_11Msun.dat, velocity_61ms_11Msun.dat, angular_quantities_nue_280ms_15Msun.dat, and velocity_280ms_15Msun.dat from the Garching Core-Collapse Supernova Archive. Place all four in the same folder and pass its path to benchmarks.py. The script verifies their hashes. The 61 ms snapshot is the 11.2 solar-mass progenitor, whose archive filenames use “11Msun.” [Original data and definitions](https://wwwmpa.mpa-garching.mpg.de/ccsnarchive/data/Tamborra2017/)

[Exact tests](check_output.txt) · [3D transport and geometric convergence](independent_output.txt) · [Continuum cap step](cap_output.txt) · [Two-step four-component run](moments_output.txt) · [FLRW refinement](redshift_output.txt) · [Spectral sphere and stellar angular errors](benchmark_output.txt) · [Tool log](trace/tools.json) · [Licenses](LICENSE.md)

Near full occupation the reconstruction uses the complementary vacancy. The moments.py run includes the 0.999 oblique cap through advance, a four-component residual check, the outgoing CFL test and a boundary-corrected particle budget. [Regression output](moments_output.txt)

The [polar-face quadrature](proof.md#angular-face-integration-through-polar-rows) integrates the regular tangent components in colatitude and azimuth. Run `independent.py` for the whole-sphere and separate north/south tests on three grids, including the 12³ × 18 × 24 calculation. [Error table](audit.md) · [Second revision runs](trace/revision-2.json)
