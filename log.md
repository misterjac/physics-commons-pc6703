# Work log · 9 December 2026

1. Read the official task, references and the existing solution by Denis Titov (#373). Selected the open transport issue after comparing the scope of his local realizability theorem.
2. Derived the homogeneous-in-energy phase-volume balance in a general time-dependent chart. Used one local divergence to construct all gravitational and velocity energy-face fluxes.
3. Implemented shared-face upwinding, positive capacity updates, bounded entropy reconstruction and a continuum cap fallback. Added a shape-retaining rule to preserve exact moment input outside finite tile polytopes.
4. Checked a nonaxial cap, all three spatial and momentum coordinates, open spectral boundaries, angular transport, exact endpoint budgets, unequal-capacity Pauli-blocked exchange and analytic FLRW redshift.
5. Compared pressure and third moments against a finite-energy radiating sphere and against actual angle and velocity profiles from two Garching stellar simulations. Recorded the limitations of energy-integrated data and the largest failure of the local closure.

12 December 2026. Reproduced the reviewer’s near-saturation failure. Switched to the smaller mass via complementation, stabilized the cap moments, and validated both analytic and integrated witnesses. Repeated the two-step example and added the 0.999 oblique-cap transport regression.

13 December 2026. Reproduced the growing polar error in the original two-grid calculation. Changed both angular face rules, removed angular finite differences and replaced the interior mask by a full-sphere comparison to a canonical energy derivative. Added a third resolution, a separate check of both polar rings, a higher-order quadrature cross-check and a rerun of the six programs including the two archived stellar profiles. [Review](https://github.com/OpenRSI-Foundation/physics-commons/issues/451#issuecomment-7661117694) · [Commands and results](trace/revision-2.json)
