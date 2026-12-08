# From atomic shear response to guided waves in lithium niobate

How much does atomic relaxation matter when predicting an ultrasound spectrum? This study estimates the piezoelectric shear coefficient $e_{15}$ of lithium niobate from GPAW Berry phases, substitutes it into a guided wave model, and compares the predicted modes with eight published laser ultrasound scans.

![Fixed-ion and relaxed-ion modes overlaid on the same ultrasound spectrum, with support comparisons for all eight scans](docs/guided-waves.png)

The 350 eV calculation gives **−0.050 C/m² with fixed ions** and **3.399 C/m² with relaxed ions**. The relaxed-ion model had higher spectral support in **all eight scans** after fitting thickness separately for each model on the low-wavenumber band. Its improvement on the unused band was **0.124–0.410** on the reported log-support scale. Using ungated data and a narrower evaluation band also improved support in all eight scans.

## Run the study

Use Python 3.11 or newer. From the repository root:

```sh
python -m pip install -r requirements.txt
python measurements.py
python study.py
```

The download is about 109 MB. Both the downloader and the study verify each scan against its pinned SHA-256. If you already have the eight original MAT files, skip the download and run `python study.py --data-dir /path/to/scans`.

The main workflow reduces the included GPAW phase records before processing the scans. It writes per-scan thicknesses and support to `output/support.csv`, coefficients and settings to `output/results.json`, and the figure to `output/guided-waves.png`. An alternate spectral reduction can be run separately:

```sh
python study.py --reduction raw --evaluation-band 9.25 14.8 --output output/raw
```

## From polarization to spectra

1. **Calculate the proper shear response.** Combine electronic Berry phases with the ionic contribution in reduced lattice coordinates. Align each strained phase to its unstrained branch, then take the centered derivative across engineering shear $\gamma_{xz}=\pm0.008$ using the unstrained lattice to convert back to Cartesian polarization. The fixed calculation uses the affinely strained crystallographic coordinates. The relaxed calculation uses coordinates relaxed separately at each fixed lattice. [Proper piezoelectric response method](https://arxiv.org/abs/cond-mat/9903137)
2. **Transfer the coefficient to the plate.** Replace the crystal-frame $e_{15}$ entries and their symmetry partners, then rotate the piezoelectric tensor back to the 128° Y-cut. Keep the other material parameters at their published values. Compute the modes of a traction-free plate with open/open (OO), open/short (OS), or short/short (SS) electrical faces using a Legendre–Galerkin method.
3. **Compare predictions on a separate wavenumber band.** Demean the laser traces using the pre-trigger samples, apply a spatial Hann window, and Fourier transform in space and time. The default also applies a tapered time gate based on propagation speeds of 0.5–7 km/s. At each scan, fit thickness over 0.500–0.510 mm on 2.25–8.0 rad/mm. Sample the resulting modal predictions on a common visibility mask above 8.0 rad/mm. The right panel reports mean `log(1 + amplitude / scale)`, where the scale is the spectrum's 95th percentile within the analyzed wavenumber range.

The results compare the documented plate and measurement settings. They test the effect of transferring one coefficient and do not constitute a fit of the full elastic, dielectric, and piezoelectric tensor. The spectral support is a measure of how closely the predicted modes follow the measured ridges. It is specific to these scans and preprocessing choices. The left panels show the same short/short spectrum with the two predictions overlaid.

## Recompute the electronic calculations

The six GPAW calculations were repeated with GPAW 25.1.0, PAW setups 24.11.0, and ASE 3.24.0 on Linux. They use PBE, a 350 eV plane-wave cutoff, a 2 × 2 × 2 Γ-centered mesh and the included crystallographic and pre-relaxed structures. With GPAW and its setups available, run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 recompute_gpaw.py --output output/gpaw
python study.py --coefficients output/gpaw/coefficients.json --output output/fresh
```

The first command recalculates the electronic phases at the supplied coordinates and saves the SCF logs, sampled gaps, and maximum forces. The supplied relaxed geometries came from fixed-cell BFGS calculations with a 0.015 eV/Å force target. The recomputation uses those geometries directly. [GPAW documentation](https://gpaw.readthedocs.io/)

## Sources and credit

- The ultrasound measurements are from Kiefer, Watzl, Burgholzer, Ryzy, and Grünsteidl, *Journal of Applied Physics* **137**, 114502 (2025). The eight source scans are available under CC BY 4.0. The figure here uses a new Fourier reduction and modal overlays. [Article](https://doi.org/10.1063/5.0250494) · [Measurement deposit](https://zenodo.org/records/13828765)
- The published material parameters in `data/material.json` come from Kiefer and Grünsteidl's GEW piezo plate v1.1.1. The accompanying ISC notice is in `data/ISC-LICENSE.txt`. [Software deposit](https://zenodo.org/records/15066462)
- The crystallographic starting coordinates are from the Hsu et al. X-ray refinement, deposited as the public-domain COD entry 2101845. [Structure file](https://cod.psdi.ac.uk/2101845.cif)

## Software license

The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner.

The material parameters in `data/material.json` retain the [upstream ISC license](data/ISC-LICENSE.txt). The public-domain COD structure in `data/crystal/2101845.cif` carries its original attribution to Hsu et al. The ultrasound scans are licensed under CC BY 4.0.
