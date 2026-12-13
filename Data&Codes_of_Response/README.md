# Response Data and Codes

**Three-dimensional gradients of polar order in a relaxor ferroelectric**

## Contents

1. [Overview](#overview)
2. [System requirements](#system-requirements)
3. [Comment and figure correspondence](#comment-and-figure-correspondence)
4. [Repository contents](#repository-contents)
5. [Running and checking the analyses](#running-and-checking-the-analyses)

## Overview

This package contains the data and analysis code supporting the response to the three reviewers in `Reviewer_response_Bai_JM_v2_CC_1208.docx`. It follows the organization of the manuscript's `Manuscript_DC` package: a main entry for each scientific analysis, its inputs, supporting source code, and numerical outputs.

Most analysis folders have the following layout:

```text
main.py       Run this analysis.
input/        Input data, fixed reference arrays and parameters.
src/          Scientific algorithms and local execution configuration.
output/       Numerical results and corresponding figures.
```

Numbered prefixes order the analysis folders by reviewer comment and figure sequence within each comment. The table below gives the corresponding comment and figure numbers. The coordinate-uncertainty analysis is supplied independently under Reviewer 2 and Reviewer 3, with separate physical copies of its inputs and code.

The PtTe₂ validation data originate from a separate study by our group and are not included in this release at this stage.

## System requirements

1. **Python.** Python 3.11 or later with NumPy, SciPy, pandas, Matplotlib, h5py, scikit-image, scikit-learn, statsmodels, Plotly, Pillow and tifffile. The tested versions are specified in the installation command below.
2. **Hardware.** All analyses run on a CPU. Run them sequentially. Gaussian-kernel and all-pair correlation calculations require several GB of available memory.
3. **Paths.** Keep the folder structure when transferring the package. The three MD analyses read the common input directory and write directly to their respective output folders. The other analysis entries use local inputs and a temporary working directory.

Run the following command in a terminal to install the tested Python libraries. Each `==` specifies the library version to install.

```text
python -m pip install numpy==2.3.5 scipy==1.16.3 pandas==2.3.3 matplotlib==3.10.6 h5py==3.15.1 scikit-image==0.25.2 scikit-learn==1.7.2 statsmodels==0.14.5 plotly==6.3.0 Pillow==12.0.0 tifffile==2025.10.4
```

## Comment and figure correspondence

| Reviewer | Comment | Analysis folder | Response figures |
|---|---:|---|---|
| 1 | 2 | `01_MD_simulation_result_analysis/01_Experimental_and_MD_polar_order_statistics` | R4 |
| 1 | 2 | `01_MD_simulation_result_analysis/02_Intradomain_POP_profiles_by_domain_size` | R5 |
| 1 | 2 | `01_MD_simulation_result_analysis/03_3D_nanodomain_organization_and_connectivity` | R6 |
| 2 | 4 | `01_Atomic_position_uncertainty_propagation` | R9 |
| 2 | 5 | `02_Effect_of_Gaussian_averaging` | R11, R12 |
| 3 | 2 | `01_Scan_distortions_error_analysis` | R14 |
| 3 | 2 | `02_Effect_of_specimen_drift_and_its_correction` | R15 |
| 3 | 3 | `03_Atomic_position_uncertainty_propagation` | R9 |
| 3 | 3 | `04_HAADF_and_model_atomic_column_consistency` | R17C |
| 3 | 5 | `05_Net_polarization_and_nanodomain_contributions` | R18, R19 |

## Repository contents

### Reviewer 1

#### MD simulation result analysis — Comment 2

**Folder:** [01_MD_simulation_result_analysis](Reviewer_1/01_MD_simulation_result_analysis/)

The three analyses for Figs. R4–R6 use the common [input/](Reviewer_1/01_MD_simulation_result_analysis/input/) folder. Each analysis has its own `src/` and `output/` folders. Run `python src/main.py` from the desired analysis folder.

The MD starting point is `pmnpt_polar.tiff`, which stores the mean polarization vector over the last 1,000 MD frames for each of the 100,000 B sites in the simulation box. The code uses the saved row mapping in `idx_zyx_matches.mat` to select the 36,979 sites on the experimental lattice and recomputes the occupied-site Gaussian average over the 3 × 3 × 3 neighborhood. The experimental field starts from the reconstructed atomic coordinates and Pb-cage indices in `Model_output_02_Final_model.mat`. The code computes each B-site displacement relative to its Pb-cage centroid and applies the experimental Gaussian average. The reviewed domain and core memberships are supplied in `PMN30PT_Domains.mat`, `growth_seeds.mat` and `Exp_structrual_data.mat`. `view_geometry.json` stores the display basis for R6.

#### Experimental and MD polar-order statistics — Fig. R4

**Folder:** [01_Experimental_and_MD_polar_order_statistics](Reviewer_1/01_MD_simulation_result_analysis/01_Experimental_and_MD_polar_order_statistics/)

Run `python src/main.py` to compare normalized polar-vector magnitudes, face-neighbor angles and domain sizes between experiment and MD. The code recomputes the cumulative distributions, summary statistics and connected orientational correlation from the reconstructed fields. Panel C uses occupied pairs separated by 1–12 lattice steps along the three lattice axes.

Key outputs are `manuscript_summary.csv`, `domain_statistics.csv`, `panel_d_connected_axis_correlation.csv`, `panels_bce_descriptive_statistics.csv`, `analysis_EXP.npz` and `analysis_MD.npz`. The historical `panel_d` filename refers to panel C of the current R4. The experimental and MD partitions contain 60 and 74 domains, respectively.

#### Intradomain POP profiles by domain size — Fig. R5

**Folder:** [02_Intradomain_POP_profiles_by_domain_size](Reviewer_1/01_MD_simulation_result_analysis/02_Intradomain_POP_profiles_by_domain_size/)

Run `python src/main.py` to calculate the grouped profiles from the reconstructed MD field, domain memberships and original core seeds. Distances are measured to each site's own core-voxel surface. The four groups contain 28, 28, 14 and 4 domains, using boundaries of 300, 600 and 1,000 sites. The code calculates the L1 magnitude of the local mean polar field and applies the original global 99th-percentile cap.

`point_inclusion_and_distance.csv` records the site inclusion and distance calculations. `default_POP_300_600_1000.csv` contains the grouped statistics; `displayed_statistics.csv` and `display_mask.csv` record the displayed portion. Group means pool retained sites, and the shaded spread is their sample standard deviation. Displayed bins require at least half the group's domains and at least two domains; the largest group is displayed through positive-distance shell 15, as in the released figure.

#### 3D nanodomain organization and connectivity — Fig. R6

**Folder:** [03_3D_nanodomain_organization_and_connectivity](Reviewer_1/01_MD_simulation_result_analysis/03_3D_nanodomain_organization_and_connectivity/)

Run `python src/main.py` to rebuild the domain geometry, face-sharing adjacency and interactive 3D comparison from the reconstructed fields and reviewed domain memberships. `neighbor_pairs_EXP_six_face.csv` and `neighbor_pairs_MD_six_face.csv` contain 234 and 381 pairs. `geometry_EXP.npz` and `geometry_MD.npz` contain the displayed geometry. Open `output/MD74_EXP60_synchronized.html` locally to inspect the two structures.

### Reviewer 2

#### Atomic-position uncertainty propagation — Comment 4, Fig. R9

**Folder:** [01_Atomic_position_uncertainty_propagation](Reviewer_2/01_Atomic_position_uncertainty_propagation/)

Run `main.py` to apply 1,000 coordinate perturbations to the deposited atomic model and propagate them through the fixed B-site/eight-Pb assignment and local averaging operator. The fixed random seed is 2026103005. The A-site Gaussian component standard deviation is 10.4 pm; the B-site mixture uses 7.7 and 18.1 pm with weights 0.30 and 0.70.

`realization_metrics.csv` and `ensemble_metrics.npz` contain the trial statistics. `example_realization_000.npz` contains the illustrated trial. `summary.json` reports the mean added vector RMSD, approximately 7.09 pm, and the 2.5th/97.5th percentiles, approximately 7.00/7.19 pm.

#### Effect of Gaussian averaging — Comment 5, Figs. R11 and R12

**Folder:** [02_Effect_of_Gaussian_averaging](Reviewer_2/02_Effect_of_Gaussian_averaging/)

Run `main.py` to recalculate the local-average fields and POP, the kernel-width series and polar–polar correlations, and the matched-cut 3D POP maps. Inputs comprise the atomic model, reference field/maps and the fixed comparison arrays. The 1.20 and 2.66 nm kernels used in R12 are part of the 16-kernel series.

`before_after_averaging.npz` contains the raw and original 3 × 3 × 3 averaged fields, their magnitudes, and the historical L1 and manuscript dot-product POP under explicit separate keys for R11. The recalculated averaged field is checked against the deposited field. `POP_comparison_data.mat` contains the kernel-dependent fields and POP. `kernel_series_summary.csv`, `F_series_curves.csv` and `fit_parameters_and_sensitivity.csv` contain the correlation statistics and fits. The deposited R11/R12 figures are in `output/` alongside the numerical results.

Fig. R12B compares the unsmoothed field and the fields averaged with the 1.20 and 2.66 nm kernels. Exponential fits to the selected local maxima of F(r) yield correlation lengths of 27.52, 35.51 and 40.46 Å, respectively. `output/Fig_R12B_Fr_data.csv` contains the three submitted curves, fitted-peak flags and envelopes. The workflow regenerates these quantities in `output/Fig_R12B_Fr_reproduced.csv`.

### Reviewer 3

#### Scan-distortion error analysis — Comment 2, Fig. R14

**Folder:** [01_Scan_distortions_error_analysis](Reviewer_3/01_Scan_distortions_error_analysis/)

Run `main.py` to analyze all 71 measured drift sequences. `0713C_Regied_shiftData.mat` contains five two-component shift samples per projection, in pixels. The code calculates time-linear fits, R² and the first-principal-component variance fraction.

`linearity_metrics.csv` contains per-projection statistics, `fitted_samples.csv` contains the fits and `summary.json` contains the population summary. The median combined R² is 0.992578 and the median PCA variance fraction is 0.997422.

#### Specimen drift and its correction — Comment 2, Fig. R15

**Folder:** [02_Effect_of_specimen_drift_and_its_correction](Reviewer_3/02_Effect_of_specimen_drift_and_its_correction/)

The inputs are the archived Pb-layer and B-site-layer comparison images and the final figure's SVG material. Run `main.py` to validate the image files and create the self-contained `output/slice_comparison.html`. The left and right sides show the reconstructions without and with drift correction. `output/Fig_R15.svg` retains the final figure artwork.

This item reproduces the presentation of the saved reconstruction slices. Regenerating the upstream drift correction and 3D reconstructions is outside the agreed scope of this package.

#### Atomic-position uncertainty propagation — Comment 3, Fig. R9

**Folder:** [03_Atomic_position_uncertainty_propagation](Reviewer_3/03_Atomic_position_uncertainty_propagation/)

Run this folder's `main.py` for the same 1,000-trial analysis described under Reviewer 2, Comment 4. Its inputs and scientific scripts are physically duplicated here so this response can be checked independently. The two copies use identical parameters and random streams.

#### HAADF and model atomic-column consistency — Comment 3, Fig. R17C

**Folder:** [04_HAADF_and_model_atomic_column_consistency](Reviewer_3/04_HAADF_and_model_atomic_column_consistency/)

This folder contains the collaborator's 2-D atom-column tracing and RMSD package (v1.0) for the positional-deviation histogram in panel C. Run `python run_all.py` from this folder. The driver runs image registration, column fitting, lattice-index pairing, RMSD calculation, and plot generation, then checks the results against `input/reference_results.json`.

The inputs include experimental HAADF-STEM projections 01 ([100]) and 05 ([001]), corresponding multislice reference images, A/B site templates and their lattice basis, and precomputed column-averaged projections of the reconstructed 3D atomic model. The calibrated sampling is 30.79 pm/pixel. The projection angles (Z, Y, X) are (0.02°, −47.04°, 0.44°) and (−0.03°, 44.84°, −0.51°), respectively.

The reference images are registered to the experimental images by intensity cross-correlation. A-site positions are fitted in 9 × 9 pixel windows. Successful A-site peaks are subtracted over 11 × 11 pixels, and B sites with four successfully fitted A neighbors are fitted in 5 × 5 windows. Accepted sites are paired to the projected model by lattice identity. Each projection uses one rigid alignment for A and B columns together.

`output/paired_deviations.csv` contains the individual deviations and `output/rmsd_summary.csv` summarizes each projection and the pooled results. The pooled RMSDs are 20.14 pm for Pb columns (2,627 pairs) and 22.19 pm for B-site columns (1,806 pairs). The 5 pm histogram is `output/figure_C_positional_deviations.png`, with SVG and PDF versions alongside it. Each run writes `output/verification.json` and `output/run_manifest.json`. The check requires exact pair counts and RMSD agreement within 10⁻⁶ pm.

#### Net polarization and nanodomain contributions — Comment 5, Figs. R18 and R19

**Folder:** [05_Net_polarization_and_nanodomain_contributions](Reviewer_3/05_Net_polarization_and_nanodomain_contributions/)

Run `main.py` to calculate the net polarization proxy, the mean vectors of the 60 nanodomains, and the domain/interface contributions from the supplied local field and reviewed domain membership. The conversion factor is 0.3079 × 258 from reconstruction-pixel displacement to μC cm⁻².

`domain_summary.csv` contains the per-domain vectors and magnitudes; `region_summary.csv` contains the domain/interface decomposition; `summary.json` contains the volume statistics. The net magnitude is 18.84 μC cm⁻² and the mean local magnitude is 56.08 μC cm⁻². The domain and interface contributions along the net direction are 16.23 and 2.61 μC cm⁻², respectively.

## Running and checking the analyses

1. Install the Python libraries using the command in [System requirements](#system-requirements). From an MD analysis folder, run `python src/main.py`. From the R17C analysis folder, run `python run_all.py`. From the remaining analysis folders, run `python main.py`.
2. The MD entries read the shared input directory and save results directly to their respective `output/` folders.
3. Entries that use `main.py` at the analysis folder root support `python main.py --check-inputs` for input integrity. The bundled checksums are recorded in each entry's `src/workflow.json`.
4. Successful runs of those entries write `output/verification.json` and `output/run.log`. R17C writes its own verification report and run manifest.
5. Files named `Fig_Rxx_response.png` are the figures extracted from the authoritative revised response. Regenerated analysis figures and numerical tables are saved alongside them. The fixed response figures retain the authors' final editorial layout.

The reorganized entries were checked from their deposited inputs on 9 December 2026. Numerical verification and the scope of each module are recorded above; R15 is a saved-image presentation check. Original scientific inputs, domain assignments and statistical definitions are preserved.
