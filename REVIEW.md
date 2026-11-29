# DEBISim2 code review

- **Date:** 2026-11-27
- **Commit reviewed:** `e3f0627` (working tree; `uv.lock` modified, `deps/Gpufit_build/` untracked)
- **Scope:** correctness, programming practice, physical/numerical correctness
- **Method:** static reading only. Nothing was executed, built or installed. Library behaviour was checked against the sources in the repo's `.venv` (NumPy 2.2.6, scikit-image 0.26.0, SciPy 1.17.1).
- **Conventions:** items are cited as section letter + number (e.g. `B-12`). `[INFERENCE]` marks a conclusion derived by reasoning rather than read directly off the code. Paths are relative to the repo root.

| Section | Covers |
|---|---|
| A | Physics core: forward model, attenuation data, BHC, scatter, decomposer, reconstruction (`lib/forward_model/`, `lib/decomposer/`, `lib/misc/ctlib.py`, `lib/misc/fdlib.py`) |
| B | Pipeline, dataset generator, I/O, DICOM, entry scripts (`src/`, `run_*.py`, `scripts/`, `lib/misc/util.py`) |
| C | Bag generator, voxelizer, STL loader (`lib/bag_generator/`, `lib/misc/stl_loader.py`) |
| D | Tests, packaging, Docker/CI, configs, `deps/gpufit`, docs |

## Summary

Only one path through the code base is internally consistent: the 3D parallel-beam chain built by `create_parallel_scanner`. Every other scanner template and most auxiliary entry points either crash on first use or produce wrongly scaled output. The working path still has physics defects in the noise model, the detector model and the ground truth.

**Sound**
- Klein–Nishina basis, `(60/E)³` photoelectric basis and the HU formula (`lib/misc/ctlib.py:102-122`).
- All 13 spectra in `include/spectra/` sum to 1 and are indexed from 10 keV consistently.
- The HU water reference is energy-weighted, matching the forward model (`mu_database_handler.py`, `_energy_weighted_lac`).
- FBP normalisation `π/(N·ds²)` and the mm/cm chain (`self.scale=0.1`, ×10 before FBP, `img_scale=1`) for `create_parallel_scanner`.
- Reference Z_eff files are self-consistent with an electron-fraction power law, n=3.0 (salt 15.19, water 7.43 reproduce by hand).

**Highest-impact defects**
1. Poisson noise is drawn on gain- and energy-scaled signal, not photon counts (`A-1`, `B-10`).
2. Forward model is energy-integrating; BHC and decomposer are photon-count weighted (`A-2`, `B-9`).
3. Ground-truth PE / Z_eff / LAC2 images omit liquids (`B-2`).
4. Unit scaling is wrong for every scanner not built by `create_parallel_scanner` (`B-1`, `A-4`).
5. mm and voxels are mixed in the 3D bag; objects are placed outside the exported slab (`C-5`, `C-6`).
6. Label collisions in the bag generator (`C-7`, `C-8`).
7. 2D bag creator and `ImageVoxelizer3D` do not run on the locked NumPy 2 / scikit-image 0.26 (`C-1`–`C-4`).
8. Scatter simulator is not physically valid and its output is discarded anyway (`A-3`, `B-19`).
9. Reconstruction is rotated one view step relative to ground truth (`A-7`, `B-12`).
10. A clean clone cannot be installed, built or tested (`D-1`–`D-4`, `D-6`).

## Suggested fix order

1. Fix the noise model (`A-1`, `A-8`) and use `S(E)·E` weights in the BHC and decomposer (`A-2`).
2. Fix the liquid ground-truth assignment (`B-2`) and label allocation (`C-7`, `C-8`).
3. Make one place own the unit conversion: drop `img_scale` and the template `mu_w` (`B-1`); convert bag sizes from mm (`C-5`, `C-6`, `C-25`).
4. Remove the view reversal and its compensating flip (`A-7`).
5. Replace star imports with explicit ones, add a seed, stop suppressing warnings (`B-25`, `B-28`, `B-53`, `C-26`).
6. Correct the material data (`A-5`) and unify the Z_eff definition (`A-6`).
7. Delete or quarantine scatter, FreeCT, 2D and legacy code until repaired (`A-3`, `A-11`, `A-16`, `B-26`, `C-36`).
8. Replace tautological tests with a CPU round-trip: known phantom → sinogram → HU and Compton/PE within about 2% (`D-11`–`D-17`).
9. Make the project installable from a clean clone and align licence statements (`D-1`–`D-4`, `D-23`–`D-26`).

## Fix status (2026-11-29)

Steps 1–9 of the fix order are done. Line numbers and paths in the findings below refer to commit `e3f0627` and no longer match the working tree (`lib/` and `src/` are now the `debisim2/` package, `include/` is `debisim2/data/`). Findings about code deleted in step 7 are obsolete.

| Item | Status | What changed |
|---|---|---|
| `A-1`, `B-10` | Fixed | Poisson noise is drawn on photon counts per keV bin, then weighted by photon energy (`accumulate_energy_bin` in `src/debisim_pipeline.py`). `system_gain` and `shot_gain` are removed from the API, configs and scripts. |
| `A-8`, `B-11` | Fixed | Electronic noise is added once to the integrated signal; `electronic_noise_std` is in photons of mean detected energy (default 5). The starvation floor is one photon, so the maximum line integral is `log(dosage)`. |
| `A-2`, `B-9` | Fixed | BHC LUT and decomposer spectra are weighted by `S(E)·E` (`lib/forward_model/bhc.py`, `DEDecomposer._detected_spectrum`). |
| `B-2`, `B-30` (liquid branch) | Fixed | Liquid voxels are written into the PE, Z_eff, LAC and LAC2 ground-truth images. |
| `C-7`, `C-8` | Fixed | One monotonically increasing label counter; top-up targets get their own label and pose. |
| `B-1` | Fixed for ASTRA paths | Parallel templates use `img_scale=1.0` and `mu_w=None`. Cone templates have `img_scale` divided by 10 to cancel the sinogram ×10 added after upstream; **not verified**, FreeCT is not available on this machine. |
| `C-5`, `C-6`, `C-13`, `C-35` | Fixed | Bag geometry is in voxels with `mm_per_voxel` converting physical offsets; z-poses are sampled inside the exported slab; objects with no voxels are dropped from `param_file`. |
| `C-25` | Fixed | `dim_range`, `sheet_dim_list`, `metal_dict['metal_size']` and phantom `block_size`/`gap` are mm, converted once with the scanner voxel size. `stl_pool_config['mm_per_voxel']` is removed; STL meshes use the same voxel size. Configs were rescaled so bags keep their size in voxels. `metal_amt` and `voxel_resolution` remain voxel counts. |
| `A-4` | Fixed | `ScannerTemplate.voxel_size_mm()` is the single definition of the voxel size (`gantry_diameter / image_dims[0]`) for the bag, the ASTRA volume geometry and the DICOM `PixelSpacing`; the FBP is normalised by `π / (n_views · voxel²)`. The default parallel template (0.5 mm detector pitch, 1 mm voxels) now projects true line integrals (per-view sum exact to 6.5e-5; it was a factor 0.5) and reconstructs water at 0.0 HU. |
| `A-7`, `B-12` | Fixed | View reversal and the compensating flip are removed; the 2D FBP paths flip rows instead (ASTRA 2D/3D volume convention). Measured before the fix: residual rotation of exactly one view step (1.00° at 180 views). |
| `B-53`, `A-16` (imports), `C-1`, `C-3` | Fixed | No star imports remain in `lib/`, `src/`, `configs/`, the run scripts or `scripts/`. Builtins shadowed by NumPy (`max`, `min`, `sum`, `abs`, `round`, `bool`) are builtins again; array call sites use `np.*` explicitly. This removes the NumPy 2 crashes in the 2D creator's scalar `max`/`min` and its `disk` footprint. |
| `B-3`, `B-4` (imports) | Fixed | The scripts and `run_debisim_block_by_block_for_custom_shapes.py` import their names explicitly. Their plotting helpers (`quick_imshow`, `slide_show`, `plt`) are defined nowhere in the repo, so the scripts still stop at the first plot. |
| `B-28`, `B-13` | Fixed | No `warnings.filterwarnings('ignore')` and no `torch.set_default_tensor_type` remain. The pipeline resolves `self.device` per instance, after a worker has set `CUDA_VISIBLE_DEVICES`; the multi-GPU binding itself is **not verified** (single-GPU machine). |
| `B-25`, `C-26` | Fixed | `run_xray_dataset_generator(seed=...)` and `--seed`; bag `i` is seeded from `(seed, i)` for numpy, `random` and torch, and the seed is logged per bag. A random seed is drawn and printed when none is given. Verified: same seed gives identical GT labels and sinogram across processes, a different seed does not. The two-view and block-by-block drivers are not seeded. |
| `B-43` and GT image blocks | Fixed | One label-LUT helper (`_material_property_image`) builds the Compton image and all GT property images. |
| `A-5` | Fixed | All 35 compound and target materials are rebuilt by `scripts/build_material_database.py` from the elemental XCOM curves (mixture rule) with NIST/ICRU-44 compositions and densities; the script records the source of every value. Rebuilt curves match the NIST compound tables within 0.06% at 10–150 keV for the 11 materials NIST tabulates. Saline densities are CRC Handbook values at 20 °C. Mixture density uses ideal mixing. |
| `A-5` (found while fixing) | Fixed | The shipped curves were worse than the review stated: `bakelite`, `bone`, `nylon6`, `polyester` and `ethanol` were one identical curve; `teflon` was a copy of `acrylic`; `air` was all zeros; `acetal`, `polystyrene` and `pyrex` stopped at 150 or 140 keV (zero attenuation above); `pvc`, `salt` and the saline series were 8–80% off the mixture rule. |
| `A-6` | Fixed | One definition and one implementation: `Z_eff = K·(PE/Compton)^(1/n)` with `n = 3.25`, `K = 13.94` (`ctlib.ZEFF_EXPONENT`, `ZEFF_K`), calibrated on ideal dual-energy decompositions of the elements Z = 5–20 (max error 2.3%, stable across the 80–160 kVp spectrum pairs). Ground-truth Z_eff is the electron-fraction power law with the same exponent (`MuDatabaseHandler.effective_z`), written to the `*_zeff.txt` files by the builder. The duplicate in `de_decomposer.py`, `_COMPOUND_FORMULAS` and the `xraydb` fallback are removed. |
| `A-13` (creation API) | Fixed | `create_compound_mu`, `create_targets_mu` and `create_mixture_mu` build materials from the elemental curves; the Python-2 XCOM subprocess code is removed. Class-level shared dicts and the other `A-13` points remain. |
| `A-3`, `B-19` | Deleted | Scatter simulator (`lib/forward_model/scatter_simulator.py`) and `DEBISimPipeline.add_scatter_to_ct_projection_slice`. |
| `B-26`, `A-11`, `A-12`, `A-17` | Deleted | FreeCT wrapper (`lib/reconstructor/`), `deps/freect/`, the `.scanner` files, and all cone-beam code in `scanner_template.py` (spiral and circular geometry, SIRT, wFBP, scanner-file writer, `update_recon_algo`, `projn_generator`, pickle loading of saved scanners, ring-artifact functions, `__main__` demo). `ScannerTemplate` accepts only `geometry='parallel'`, `recon='fbp'` and raises `ValueError` otherwise. Siemens and two-view cone-beam templates and their three configs are gone. |
| `C-36`, `C-1`–`C-3` | Deleted | 2D bag creator, the `slicewise` and `template` parameters (pipeline, dataset generator, drivers, configs), the two 2D configs and `include/bags/`. |
| `A-16` | Deleted | Six unused functions in `lib/misc/ctlib.py` and seventeen in `lib/misc/fdlib.py`, with their imports. |
| `B-3`, `B-6`–`B-8`, `B-17`, `B-18` | Deleted / fixed | `run_fwd_model_with_motion_artifacts` (unreachable once its script went, and crashing in both modes), all scripts in `scripts/` except `build_material_database.py`, and both shell wrappers. Reconstruction output is always reordered to `(x, y, slices)`; `run_reconstructor` no longer takes `recon`. |
| FBP ramp filter (found in step 8) | Fixed | The filter sampled `\|f\|` directly, which zeroes the DC term: images were low by about 0.13 × (object area / image area), −1.6 % for a cylinder of radius 25 voxels in a 128 image and −6.5 % for radius 50. It is now the transform of the band-limited ramp kernel; the same cylinders reconstruct at +0.002 % and −0.009 %. `ScannerTemplate.ramlak`, `recon_params['ramlak']`, `RAMLAK_FILTER_FILE` and `include/scanners/ramlak.mat` were read by no code and are removed. |
| `D-6`, `D-7` | Fixed | `testpaths`, `pythonpath` and the `gpu` / `slow` markers are in `pyproject.toml`; `tests/conftest.py` skips `gpu` tests when CUDA is unavailable (79 of 235). |
| `D-8`, `D-9`, `D-15`, `D-17` | Fixed | `tests/test_calibration_accuracy.py` runs a six-material phantom through the whole pipeline in about 3 s and checks ground truth, HU, Compton, PE, Z_eff and the DICOM export against the material database. `tests/integration/test_mini_pipeline.py` checks saved sinograms and seeding. |
| `D-11`–`D-14`, `D-16`, `D-39`–`D-43` | Fixed | Tests that never called project code, asserted on source text or simulated past bugs are deleted; the rest call the real functions with tolerances a few times the measured error. The suite went from 324 collected tests to 235. `estimate_init_val` is extracted from `CDMDecomposer.decompose_dect_sinograms` so the initial-value estimate is tested directly. |
| `D-24` | Fixed | One installable package `debisim2/` (hatchling): `lib.x` is `debisim2.x`, `src.debisim_pipeline` is `debisim2.pipeline`, `src.debisim_dataset_generator` is `debisim2.dataset_generator`, the material database and spectra ship as package data in `debisim2/data/`. `run_dataset_generator.py` is the `debisim2` command (`python -m debisim2`). Configs, `examples/` and `results/` are looked up next to the package in a checkout and in the working directory for an installed copy. |
| `D-3`, `D-23` | Fixed | `uv sync` works on a copy of the tracked files alone (verified on Windows; the lock also resolves for Linux, not run there): ASTRA comes from PyPI (2.5.0), `pygpufit` from the pinned commit of the Gpufit fork, unused dependencies are removed (`pip`, `pyyaml`, `brt`, `scikit-learn`, `scipy-stubs`), `pillow` and `numpy` are declared, `pytest` is a `dev` group, `torchvision` is the `two-view` extra. |
| `D-5`, `D-29`–`D-31`, `D-54` | Fixed | The stale Gpufit kernel copies in `deps/gpufit/` are deleted; the fork commit pinned in `pyproject.toml` is the only source. `deps/gpufit/build_gpufit.ps1` / `.sh` fetch that commit, build the library for the local GPU and install it under the name the loader opens; the CMake patch is verified. A missing library gives `gf = None` and an error naming the script; tests that need it carry the `gpufit` marker and are skipped without it. |
| `D-4` | Fixed | Configs accept a missing `examples/custom_shapes/`; `examples/__init__.py` is gone. The scanner no longer writes `examples/scanner.log`: without a `logfile` it logs to the terminal only. |
| `D-1`, `D-2`, `D-19`, `D-21`, `D-22`, `D-47` | Fixed, **not built** | The Dockerfile fetches Gpufit at the pinned commit instead of copying an untracked directory, installs from `pyproject.toml` + `uv.lock` with a pinned uv, and runs the `debisim2` command; `docker/pyproject.docker.toml` is deleted; the workflow passes `CUDA_VERSION` by name and tags from it; the extra image uses `--compress_dicom`; `docker/README.md` matches the files. No Docker daemon was available, so no image was built. |
| `D-25`, `D-26`, `D-53` | Fixed | README install section rewritten around `uv sync`, the Gpufit build and the `debisim2` command. Licence is GPL-3.0 in `LICENSE`, README, `pyproject.toml`, the source headers and `LICENSES.md`, which now lists what is actually installed and bundled. |

Measured by the calibration test (water, acrylic, polyethylene, nylon6, acetal, ethanol; 40 mm cylinders, 160/80 kVp, seeded noise): Compton within 0.11 %, PE within 1.1 % and Z_eff within 0.54 % of the database; water +4.0 HU at 160 kVp and +9.3 HU at 80 kVp. The other materials read 20–80 HU above their thin-sample ground-truth LAC (acrylic 127 against 93 HU at 160 kVp, 79 against 2 HU at 80 kVp): the ground truth is the unhardened detector-weighted attenuation, the image is what a water-corrected scan of a hardened beam shows.

Found in step 8 and not fixed:
- The calibration phantom builder shrinks the requested cylinders, with only an INFO log line, when the grid does not fit the bag working volume (half the field of view).
- Custom shapes lose volume when scaled down (a 10³ cube at `scale=0.5` gives 80 voxels, 125 expected) and gain it when rotated (+13.9 % for a 6³ cube; boxes +4.9 %, ellipsoids +0.13 %).
- The unapodised ramp filter rings at sharp edges: single voxels outside a cylinder reach 2.3 % of its LAC (about 23 HU for water), the mean there is 0.001 %.
- The per-slice FBP fallback for hosts without CUDA calls `FBP_CUDA`, so it cannot run there.
- On Windows an empty `CUDA_VISIBLE_DEVICES` does not hide the GPU; use `-1` to run the CPU-only subset.

Measured after the fixes (nine-material phantom, 160/80 kVp, 40 mm blocks): image Z_eff against ground truth — water 7.43/7.47, acrylic 6.48/6.52, polyethylene 5.42/5.49, teflon 8.45/8.46, nylon6 6.14/6.17, acetal 6.97/7.00, ethanol 6.36/6.42, saline100 8.96/8.96, pvc 14.15/14.10. Reconstructed HU of chlorine-bearing blocks is far below the thin-sample ground truth (pvc 722 against 1655) because the water-based BHC does not linearise them; that is `A-2`/`A-9` territory, not a data error.

Behaviour changes to be aware of:
- Noise level now follows `dosage` alone; outputs are not comparable with earlier runs.
- Saved sinograms (`sino_c`, `sino_pe`) and `self.data*` are no longer view-reversed.
- Bag labels are interleaved (a container and its liquid get consecutive labels) and `param_file` can be shorter than the object list.
- Phantom `block_size`/`gap` and all bag sizes are mm; configs written for the old voxel semantics must be rescaled by their voxel size.
- Library modules no longer re-export `np`, `os`, numpy functions or the package path constants; import them from their defining modules.
- Import paths changed with the package layout (`lib.` → `debisim2.`, `src.debisim_pipeline` → `debisim2.pipeline`, `src.debisim_dataset_generator` → `debisim2.dataset_generator`); configs written against the old paths must be updated. `python run_dataset_generator.py` is now `debisim2` or `python -m debisim2`.
- ASTRA moved from a local 2.2.0 wheel to PyPI 2.5.0; `pygpufit` is installed without its native library, which `deps/gpufit/build_gpufit` builds.
- Warnings are no longer suppressed, so library deprecations (pydicom, `skimage.morphology.binary_erosion`) are visible.
- Still undefined after the import cleanup: `quick_imshow` and `plt` in `run_dataset_generator_for_two_view_scanner.py`.
- `image_voxelizer_3d.py` still uses `np.lib.index_tricks` (rest of `C-4`); it is reachable only through `create_simulation_from_sl_file` without a ground-truth image.
- Removed in step 7 and no longer available: cone-beam scanners, 2D slicewise bags, scatter/ring/motion artifact simulation, the ACR/Battelle phantom scripts. `README.md` no longer advertises them.
- Left in place although unused by code: `figures/` images of removed features, the unused helpers in `shape_list_handle.py` (`C-49`), the dead `sirz` branches in the pipeline (`B-45`).
- Custom-shape liquid containers whose fill fails keep `lqd_flag` with a liquid label that has no voxels (`C-19`); seen on 2 of 19 objects in a test bag.
- Material densities and attenuation curves changed for most materials (e.g. bone 1.32 → 1.92, pyrex 2.889 → 2.23, pvc 1.70 → 1.406); datasets generated before are not comparable.
- Ground-truth Z_eff values changed (exponent 3.0 → 3.25): water 7.43 → 7.47, pvc 13.91 → 14.10.
- Reconstructed values rise with object size compared with earlier runs (FBP bias removed); sinograms of the default parallel template are twice as large (true line integrals), and its DICOM `PixelSpacing` is 1 mm instead of 0.5 mm.
- Ground-truth Compton/PE coefficients are still the unweighted 10–160 keV fit (`A-9`); for water they are 0.164/0.0234 against 0.168/0.0221 from an ideal decomposition.
- The NIST XCOM sources, data and Linux binary moved from `include/mu/xcom/` to `deps/xcom/`; no code uses them.
- Densities marked `[kept]` in the builder (neoprene, salt, H2O2, RDX, TATP, steels, 30% H2O2) have no NIST/ICRU entry and keep their shipped values.

## A. Physics core

### Critical

1. `src/debisim_pipeline.py:944-949, 1001-1005` — Poisson noise is applied to the wrong quantity.
   - What: `scale = curr_pc * curr_spectrum[e-10] * system_gain * e`; `curr = exp(-p) * scale`; `curr = torch.poisson(curr)`.
   - Why: for an energy-integrating detector the counts `n_E ~ Poisson(N₀·S(E)·exp(-p))` are random, and the signal is `Σ gain·E·n_E`. Here variance equals the mean of the already-weighted signal, so SNR² ≈ `dosage × gain × Ē` instead of ≈ `dosage`. `dosage` is no longer a photon count and noise depends on an arbitrary gain.
   - Evidence of impact: gains in use are 5e-4 (`:1279` default), 2.5e-3 (`:778`), 5e-3 (`:1060`), 0.025 (`debisim_dataset_generator.py:293`), 0.025949 and 0.0025 (configs), 1.0 and 1e2 (scripts). With Ē ≈ 65 keV, 5e-4 gives ≈0.03× the stated dose; 0.0259 gives ≈1.7×.
   - Regression: the legacy `ctlib.combine_poly_energetic_sinograms` (`lib/misc/ctlib.py:188`) drew Poisson on counts, then weighted.
   - Fix: `counts = torch.poisson(N₀·S(E)·exp(-p))`, then accumulate `counts * (gain * E)`; keep one gain default.

2. `lib/forward_model/bhc.py:98,110`, `lib/decomposer/de_decomposer.py` (`pc_sinograms_to_hl_sinograms`, `_compute_auxiliary_spectra`), `deps/gpufit/compton_pe.cuh` vs `src/debisim_pipeline.py:944` — the detector model differs between stages.
   - What: the forward model weights each bin by `S(E)·E`; the BHC LUT (`transmitted = Σ spec·exp(-μL)`) and the CDM model (`Σ S(E)·exp(-A_c·KN - A_p·PE)`) weight by `S(E)` only.
   - Why: the decomposer fits a spectrum that did not generate the data, so Compton/PE and Z_eff are biased even on noise-free input; the BHC does not exactly linearise the measured curve and targets a photon-weighted `mu_eff` while HU uses the energy-weighted water LAC.
   - Size: thin-object limit is preserved for BHC; the error is in the curvature `[INFERENCE]`. For the decomposer the effective-spectrum shift is first order.
   - Fix: pass `S(E)·E` (renormalised) to both, from one shared helper.

3. `lib/forward_model/scatter_simulator.py` — the scatter model is not physically valid.
   - `:178` `r_e = 0.386e-12` is the reduced Compton wavelength ħ/(m_e c), not the classical electron radius (2.818e-15 m). The Klein–Nishina cross-section is ≈1.9×10⁴ too large (α⁻²).
   - `:122-129` `vol_cc` is `det_spacing_y × det_spacing_x` (an area in mm²) multiplied by `1e4`; the result counts atoms, but the cross-section is per electron (missing ×Z); no detector solid angle or 1/r² term.
   - `:143` uses `exp(-line integral)` for the outgoing leg (correct), but the incoming leg models a point source at the gantry radius while the primary beam is parallel.
   - `:147,152` the rotated detector coordinate uses `cos(t)` twice; the second term should be `sin(t)`. The scattering angle is the absolute direction to the detector, not the angle relative to the incident ray.
   - `:226,293` both components of the detector `u` vector use `-cos(det_angles)`; the second should be `-sin`.
   - `:86-97` detector coordinates are in mm, voxel coordinates in pixels.
   - `__init__` keeps only labels whose material is in `mu.metals` (element symbols), and `molar_masses[...]` only works for elements: alloys (`8cr13mov`, `4150crmov`) and all low-Z objects never scatter.
   - `:247,315` `astra.data2d.delete(proj_id)` is called on a projector id; projectors leak (two per metal voxel per keV) and an unrelated data2d object with the same id may be deleted.
   - Cost: two ASTRA projector builds and projections per metal voxel per keV.
   - Module docstring says "second-order scatter"; the method (Freud et al.) is first-order.
   - Caller side: see `B-19` (result overwritten per keV) and `src/debisim_pipeline.py:1144` (scatter normalised by `dosage` while the primary used `dosage·gain·ΣS·E`); `:1133` matches materials by float equality on the Compton coefficient and rebuilds the full 3D volume per keV for one slice.
   - Fix: rewrite or remove; at minimum fix constants, units, rotation, electron count, solid angle, and accumulate over energy with the detector weight.

4. `lib/forward_model/scanner_template.py:655,978` and `_make_vol_geom_3d` — voxel size assumptions are implicit and differ by path.
   - Cone paths use `astra.create_vol_geom(*vol_data.shape)` (unit voxels) with detector vectors in mm, so the phantom is assumed 1 mm isotropic regardless of `slice_thickness` (1.5 mm in the Siemens templates).
   - `_make_vol_geom_3d` sets voxel = `det_spacing_y` in-plane and `det_spacing_x` axially. For `template_default_parallelbeam_scanner.py` (0.5 mm pitch, 512 px image, 1024 columns) the phantom covers 256 mm of a 512 mm detector.
   - Together with `img_scale` and hard-coded `mu_w` this produces the scaling errors in `B-1`.
   - Fix: carry an explicit voxel size on the scanner and build every vol_geom from it.

5. `include/mu/compounds_density.txt`, `include/mu/targets_density.txt`, `lib/forward_model/mu_database_handler.py:653` — material data errors.
   - `:653` mixture density is `Σ fraction·density`. XCOM mixtures take weight fractions, for which density is `1/Σ(wᵢ/ρᵢ)` at best.
   - The shipped saline densities follow the wrong rule exactly (`1 + 1.16·w`): saline035 1.041, saline100 1.116, saline150 1.174. Real 10% and 15% NaCl solutions are ≈1.071 and ≈1.109 g/cm³.
   - Pyrex 2.889 (borosilicate 2.23); PVC 1.700 (≈1.38–1.45); polyester 1.522 (PET 1.38); acetal 1.500 (1.41); nylon6 1.084 (1.13).
   - Bone 1.320 with formula `Ca5P3O13H` (pure hydroxyapatite, Z_eff 15.9): neither cortical bone (1.92, Z_eff ≈13.8) nor hydroxyapatite (3.16).
   - `tatp` 0.950 is a bulk powder density, not crystal (1.27) — acceptable if intended, undocumented.
   - Fix: correct against NIST/ICRU values and add a reference-table test.

### Major

6. `lib/misc/ctlib.py:157-184`, `lib/decomposer/de_decomposer.py:349-369` vs `include/mu/compounds_zeff.txt`, `targets_zeff.txt` — ground-truth Z_eff and image Z_eff are different quantities.
   - Ground truth: electron-fraction power law, n=3.0 (water 7.4278, salt 15.1913).
   - Image: `Z = (1/2.501)·60^(3/3.5)·(PE/C)^(1/3.5)`.
   - Using the coefficients in the module docstring (water C=0.1637, PE_raw=5058; salt C=0.2831, PE_raw=87277) the image formula gives ≈7.67 and ≈14.8. Those docstring values may be stale; treat the numbers as approximate.
   - The two copies of the formula also differ: `ctlib` takes `abs()` of negative inputs, `de_decomposer` clamps at 0.
   - Fix: choose one definition, calibrate `K` and `n` against the reference materials, keep one implementation.

7. `src/debisim_pipeline.py:1318-1327` with `lib/forward_model/scanner_template.py:591-594, 894` — reconstruction is rotated one view step relative to ground truth `[INFERENCE: derived analytically]`.
   - Angles are `linspace(-R/2, R/2, N, endpoint=False)[::-1]`. Reversing the view axis assigns data taken at θ to the angle −θ−Δθ. The `torch.flip` at `:894` removes the mirror; the Δθ rotation stays (0.25° at 720 views over 180°, ≈1 px at r = 256).
   - The comment at `:888-893` attributes the mirror to an ASTRA 2D/3D convention difference; the view reversal explains it.
   - Fix: drop the `[::-1]` and the flip, or reverse the angle list with the data.

8. `src/debisim_pipeline.py:952, 1007, 1034` — electronic noise and the starvation floor.
   - `shot_gain=5e-5` is added per keV bin (≈6e-4 in total) to a signal of order 10³–10⁵: `add_system_noise` has no measurable effect. Electronic noise belongs once on the integrated signal.
   - `shot_gain` is not reachable from `run_fwd_model`; the docstrings call `system_gain` "Gain for Gaussian shot noise".
   - `clamp_(min=1.0)` sets the starvation floor in gain-dependent units, so the maximum representable line integral `log(pc_sum)` changes with `system_gain`.
   - Fix: one electronic-noise σ on the summed signal; floor in counts.

9. `lib/misc/ctlib.py:301-320` (`calculate_pe_compton_coeffs`) — ground-truth Compton/PE coefficients.
   - Unweighted least squares of μ/ρ on `[KN(E), (60/E)³]` over 10–160 keV is dominated by the 10–20 keV points, where `E⁻³` is a poor model and coherent scatter is folded in.
   - For elements with K-edges in range (Mo, Ag, Sn, I, Ba, W, Au, Pb) a two-basis fit is not meaningful; the stored `compton`/`pe` for those is arbitrary.
   - The fit ignores the system spectra, so "ground truth" is not what an ideal decomposition under these spectra would return.
   - The module docstring's example values (Cu compton 910, pe 625) do not correspond to the current basis.
   - Fix: weight the fit by the detected spectrum (or restrict to ≥30 keV) and flag K-edge materials.

10. `lib/forward_model/bhc.py` — correction details.
    - `:142` negative line integrals (air noise) are clipped to 0, rectifying noise; values above `s_poly_max` (≈50 cm water) saturate instead of extrapolating, flattening metal.
    - `MetalArtifactReductor` is never called (`apply_mar` at `src/debisim_pipeline.py:330` is never read). Its prior is the unsegmented uncorrected image with metal zeroed, not a segmented NMAR prior; `metal_sino > 0.01` is an absolute threshold in unit-dependent sinogram values.
    - `src/debisim_pipeline.py:1762` downgrades a BHC construction failure to a warning (`B-27`).
    - Fix: extrapolate linearly outside the LUT, pass negatives through, delete or wire the MAR class.

11. `lib/forward_model/scanner_template.py` — dead and broken code paths.
    - `:299,301` `_run_sirt_parallel_beam` and `_run_mbir_parallel_beam` do not exist: `recon='sirt'|'mbir'` on a parallel scanner raises `AttributeError` in the constructor.
    - `:319` `update_recon_algo` installs cone-beam functions regardless of geometry.
    - `:313-315` `create_new_scanner_file` is guarded by `geometry=='spiral'`, which is never true (`geometry` is `cone|parallel|fan`); the body uses `dict.iteritems()` (`:391`) and writes `RSrcToDet = origin_det` (`:369`) where the source–detector distance is intended.
    - `:1015` `_run_sirt` uses undefined `self.proj_geom_2` and a hard-coded 512² volume; `sino_mask_id` is never freed (also in `_run_sirt_equi_space`).
    - `:1410` `projn_generator` reads `recon_geometry['projn_scale']`, which is never set (`KeyError` when `pscale != 1`).
    - `:155` any `*.pyc` in `include/scanners/` is `pickle.load`ed at import (arbitrary code execution if such a file appears; none is shipped).
    - Logging calls pass extra positional args without format placeholders (`self.logger.info("SIRT configuration:", cfg)`, `"Result info:", rec.max(), …`), which makes `logging` print a formatting error instead of the message.
    - Invalid arguments raise bare `IOError`; `machine_geometry`/`recon_geometry` are class attributes; `.copy()` of nested dicts is shallow.
    - The "legacy CPU/per-slice fallback" in `_run_fbp_parallel_beam` still calls `create_projector('cuda', …)` and `FBP_CUDA`: there is no CPU path.
    - `:1178` `del self.proj2d_id` drops the attribute without `astra.projector.delete`.
    - Roughly 40 lines of commented-out code in `_set_cone_geometry`; `recon_slice_no = 63` is a magic number.

12. `lib/forward_model/scanner_template.py:1429-1565` — ring artifacts.
    - `:1453,1486` `ones_like(det_col_count * det_row_count)` is `ones_like(int)`: a 0-d integer array. `mode='fixed'` with `gains=None` then fails on `detector_panel[:n]`; `num_faulty_detectors` is always 0 here.
    - `:1536,1560` gains above 1 are reset to 1, so about half of the "faulty" detectors are not faulty: effective severity is half the requested value.
    - Parallel geometry applies one gain per column to all rows; with rows = slices this gives identical rings in every slice rather than a 2D gain map.
    - Cone geometry multiplies by `gain[:, newaxis, :]` of shape `(cols, 1, rows)`, which only matches a projection laid out `(cols, views, rows)`; ASTRA's native layout is `(rows, views, cols)`.
    - Uses the unseeded global `np.random`.

13. `lib/forward_model/mu_database_handler.py` — database handling.
    - `:494-760` `create_compound_mu`, `create_mixture_mu`, `create_targets_mu` are three copies of Python-2 code: `proc.stdin.write(str)` on a binary pipe raises `TypeError`; `os.chdir` is never restored; `time.sleep(5)` stands in for waiting on the process; `./a.out` is a Linux binary; XCOM output is parsed by fixed line slices.
    - `create_mixture_mu` stores targets in `self.compound` and appends to `curr_compounds_list` in both branches.
    - New materials get `z` from `effective_atomic_number` (n=3.5 formula) while shipped ones use the n=3.0 reference file (see `A-6`).
    - `:365-367` `element`, `compound`, `target` are class-level dicts: every handler instance shares them, and per-spectrum `lac_*`/`HU_*` entries written by one pipeline are visible to another.
    - `:873` the unknown-material branch calls `self.logger`, which exists only when `debug=True`.
    - `calculate_lac_hu_values` requires water to have been computed first with the same spectrum list, otherwise `KeyError`.
    - `:406-412` `loadtxt(..., dtype=dtype(str, float))` passes `float` as the `align` argument; it works by accident.
    - `material()` prints and raises `IOError` for an unknown key.
    - `_COMPOUND_FORMULAS` saline fallback (`H2O·Na_x Cl_x`, x = pct/10000) gives Z_eff ≈7.61 for saline035 against 7.7248 in the reference file; the fallback needs `xraydb`, which is not a declared dependency, and its `warnings.warn` is silenced by `lib/__init__.py:3`.

14. `lib/decomposer/de_decomposer.py` — base decomposer.
    - `:507-541` `iradon` never returns and never frees `rec_id`, `sino_id`, `alg_id`; `pc_images_to_hl_images` and `pc_sinograms_to_pc_images` therefore return `(None, None)`.
    - `:282,286,541` `self.circle` is never defined (skimage projector path raises).
    - `:436` `skimage.draw.circle` was removed in scikit-image 0.19.
    - `:225` `sys.stdout = Logger(...)` replaces stdout for the whole process when `out_dir` is given.
    - Constructor order is `(spctr_h, spctr_l, photon_count_low, photon_count_high)` and the docstring swaps the two descriptions; the pipeline passes keywords, so it is currently harmless.
    - `theta = linspace(0, 180)` ignores the scanner's angle list.

15. `lib/decomposer/cdm_decomposer.py` — CDM solver.
    - The GPU `cpd` branch runs 100 iterations at tol 1e-4; the `mbd` branch runs 20.
    - `self.init_val` is overwritten with the last pixel's solution in `_decomp` and with the auto-estimate in the GPU branch, so results depend on call history unless the caller resets it (the pipeline does).
    - The CPU worker has its bounds commented out and returns unconstrained values, while the `lsq`/`cpd` path is bounded at 0.
    - The non-`lsq` branch uses `assert` for numerical conditions.
    - `type` and `input` shadow builtins.

16. `lib/misc/ctlib.py`, `lib/misc/fdlib.py` — legacy helpers.
    - `ctlib.py:19` `from numpy import *` shadows `sum`, `abs`, `any`, `all`, and under NumPy 2 also `min`, `max`, `round`; this is re-exported through `util`, `fdlib`, `freect` into most modules (root cause of `C-1`, `C-4`).
    - `ctlib.py:84-85` float index (`header_line_length/2`) raises `TypeError`.
    - `ctlib.py:239` fully attenuated rays are set to line integral 0, i.e. air.
    - `ctlib.py:245-280` `reconstruct_for_parallel_beam_geometry`: mutable default `blurring=[]`, `filter` argument ignored, `i_scale` applied twice on the MHU path, hard-coded `mu_water = 0.202527`.
    - `ctlib.py:21`, `fdlib.py` use the deprecated `scipy.ndimage.filters` and `scipy.fftpack` namespaces and the private `skimage.transform._warps`.
    - `ctlib.py:102` electron rest energy 510.975 keV (510.999); negligible.
    - `fdlib.filter_projection` calls `max(64, int(...))`, which resolves to NumPy's `max` under the star imports `[INFERENCE: same mechanism as C-1]`.

17. `lib/forward_model/scanner_template.py:397-468, 1257-1392` and `lib/forward_model/template_siemens_*.py` — helical cone-beam path.
    - `:417` `n_rot = ceil(image_dims[2]/pitch)` divides a slice count by mm per rotation; correct only for 1 mm slices.
    - The phantom is projected on a 1 mm z-grid while FreeCT reconstructs at `slice_thickness` (1.5 mm) and `ReconFOV=503` over 512 px, so recon and ground-truth grids differ `[INFERENCE]`.
    - `AcqFOV=700`, `ReconFOV=503`, `add_projections_ffs=143`, `TubeStartAngle=180` are hard-coded "scanner constants" for every template.
    - `:1387` `max(0, z_mid - z_clip)` resolves to NumPy's `max` `[INFERENCE: same mechanism as C-1]`.
    - A busy-wait loop polls for the `.prm` file; the temp directory is fixed and removed with `rmtree` (`B-26`).
    - The detector is modelled as a flat panel with equal spacing; the Siemens detectors are curved.

### Minor

18. `lib/forward_model/scanner_template.py:847-856` — the ramp filter is sampled in the frequency domain with zero DC. Zero-padding to ≥2N reduces but does not remove the DC bias; the band-limited spatial kernel (Kak & Slaney) avoids it. `self.ramlak` built in `_set_parallel_beam_geometry` is unused by the GPU path.
19. `src/debisim_pipeline.py:298, 509, 661, 1161, 1866` — spectra are sliced `[:maxkV-10]` in the constructor and `[:maxkV]` elsewhere; `curr_spectrum[e - 10]` hard-codes the 10 keV origin and the keV column of the spectrum file is ignored (1 keV bins assumed).
20. `lib/forward_model/template_default_parallelbeam_scanner.py:57-62` — hard-coded `mu_w` with `pe=5058.233` is in the old un-normalised PE basis (factor 60³ from the current one).
21. `lib/forward_model/mu_database_handler.py:363, 369` — `kev_range = range(10, 161)` is 10–160 keV; the docstring says 10–161. `materials_list = elements_list` aliases a class list.
22. `src/debisim_pipeline.py:1894-1918` — HU is clipped at −1000 and truncated (not rounded) to int16 (`B-40`).
23. `lib/forward_model/template_siemens_sensation_32.py` — pitch comment `32*1.02*2/2.6` uses detector-plane row height; collimation at isocentre is 32 × 1.02 × 570/1040 ≈ 17.9 mm, so 25.1 mm/rotation is a pitch factor of ≈1.4. Plausible, but the comment does not explain it.

## B. Pipeline, dataset generator, I/O, entry scripts

Nothing was executed; line numbers refer to the current working tree. `lib/orchestration/` is an empty directory with no files and no references, so there was nothing to review there.

### Critical

1. **`src/debisim_pipeline.py:1748,1788-1789,1864,1892`** — `sino_correction = 1/self.scale` (×10) is applied to every sinogram, and `recon_params['img_scale']` is then multiplied on top.
   - Why: only `create_parallel_scanner` sets `img_scale=1.0`. `template_default_parallelbeam_scanner.py:53` gives 2.0, so LAC is doubled. `template_siemens_sensation_32.py:75` gives 10 on a chain that upstream balanced as 0.1×10, so LAC is 10× too large. `tests/test_scale_consistency.py:112-116` admits the default case is "2× cm⁻¹ — which is wrong for FBP_CUDA".
   - This is the README quick-start path (`config_default_parallelbeam_2d.py`). It is compounded by the hard-coded `mu_w=dict(lac_1=0.155,…)` (template `:57`) and by `_make_vol_geom_3d` (`scanner_template.py:694`) forcing voxel = `det_spacing_y` = 0.5 mm, which halves the bag's physical size.
   - Fix: make the pipeline own a single unit conversion, drop `img_scale` or assert it is 1, and set `mu_w=None` in the templates.

2. **`src/debisim_pipeline.py:2160,2183,2251`** — in the `'pe'`, `'zeff'` and `'lac_2'` branches the liquid `torch.where(...)` result is assigned to `lac_1_image_3d` instead of the image being built.
   - Why: liquid voxels stay 0 in the saved GT PE/Zeff/LAC2 images. Most configs save these with liquids enabled, so the ground truth is silently wrong.
   - Fix: assign to `pe_image_3d` / `zeff_image_3d` / `lac_2_image_3d`, or replace the six copy-pasted blocks with one label-LUT helper.

3. **`scripts/*.py`** — every script dies with `NameError` before doing any work.
   - Why: they rely on `from src.debisim_pipeline import *`, which no longer re-exports these names.
     - `EXAMPLE_DIR`: `create_acr_phantom_simulation.py:51`, `create_battelle_phantom_simulation.py:56`.
     - `siemens_sensation_32` / `default_scanner_parallel`: `test_motion…:36`, `test_ring…:43`, `test_scatter…:43`, `test_baggage…:35`.
     - `CUSTOM_SHAPES_DIR`, `slide_show`, `quick_imshow`, `plt` further down.
   - Both `.sh` wrappers therefore fail for every option.
   - Fix: import the names explicitly in each script.

4. **`run_debisim_block_by_block_for_custom_shapes.py:39,46`** — `CONFIG_DIR` and `RESULTS_DIR` are undefined.
   - Why: `src.debisim_dataset_generator` does not import them, so the script raises `NameError` while building the parser.
   - Also: `:47` yields `results/results/test_1/`; `:94` calls `run_fwd_model()` ignoring the config's `fwd_mdl_args`; `--num_bags` is parsed but unused.
   - Fix: `from lib import CONFIG_DIR, RESULTS_DIR` and pass `**config.params.get('fwd_mdl_args', {})`.

5. **`run_dataset_generator_for_two_view_scanner.py:316`** — `run_two_view_xray_dataset_generator(**config.params)` raises `TypeError`.
   - Why: both shipped two-view configs set `params['dicom_output'] = True` (`config_default_two_view_conebeam_dect.py:236`, `…parallelbeam_dect.py:233`), and the function has no such parameter. The default invocation crashes.
   - Fix: accept or filter the unknown keys.

6. **`src/debisim_pipeline.py:1380`** — `n_seqs = bag_params['objects']` raises `KeyError`.
   - Why: the default `bag_params` has no `'objects'` key, so `mode='bag'` always crashes.
   - Fix: use `bag_params['n_seqs']`.

7. **`src/debisim_pipeline.py:1565,1568`** — `self.scanner.machine_geometry['n_views']` raises `KeyError`.
   - Why: no template or factory puts `n_views` in the machine dict, so dual-energy motion simulation always crashes. The single-spectrum branch correctly uses `recon_geometry`.
   - Fix: use `recon_geometry['n_views']`.

8. **`src/debisim_pipeline.py:1401-1409,1490-1507`** — label volumes are rotated and shifted with `scipy.ndimage` defaults (`order=3`) and then `.astype(int)`.
   - Why: cubic-spline interpolation of integer labels creates spurious labels at every object edge, which map to other objects' materials.
   - Also: bag mode omits `reshape=False`, so the volume shape changes; `:1410,1510` hard-code `.to('cuda')`.
   - Fix: `order=0, reshape=False` and use the existing device.

### Major

9. **`src/debisim_pipeline.py:944,1001` vs `lib/forward_model/bhc.py:98,110` and `lib/misc/fdlib.py:66,69`** — the detector model is inconsistent between stages.
   - Why: the forward model is energy-integrating (weight `S(E)·E`), and `mu_database_handler.py:840` matches it for the HU reference. The BHC LUT and the CDM model are photon-count weighted (`S(E)` only).
   - Effect: after BHC, water linearises to `mu_eff ≠ mu_w['lac_1']`, and Compton/PE fits are biased. [INFERENCE] the size is a few percent, i.e. tens of HU.
   - Fix: weight by `S(E)·E` in both BHC and decomposer.

10. **`src/debisim_pipeline.py:944-949`** — `torch.poisson` is applied to `pc·S(E)·system_gain·E·exp(-p)`, not to photon counts.
    - Why: variance becomes `gain·E·N` instead of `(gain·E)²·N`, so SNR depends on an arbitrary gain and "dosage" is not the photon count.
    - Also: the docstring calls `system_gain` "Gain for Gaussian shot noise"; its defaults disagree across entry points (1 at `:208`, 2.5e-3 at `:778`, 5e-3 at `:1060`, 5e-4 at `:1279`, 0.025 at `debisim_dataset_generator.py:293`, 0.0025 in the two-view script).
    - Fix: draw Poisson on counts, then multiply by `gain·E`; keep one default.

11. **`src/debisim_pipeline.py:952,1007`** — "system noise" is effectively a no-op.
    - Why: it adds `shot_gain=5e-5·N(0,1)` per keV bin, about 6e-4 total, to a signal clamped ≥ 1 (`:1034`). `shot_gain` is not reachable from `run_fwd_model`.
    - Fix: add one electronic-noise term to the summed signal with a configurable σ.

12. **`src/debisim_pipeline.py:1318,1320,1327` with `scanner_template.py:591-594,894`** — views are reversed before FBP with the same `proj_geom`.
    - Why: data taken at θ is back-projected at −θ−Δθ, because `linspace(..., endpoint=False)` is not symmetric under index reversal. The axis flip at `:894` removes the mirror but leaves a rotation of one view step (0.25° at 720 views over 180°, about 1 px at r = 256).
    - Effect: recon, GT labels and RT-Struct are misregistered. [INFERENCE] derived analytically, not executed.
    - Fix: drop the `[::-1]` and the compensating flip.

13. **`src/debisim_dataset_generator.py:90` vs `src/debisim_pipeline.py:75`** — the worker sets `CUDA_VISIBLE_DEVICES` after CUDA is already initialised.
    - Why: unpickling the task imports the pipeline, whose module-level `torch.cuda.is_available()` calls `cuInit` (the installed torch source says so at `torch/cuda/__init__.py:181-184`).
    - Effect: [INFERENCE] every worker binds to GPU 0, giving OOM or contention on multi-GPU hosts.
    - Fix: bind the GPU in a pool `initializer` before importing torch users, or pass explicit `cuda:N` devices.

14. **`src/debisim_dataset_generator.py:363-364`** — `except Exception as e: print(f'Failed: …')`.
    - Why: a failed bag loses its traceback, the run exits 0, and the staging directory, open archive threads and log handlers are left behind. The sequential path instead aborts on the first error.
    - Fix: log with traceback, collect failures, and raise or exit non-zero at the end.

15. **`lib/misc/util.py:813,815`** — `join(timeout=300)` is never followed by `is_alive()`.
    - Why: a slow archive is reported as written, then the staging directory is removed (`debisim_dataset_generator.py:200,484`) and daemon threads are killed at exit.
    - Also: `:479-495` swallows `tar.close()`, zstd close and pigz errors and never checks the pigz return code; dropped serializer items only log a warning (`:833`).
    - Fix: join without timeout, re-raise close errors, treat dropped items as failure, write to `*.partial` and `os.replace`.

16. **`src/debisim_pipeline.py:1877`** — all saving, caching and flushing sits inside `if img_type in ['HU','MHU']`.
    - Why: `img_type='LAC'` (documented at `:1731`) or a typo reconstructs everything and writes nothing.
    - Fix: handle `'LAC'` and raise on unknown values.

17. **`src/debisim_pipeline.py:1882,1921,1935`** — the output axis order is chosen by `scanner_name in ('default_parallelbeam','parallel_custom')`.
    - Why: any other parallel scanner name keeps `(n_slices, x, y)`, so FITS and DICOM slices are cut along the wrong axis relative to GT.
    - Fix: test `self.scanner.geom == 'parallel'`.

18. **`src/debisim_pipeline.py:1742` → `scanner_template.py:319-341`** — `update_recon_algo` always installs the cone-beam functions.
    - Why: `run_reconstructor(recon='sirt')` on a parallel scanner selects `_run_sirt_equi_space`, and `'mbir'` raises. It also mutates the scanner shared across bags.
    - Fix: dispatch on geometry as `__init__` does.

19. **`src/debisim_pipeline.py:1137`** — `scatter_projn = scatter_sim.get_scatter_projections(...)` is overwritten each keV.
    - Why: the callee zero-initialises per call (`scatter_simulator.py:116`), so only the kVp bin survives, where S ≈ 7e-6. The simulated scatter is essentially zero.
    - Also: `:1122` `zeros_like(self.sino.shape)` builds a shape-(2,) array.
    - Fix: accumulate with `+=` into `zeros(self.sino.T.shape)`.

20. **`lib/misc/util.py:885-887`** — each kV series gets its own `StudyInstanceUID` and `FrameOfReferenceUID`.
    - Why: the two dual-energy series cannot be linked or fused by viewers, and the RT-Struct (`:1296`) references only the first.
    - Fix: generate study and frame UIDs once in `save_dicom_output` and pass them in.

21. **`src/debisim_pipeline.py:2028-2041`** — `recon_images` is keyed by a kV label parsed from the filename.
    - Why: `example_spectrum_160kV_1.txt` and `_2.txt` both give `160kV`, and files without "kV" all fall back to `f'{kvp}kV'`. The second series overwrites the first.
    - Fix: key by spectrum index and keep kV as metadata.

22. **`src/debisim_pipeline.py:2094-2095` and `lib/misc/util.py:1159,1203`** — DICOM spacing and RT-Struct assume recon grid = GT grid = detector pitch.
    - Why: cone-beam templates have no `det_spacing_*`, so spacing falls back to 1.0 while FreeCT uses `ReconFOV=503`/512 and `slice_thickness=1.5` (`scanner_template.py:1333-1336`). `recon_volume[:, :, z]` and `sop_uids[z]` are indexed by GT z.
    - Effect: [INFERENCE] `IndexError` when the recon has fewer slices.
    - Fix: have the scanner expose voxel size and check shapes.

23. **`run_dataset_generator_for_two_view_scanner.py:186-196`** — `rotate_bag` rotates `gt_image_3d` after GT and metadata were saved.
    - Why: saved labels no longer match the projections. The `center` is also given in the wrong axis order and extents.
    - Fix: rotate before saving, or re-save.

24. **`run_dataset_generator_for_two_view_scanner.py:274`** — `run_decomposer` results are never saved.
    - Why: they are only written inside `run_reconstructor`, which this script never calls, so the decomposition is discarded even though the config sets `save_sino=True`.
    - Fix: save `sino_c`/`sino_pe` in the script, or in `run_decomposer` itself.

25. **Whole slice** — there is no seed anywhere.
    - Why: bag generation uses the global `np.random`, noise uses the global torch RNG, and motion uses `np.random.choice` (`src/debisim_pipeline.py:1387,1455,1472`). `spawn` workers do get distinct bags, but nothing is reproducible.
    - Fix: add a `seed` parameter and derive `SeedSequence(seed).spawn(n)[bag_idx]` for numpy and torch.

26. **`lib/__init__.py:36`, `scanner_template.py:1317-1380`, `lib/reconstructor/freect.py:172-176`** — the FreeCT path is Linux-only and unsafe under concurrency.
    - Why: `FCT_TMP_DIR='/home/ubuntu/temp/'` is a fixed shared directory with fixed filenames and is `rmtree`d after each recon, so parallel workers destroy each other's data. `fct_wfbp` is run via `shell=True` string formatting, which breaks on paths with spaces.
    - Effect: all cone-beam FBP configs are unusable on Windows.
    - Fix: `tempfile.mkdtemp()`, an argument list, and a `shutil.which` check.

27. **`src/debisim_pipeline.py:1762`** — BHC construction failure is downgraded to a warning.
    - Why: bags are then silently reconstructed without BHC and mixed with corrected ones.
    - Also: `apply_bhc` (`:329`) is not reachable from config or CLI; `apply_mar` (`:330`) and `MetalArtifactReductor` are never used.
    - Fix: raise unless explicitly disabled, wire the flag, and delete the dead one.

28. **`src/debisim_pipeline.py:25,75-76`** (also `lib/__init__.py:3` and every entry script) — global side effects at import.
    - Why: `warnings.filterwarnings('ignore')` hides log/overflow RuntimeWarnings and pydicom value-validation warnings. `torch.set_default_tensor_type(torch.cuda.FloatTensor)` is deprecated, changes behaviour for every library in the process, and causes item 13.
    - Fix: remove both and pass `device=` explicitly.

29. **`README.md:51-56`** — the README references `environment.yaml`, which does not exist.
    - Why: the repo is `pyproject.toml`/`uv.lock` with Python 3.12, and `pyproject.toml` pins `astra-toolbox` to a `win_amd64` wheel path with no platform marker.
    - Fix: update the README and add markers.

### Minor

30. **`src/debisim_pipeline.py:2193-2212`** — the `'lac'` GT option cannot work.
    - Why: `material(mat,'lac')` is never populated because spectra are always passed as a list, and the liquid branch (`:2206`) uses `lac_1_image_3d` before assignment.
    - Fix: remove the option or implement it.

31. **`lib/misc/util.py:292-300`** — `raise exc` happens before `_io_futures[:] = surviving`.
    - Why: the failed future is never pruned, so every later save re-raises the same stale error, and the newly submitted future is never tracked.
    - Fix: update the list before raising.

32. **`lib/misc/util.py:220-231`** — `read_fits_data` never closes the HDUList and defaults to `field=1`.
    - Why: on Windows this risks a lingering file lock that blocks delete or rewrite, and the writer's default puts data in HDU 0.
    - Fix: `with fits.open(...) as h: return h[field].data.copy()` and default to 0.

33. **`lib/misc/util.py:246-256,517-520`** — FITS writing is non-atomic and the `.fits.gz` name is inconsistent.
    - Why: remove-then-write leaves a gap. On disk astropy gzips by suffix regardless of `compress`; in the archive the same name holds raw FITS. Headers are empty (no units, HU/MHU or spacing).
    - Fix: temp file plus `os.replace`, name archive members `.fits`, add `BUNIT`/`CDELT`.

34. **`src/debisim_dataset_generator.py:200,484`** — in monolithic mode the staging directory is deleted with `debisim_bag.log` inside.
    - Why: nothing adds the log to the archive, so the per-bag log is lost.
    - Fix: `archive.add_raw('debisim_bag.log', …)` before `close()`.

35. **`src/debisim_pipeline.py:479-480`, `run_dataset_generator_for_two_view_scanner.py:281-282`** — `logger.handlers.clear()` drops the `MemoryHandler` without flushing.
    - Why: up to 256 buffered INFO records never reach the file (`util.py:198`), and the same buffering loses the log tail on a hard crash.
    - Fix: flush and close handlers; lower the capacity.

36. **ASTRA object lifetime**
    - `scanner_template.py:1172-1178`: `del self.proj2d_id` without `astra.projector.delete`; leaks one projector per scatter recon.
    - `scanner_template.py:1026,1096`: `sino_mask_id` is never deleted.
    - `src/debisim_pipeline.py:1017`: `cleanup_astra_cache()` runs only after forward projection, so the BP projector created during recon and any object alive when an exception occurs are never freed.
    - Fix: `try/finally` cleanup at the end of each bag.

37. **`lib/misc/util.py:1026-1028,1156`** — DICOM always declares `RescaleIntercept=0`, `RescaleType='HU'`.
    - Why: `img_type='MHU'` volumes (+1000) display 1000 HU off, and the `-990` content threshold then passes every slice.
    - Fix: pass the offset as the intercept.

38. **`lib/misc/util.py:103-104`** — `voxel_to_patient` applies row spacing to X and column spacing to Y, the opposite of the transposed pixel layout.
    - Why: wrong for anisotropic pixels; harmless today because the pipeline passes equal spacings.
    - Fix: swap the two.

39. **`lib/misc/util.py:953-959,981,1064,1245-1248`** — smaller DICOM metadata problems.
    - Photon counts are written into `XRayTubeCurrent`, `Exposure` and `ExposureInuAs`.
    - `'CONE'` maps to `'SPIRAL'` even for circular scans.
    - `save_as` without `enforce_file_format=True` omits the file-meta group length, and Type-1 tags such as `ImageType` are missing.
    - Fix: use private tags for dose and write conformant files.

40. **`src/debisim_pipeline.py:1894,1904,1918`** — `clip(...).astype(int16)` truncates toward zero and floors at −1000.
    - Why: this adds a bias around 0 HU and rectifies air noise. `bhc.py:142` likewise clips negative line integrals to 0 and saturates beyond 50 cm of water.
    - Fix: `np.rint` before the cast and a lower bound of −1024 or lower.

41. **`src/debisim_pipeline.py:1849,1861`** — saved `sino_c`/`sino_pe` are ×10 (`decomp_scale`) and in `(views, cols, rows)` order.
    - Why: `sino_%i.fits.gz` is physical and `(rows, views, cols)`, so the archive mixes units and layouts.
    - Fix: save physical values in one layout.

42. **`src/debisim_pipeline.py:474-475`** — `zd=(shape-zwidth)//2; gt[:,:,zd:-zd]`.
    - Why: a difference of 1 gives `zd=0` and an empty volume; odd differences leave one extra slice.
    - Fix: `gt[:,:,zd:zd+self.zwidth]`.

43. **`src/debisim_pipeline.py:758-762`** — `_compton_lut` is sized from `gt.max()+1`.
    - Why: a shape-list object whose label is absent from the image raises `IndexError`, although `:813-818` handles exactly that case.
    - Fix: reuse the same max-label logic.

44. **`src/debisim_pipeline.py:385,632,1200,2121`** — mutable defaults (`save_images=['gt']`, `sim_args={}`, `images=['gt']`).
    - Also: `:1455` overwrites the caller's `obj_params['objects']`, sampling with replacement.
    - Fix: `None` defaults and `replace=False`.

45. **`src/debisim_pipeline.py:1589,1641`** — `decomposer_args=None` is dereferenced.
    - Also: `type` shadows the builtin; `projector='cpu'` is hard-coded; the `sirz` branches (`:1835`, `:1993-2001`) are unreachable after the assert and use the undefined `self.sirz_decomp`; with one spectrum `self.data1` does not exist.
    - Fix: validate the inputs and delete the dead branches.

46. **`src/debisim_pipeline.py:440-455`** — `phantom_mode` with `slicewise=True` raises `AttributeError`.
    - Why: `BaggageImage2D` has no `create_calibration_phantom`.
    - Also: an unknown shape letter leaves `ind1..3` unbound or stale (`:584-593`, `:708-717`).
    - Fix: guard both.

47. **`src/debisim_pipeline.py:1438,1538`** — `del self.compton_image_3d` after motion sequences.
    - Why: later scatter or GT saves raise `AttributeError`, and `gt_image_3d` is left in the last moved state (numpy when `n_seqs==1`).
    - Fix: restore the originals.

48. **`src/debisim_pipeline.py:1091`** — `os.path.exists(sino_file)` is never true in monolithic mode.
    - Why: the full forward projection is regenerated for a single scatter slice.
    - Also: cone scanners crash here because `_run_recon_fct_wfbp` needs 3-D input.
    - Fix: use the in-memory sinogram and guard on geometry.

49. **`src/debisim_dataset_generator.py:287`** — the default `images_to_save` contains `'c'`.
    - Why: the valid key is `'compton'`, so it is silently ignored.
    - Fix: validate the keys.

50. **`run_dataset_generator.py:92-97`** — `sim_dir`, `num_bags` and `num_workers` from the CLI always override the config.
    - Why: any config run without `--sim_dir` writes into `results/example_default_parallelbeam_2d/`.
    - Also: `num_bags` is documented as a count but must be an iterable; the `--monolithic_output` help says `.tar.gz`/pigz/subprocess while the code prefers `.tar.zst` in a thread (`src/debisim_pipeline.py:343`, `util.py:351`).
    - Fix: default the CLI options to `None` and correct the help text.

51. **Duplicated and dead code**
    - `src/debisim_dataset_generator.py:390-490` duplicates `_process_single_bag` (`:72-208`), and the two-view script duplicates it again.
    - `src/debisim_pipeline.py:495-545` vs `:650-675` and `:560-605` vs `:695-730` are copy-pasted.
    - Unused: `DEFAULT_FWD_MODEL_ARGS` (`:208`), `nn`, `Poisson`, `Normal`, `regionprops`.
    - `_raw_sinograms` (`:1312`) pins a second copy of every sinogram.
    - `ref_image_gpu` is pre-allocated at `:920` and then reallocated three times per keV (`:935-937`).
    - Fix: one shared per-bag function and helpers.

52. **`lib/__init__.py:31,38,40,61-63`** — stale constants: `a.out`, `SPECTRUM_FILE_NAME` under `SCANNER_DIR`, and the non-existent `phantom_shape_lists`, `src/gui`, `src/scripts`, `src/simulator`.
    - Also: importing as `lib.__init__` creates a second module object.
    - Fix: prune and use `from lib import …`.

53. **`lib/misc/util.py:10,15,26`** — `from numpy import *` and `from lib.__init__ import *` are re-exported to every `import *` consumer.
    - Why: this shadows the builtins `min`, `max`, `sum`, `abs`, `round`, `any`, `all`. The unused `scipy.misc` import is deprecated.
    - Fix: explicit imports and `__all__`.

54. **`lib/misc/benchmark.py:159-171`** — `sys.stdout` is not restored on exception and is reset to `sys.__stdout__` rather than its previous value.
    - Also: log names have minute resolution, so runs can collide.
    - Fix: `try/finally` and save the previous stream.

55. **`lib/reconstructor/freect.py:84,178-182`** — small defects.
    - `reshape(-1, w, h)` should be `(h, w)` for non-square images. [INFERENCE] based on row-major output.
    - The `else` after `check_call` is unreachable.
    - `bytes` shadows the builtin, and there are unused imports.

56. **`test_simulator_for_artifact_generation.sh:7,42,48`, `simulate_ct_phantoms.sh:3,36-42`** — shell quoting and path problems.
    - The default `IN_DIR` contains a space (the README uses an underscore) and is expanded unquoted, so argparse fails.
    - `python scripts/…` is relative to the current directory, not `$ROOT_DIR`.
    - Help and error text is copy-pasted, and an unknown option exits 0.
    - Fix: quote, `cd "$ROOT_DIR"`, `set -euo pipefail`.

57. **`scripts/test_*.py`** — these are named like tests and run argparse at module level.
    - Why: [INFERENCE] with no `testpaths` in `pyproject.toml`, a bare `pytest` at the root collects them and errors.
    - Fix: rename them or set `testpaths = ["tests"]`.

58. **`scripts/create_acr_phantom_simulation.py:62,89`** — `offset=-332+300` assumes a 600-px grid but `image_dims` is set to 512.
    - Why: the phantom sits 44 px off-centre.
    - Fix: `offset = image_dims[0]//2 - 332`.

### Overall assessment

- The `create_parallel_scanner` chain (mm geometry, ×10, `img_scale=1`, int16 HU clip, `spawn` workers, spectrum/μ indexing from 10 keV, high/low spectrum order) is internally consistent; every other scanner template and every auxiliary entry point is currently broken, either by wrong HU scaling or by `NameError`/`TypeError`/`KeyError` on first use.
- The physics gaps that affect even the working path are the count- versus energy-weighted mismatch between forward model, BHC and decomposer, the gain-dependent Poisson model, the one-view-step rotation, and liquids missing from GT PE/Zeff/LAC2.
- Failure handling is the main engineering risk: swallowed worker exceptions, archive joins with unverified timeouts, global warning suppression and unseeded RNG mean a run can finish "successfully" with missing, truncated or irreproducible data.
## C. Bag generator, voxelizer, STL loader

Static reading only; nothing was executed. Library behaviour was checked against the sources in the repo's `.venv` (numpy 2.2.6, scikit-image 0.26.0, scipy 1.17.1). Paths are relative to the repo root.

### Critical

1. `lib/bag_generator/baggage_creator_2d.py:601` (also `:242-251`, `:317-318`) — bare `max()`/`min()` resolve to NumPy's functions, so `BaggageImage2D.__init__` crashes.
   - Why: `from numpy import *` (`:31`) exports `max`/`min`/`round` in NumPy 2.x, so `max(2*bb_h+2*bb_t, img_vol[2])` becomes `np.max(scalar, axis=350)` and raises `AxisError`.
   - Fix: use `builtins.max/min` as the 3D file does, and drop the star import.

2. `lib/bag_generator/baggage_creator_2d.py:1223` and `:694` — the 2D signatures do not accept what the pipeline and shipped config pass.
   - Why: `src/debisim_pipeline.py:461-463` calls `create_baggage_image(..., prevent_overlap=...)`, and `configs/config_default_parallelbeam_2d.py` passes `stl_pool_config` and `stl_only` through `**_bag_args`. Both raise `TypeError`.
   - Fix: align the 2D signatures with 3D, or filter the kwargs in the pipeline.

3. `lib/bag_generator/baggage_creator_2d.py:27-28`, `:217-218`, `:1717` — `disk` is shadowed, breaking 2D liquids and sheets.
   - Why: `from skimage.draw import *` after `from skimage.morphology import *` makes `disk` the coordinate function `disk(center, radius)`. `disk(self.cntr_thickness)` raises `TypeError`, and `binary_erosion(..., selem=)` no longer exists (the parameter is `footprint`).
   - Effect: in `apply_liquid_container_rule` the bare `except: pass` (`:226`) swallows it, so 2D liquids are never filled while the shape list says they are. In `inflate_sheet` it is uncaught, so any sheet crashes.
   - Fix: import `skimage.morphology.disk` explicitly under another name and use `footprint=`.

4. `lib/bag_generator/image_voxelizer_3d.py:238,416` and `:255,305,388,432` — `ImageVoxelizer3D` cannot draw any shape on NumPy 2.x.
   - Why: `np.lib.index_tricks` raises `AttributeError` ("now private"), which kills ellipsoids and boxes. `max(mx,bx)` is NumPy's `max` (via `mu_database_handler *` → `util.py:10`), which raises `AxisError` for cylinders and cones.
   - Fix: use `np.mgrid` and `builtins.max`.

5. `lib/bag_generator/shape_list_handle.py:291-295` with `lib/bag_generator/baggage_creator_3d.py:971,1005-1012,1973-1991` — millimetres and voxels are mixed in the bag geometry.
   - Why: the pipeline passes `gantry_dia` in mm (`src/debisim_pipeline.py:421-422`), so `bb_h = gantry_dia//4-1` is in mm but is used as a voxel count, while `img_ctr` is computed from `vol_dim` in voxels. The background is drawn on a `gantry_dia²` canvas and then resized, but the content cube is not.
   - Effect, by arithmetic for `configs/config_default_parallelbeam_3d_dect.py:52-56` (1024 mm, 2 mm/voxel, 512×512×350): `bb_h=255`, `img_ctr=[112,256,175]`. The content block is rows 0–367 × cols 1–511 and overwrites the resized table (rows 189–204), tray (126–188) and bag outline. The top 143 cavity rows are cropped, and objects near the lateral walls fall outside the FOV disk (radius 230) and are masked by `gantry_cavity` (`:1993`).
   - Fix: pass the diameter in voxels (`img_vol[0]`) and scale the hard-coded offsets (42/40/60/120/150 px) by pixel size.

6. `lib/bag_generator/baggage_creator_3d.py:1327-1328,1426-1427,1632-1633` against `:1975-1991` — objects are placed over a cavity depth that ignores `n_slices`.
   - Why: z-poses are sampled over the full cubic cavity (`2*bb_h = gantry_dia/2-2` voxels), but only the central `n_slices` are exported.
   - Effect: 1024 mm / 350 slices (default and runpod configs) discards about 31% of the depth; 512 mm / 64 slices discards about 75%. Objects are cut flat or vanish entirely, yet remain in `param_file` with `threat=True`.
   - Fix: use a z-extent of `min(2*bb_h, img_vol[2])` for the pose range and boundary clamp, and drop objects with zero voxels from the shape list.

7. `lib/bag_generator/baggage_creator_3d.py:1514-1516` and `:1531-1534` — liquid labels collide when STL containers and primitives are mixed.
   - Why: STL liquid containers take `lqd_label` from `self.lqd_count` (starting at `4+N`), then `self.lqd_count = self.end_label` resets it to the same `4+N`. Primitive liquids reuse those labels.
   - Effect: the pipeline maps material by label (`src/debisim_pipeline.py:828-836`, last one wins), so two liquid bodies share a label and one material. If the STL count exceeds `number_of_objects`, liquid labels collide with solid STL labels instead.
   - Reached by: `stl_only=False` configs such as `configs/config_default_parallelbeam_3d.py`, whenever the liquid-container pool is non-empty.
   - Fix: allocate all labels from one monotonically increasing counter and never reset it.

8. `lib/bag_generator/baggage_creator_3d.py:1689,1734,1743,1888` (2D `:1079,1126,1135`) — top-up targets reuse a label and a pose array.
   - Why: `change_object_material` closes over the loop variables `i` and `c_pose`. Every extra target gets the label of the last primitive, and all of them share one `c_pose` ndarray (`Object3D` stores it without copying, `:241-292`), which placement mutates in place.
   - Effect: several objects of different material share one GT label, and later objects start their drop from the previous object's resting pose.
   - Related: in 3D the function is defined inside the `for` loop, so it is a `NameError` if the loop never ran (`remaining <= 0`).
   - Fix: pass `label` and `pose` explicitly, allocate fresh labels, and copy the pose in `Object3D.__init__`.

### Major

**Placement and collision**

9. `lib/bag_generator/baggage_creator_3d.py:2175,2246` (2D `:1477,1532`) — false oscillation detection stops objects mid-air.
   - Why: `pose_list` stores the same ndarray that is mutated in place, so `prev_pose = pose_list[-2]` is always equal to the current pose. From the third overlap iteration `osc_cond` is always true: the object is lifted, lateral shifts are disabled, and `LATERAL_OSC_FLAG` stops the drop.
   - Fix: `pose_list.append(bag_obj.pose.copy())`.

10. `lib/bag_generator/baggage_creator_3d.py:1327-1329,1424-1428,1630-1634` with `:2096-2143` — objects are truncated at the cavity walls.
    - Why: the lateral start pose is uniform up to `upper - 2*min_dim` regardless of object size, and `_adjust_for_boundaries` crops anything past the wall. A 250-voxel STL in a 510 cavity is plane-cut roughly 45% of the time.
    - Fix: sample the pose in `[lower, upper - obj.dim]` and shift instead of cropping.

11. `lib/bag_generator/baggage_creator_3d.py:2086,2475` — objects ignore the bag shell and prior image.
    - Why: `get_overlap` zeroes boundary voxels, so objects pass through and overwrite them, and `ground_y` is the cube floor rather than the STL bag floor. The comment at `:980` says the boundary is used for overlap.
    - Effect: with `use_stl_bag=True` and a non-cubic bag, objects rest outside the bag.
    - Fix: collide against the shell and derive the ground from the bag interior.

12. `lib/bag_generator/baggage_creator_3d.py:1036-1093` against `:1012` — the default bag outline survives next to the STL bag.
    - Why: `replace_boundary_with_stl` only edits `ws_bag`. The extruded polygon outline baked into `virtual_bag` at init lies outside the copied cube when the diameter matches the image size, so the output has both.
    - Fix: rebuild the background without the outline when an STL bag is used.

13. `lib/bag_generator/baggage_creator_3d.py:971,982-990,1078` — the working volume is too small for the boundary walls.
    - Why: `size = max(gantry_dia//2, nz)` gives `size//2 - bb_h - bb_t = -2`, so the slice wraps and the "boundary cube" ends up as 7 corner voxels. Every shipped config has `nz <= gantry_dia//2`.
    - Fix: `size = max(2*(bb_h+bb_t), nz)` as the 2D file does.

14. `lib/bag_generator/baggage_creator_3d.py:2464,2496` — gravity uses a fixed 50-voxel step.
    - Why: overlap is only tested at 50-voxel landing positions, so small objects tunnel through thin objects and sheets. The step is in voxels, so behaviour changes with pixel size.
    - Fix: step by 1, or do a swept or bisected collision test.

15. `lib/bag_generator/baggage_creator_3d.py:2052-2059` (2D `:1376`) — `prevent_overlap` is a no-op and the no-rule branch always fails.
    - Why: `add_object` ignores `with_overlap_rule` whenever gravity is on, although the config and log say otherwise. The no-rule branch assigns `data` (size `dim`) into a slice of size `dim//2`, raising `ValueError`.
    - Fix: honour the flag and slice with `dim`.

**Shape geometry**

16. `lib/bag_generator/baggage_creator_3d.py:490-498,639-648`, `lib/bag_generator/image_voxelizer_3d.py:300-301`, 2D `:339-341` — cylinder and cone azimuth is effectively never applied.
    - Why: the azimuth is computed as `arccos(dx/dy)` (a tangent ratio, NaN when above 1) and passed as `deg2rad(rho)` to `ndimage.rotate`, which expects degrees. The rotation is at most about 0.05°.
    - Effect: random cylinders and cones only ever tilt in the axis-0/axis-2 plane. The voxelizer's cylinder and cone disagree with each other (`deg2rad` vs `rad2deg`, `:301` vs `:383`) and with the creator's convention.
    - Fix: `rho = np.degrees(np.arctan2(dy, dx))`, with one shared helper.

17. `lib/bag_generator/baggage_creator_3d.py:551,573,605` (voxelizer `:336`) — the cone taper is wrong.
    - Why: `arcsin(rd/dist)` is used where `dist` is the axis length, so the half-angle should be `arctan`. The radius reaches `radius2` early, and in the `r1 > r2` branch there is no lower clamp, so it can shrink below `radius2` to nothing.
    - Effect: the apex marker lookup then raises `IndexError`, which the bare `except` at `:277` hides behind a retry with `center2+5`. When `rd > dist` the NaN path silently produces a cylinder.
    - Fix: linear interpolation `r1 + (r2-r1)*k/dist`.

18. `lib/bag_generator/baggage_creator_3d.py:329-331` (2D `:220-222`) — liquid fill level is biased high.
    - Why: `e_fill_img[:e_fill] = 0` counts from row 0 rather than `e_row.min()`, so the air gap is short by the wall thickness. Small containers end up completely full.
    - Fix: `e_fill_img[:e_row.min()+e_fill] = 0`.

19. `lib/bag_generator/baggage_creator_3d.py:262,277,334,621,626` (2D `:226,1778`) — bare `except:` hides real failures.
    - Why: when erosion leaves nothing (wall too thick), the handler prints "Liquid Exception!" and the object stays solid while `lqd_flag`, `lqd_label` and `lqd_material` remain in the shape list. `MemoryError` and `KeyboardInterrupt` are swallowed too.
    - Fix: catch specific exceptions and clear `lqd_flag` on failure.

**Sheets**

20. `lib/bag_generator/baggage_creator_3d.py:2506-2509` — the sheet collision test never fires.
    - Why: `COLL_FLAG` indexes `ws_bag` with object-local `curve_pts`, without adding the pose, so it probes the volume corner.
    - Fix: add `bag_obj.pose` before indexing.

21. `lib/bag_generator/baggage_creator_3d.py:2338,2341` (2D `:1620`) — sheet corner handling uses the wrong frame and misses a corner.
    - Why: `np.clip(curve_pts, 0, 2*bb_h-1)` clips working-volume coordinates as if the cavity started at 0, which is wrong whenever `size//2 != bb_h` (2D is offset by `bb_t`; 3D when `nz > gantry_dia//2`). `range(3)` adjusts only three of the four corners.
    - Fix: clip to `[size//2-bb_h, size//2+bb_h-1]` and loop over `range(4)`.

22. `lib/bag_generator/baggage_creator_3d.py:2390-2398,2452-2453` — sheet thickness is not what was requested.
    - Why: the sheet is dilated with `ball(thickness)` inside an array that is exactly the curve bounding box. Thickness is `2t+1` where it fits and is clipped at the bounding-box faces (a flat sheet stays one voxel thick).
    - Related: `bag_obj.dim` is not updated after deformation, so the following `_adjust_for_boundaries` (`:2573`) crops with stale dimensions and a second, possibly shifted, copy is placed.
    - Fix: pad the bounding box by the radius, use `ball(t//2)`, and refresh `dim`.

**Bookkeeping in `create_random_object_list`**

23. `lib/bag_generator/baggage_creator_3d.py:1803-1811` (2D `:1052-1060`) — the metal-budget shrink does nothing useful.
    - Why: `bin_data[max-min, max-min, max-min]` indexes one voxel instead of slicing, and the result is assigned to `curr_obj.label`. `curr_obj.data` is never resized.
    - Effect: the budget is debited by the shrunk volume, the object keeps its full size, and `label` becomes 0 or `label` (a metal sheet can be drawn with label 0).
    - Reach: needs `metal_amt > 225`; the shipped 3D DECT config uses `1e2`.
    - Fix: slice by the bounding box and assign `curr_obj.data` and `dim`.

24. `lib/bag_generator/baggage_creator_3d.py:1650,1758` with `:1463` — the target cap can be bypassed.
    - Why: the cap is tested with `==`, and STL threats increment `target_counter` without limit, so once it exceeds `num_range[1]` the cap never triggers.
    - Fix: use `>=`.

**Units**

25. `lib/bag_generator/baggage_creator_3d.py:1513,1643,1721`, `:1059-1065`, `:1589-1610` — physical sizes are voxel counts.
    - Why: `dim_range`, sheet thickness and `z_inc` are all voxels, so sizes scale with pixel size. Container wall thickness is drawn from `sheet_dim_list` (2–9 voxels, i.e. 4–18 mm at 2 mm/voxel). The STL bag is always rescaled to `2*bb_h` voxels (about 1 m at 2 mm) while STL contents keep true size. `mm_per_voxel` must be hand-synced with the scanner.
    - Fix: specify everything in mm and convert with the scanner voxel size.

**Reproducibility and resources**

26. `lib/bag_generator/baggage_creator_3d.py` throughout (e.g. `:1332,1375,1545,1897`) and 2D — randomness is unseeded.
    - Why: generation uses global `np.random.*` plus Python `random.shuffle`. There is no seed parameter and nothing is recorded in the metadata, so a bag cannot be regenerated.
    - Fix: one `np.random.Generator` per bag, seeded and logged, used for the shuffle too.

27. `lib/bag_generator/baggage_creator_3d.py:971-972,1012,1993,310,443-445,1417,1619` — avoidable memory blow-up.
    - Why: `ws_bag`, `boundary` and `virtual_bag` are float64 for labels below 100 (1024²×512 is 4.3 GB each, plus temporaries from `*np.ones` and `*gantry_cavity`). Per-object `data` is int64. Cylinders allocate four or more `(2r+dist)³` float64 cubes plus rotated copies. Every STL mask is kept in `geom['mask']`, flows into `sf_obj_list`, and is pickled (`:2031`).
    - Fix: `uint8`/`int16` volumes, bool masks sized `(2r+1, 2r+1, dist)`, and strip `mask` from the metadata.

28. `lib/misc/util.py:191-213` — log handlers accumulate.
    - Why: `get_logger('BAG_CREATOR', logfile)` adds a new file and stream handler on every call to the same named logger and never closes them. In a sequential multi-bag run, bag k logs k times and writes into all previous bags' log files, and the handles leak (file locks on Windows).
    - Fix: clear and close existing handlers, or use a per-bag logger name.

**Voxelizer and STL loader**

29. `lib/bag_generator/image_voxelizer_3d.py:156-199` — unknown shapes and labels are mishandled.
    - Why: shapes `'T'`, `'S'` and `'M'` fall through the `if/elif` chain, so `obj_mask` is unbound on the first object or stale afterwards, and the previous object is repainted with the new label. Labels are `k+1` (list index) while the pipeline maps materials by `sf_obj['label']` (`src/debisim_pipeline.py:830`).
    - Fix: `else: continue` or raise, and write `sf_obj['label']`.

30. `lib/bag_generator/image_voxelizer_3d.py:255-262` (same in every `_draw_*`) — each object costs a full-volume shift.
    - Why: every object allocates a full-volume float64 buffer and runs `ndimage.shift` over it, which is about 1.6 GB twice per object at 664²×450.
    - Fix: paste the small mask at integer offsets.

31. `lib/misc/stl_loader.py:165-175` — a failed voxelization becomes a silent 2×2×2 "object".
    - Why: the fallback emits only a `warnings.warn`, which `lib/__init__.py:3` suppresses globally, and the cube is then cached to `.npy`. The same fallback exists at `lib/bag_generator/baggage_creator_3d.py:789-795`.
    - Effect: a threat entry can be an 8-voxel cube, permanently.
    - Fix: raise or skip the asset, and never cache the fallback.

32. `lib/misc/stl_loader.py:62,175` — the cache is written non-atomically next to the asset.
    - Why: `np.save` writes directly to the final path. [INFERENCE] With the spawn worker pool, a concurrent `np.load` can read a partial file. A read-only asset directory crashes.
    - Fix: write to a temp file and `os.replace`, or use a dedicated cache directory.

33. `lib/misc/stl_loader.py:73,117` — units and grid size are unchecked.
    - Why: an unknown `mesh_units` silently means mm, and `np.zeros(grid_shape)` has no cap. A mm mesh under the default `'m'` asks for a grid 1000× larger per axis and hits `MemoryError`.
    - Fix: raise on an unknown unit and sanity-check the extents.

**Other**

34. `lib/bag_generator/shape_list_handle.py:222-241` — geometry validation is a no-op.
    - Why: `list(...).sort()` returns `None`, so every `assert keys == geom_keys` compares `None == None`.
    - Fix: compare `sorted(...)`.

35. `lib/bag_generator/baggage_creator_3d.py:958` (2D `:586`) — the default constructor crashes.
    - Why: `gantry_dia = self.img_vol[0]` runs before `self.img_vol` is assigned, so the documented `BaggageImage3D(prior_image=...)` usage raises `AttributeError`.
    - Fix: use the `img_vol` argument.

36. `lib/bag_generator/baggage_creator_2d.py` as a whole — about 1,800 lines are a diverged copy of the 3D file.
    - Why: the 3D fixes (`builtins.max`, local-slice overlap, plane clamping, STL support, `prevent_overlap`) never reached it, and `change_object_material` is defined twice (`:934`, `:1079`). Chained `from x import *` across `util`/`ctlib`/`skimage`/`numpy` is the root cause of items 1, 3 and 4.
    - Fix: a shared base class and explicit imports.

### Minor

37. `lib/bag_generator/baggage_creator_3d.py:403-405` and the bounding-box crops (`:422`, `:516`) — boxes are `dim+1` voxels and every crop keeps one extra zero slice, so objects rest one voxel above ground. Disk centres are `radius+1` in a `2r+1` array (`:578,610`; voxelizer `:285,351,368`), and `:614` adds a stray voxel below the cone base. Fix: consistent half-open ranges.
38. `lib/bag_generator/baggage_creator_3d.py:2110-2143` — when an object lies fully outside, `dim` becomes ≤ 0; `data[-0:]` keeps the whole object and negative values slice arbitrarily. Fix: drop the object when `dim <= 0`.
39. `lib/bag_generator/baggage_creator_3d.py:1995,2001-2013` — `param_file` aliases `bg_sf_list`, and the shallow `obj_dict.copy()` (`:237`) mutates the shared `geom`, so a second `create_baggage_image` call duplicates entries and double-offsets `base`/`apex`. `:2010` uses `size/2` where others use `size//2`. Fix: deep-copy.
40. `lib/bag_generator/baggage_creator_2d.py:1318-1335` — shape-list centres are built from the un-placed originals (initial spawn pose), not the per-slice deep copies. Fix: record per-slice poses or omit the centre.
41. `lib/bag_generator/baggage_creator_2d.py:1289-1297` — the z-copy takes `2*bb_h` slices from `ws_bag`, which raises a broadcast error when `nz < 2*bb_h`; otherwise slices outside the central band are generated and discarded. Fix: copy `range(nz)` directly.
42. `lib/bag_generator/baggage_creator_2d.py:245` — `ellipse(..., rotation=theta[0])` passes degrees where radians are expected. Fix: `np.deg2rad`.
43. `lib/bag_generator/baggage_creator_3d.py:1401-1403` — `rescale(mask.astype(float), order=0)` enables anti-aliasing when downscaling a float image, and `.astype(bool)` then turns the blur halo into dilation. Fix: pass the bool mask or `anti_aliasing=False`.
44. `lib/bag_generator/baggage_creator_3d.py:777-779` — three sequential nearest-neighbour rotations. [INFERENCE] Thin STL features such as blades and barrel walls pick up holes. Fix: one composed `affine_transform`.
45. `lib/bag_generator/baggage_creator_3d.py:1757-1761` — the "too many targets" branch passes `target_dict['is_liquid']` as `contains_liquid`, so with `is_liquid=True` it adds another target liquid, even to sheets and custom shapes. Fix: pass the object's own flag and force a non-target liquid.
46. `lib/bag_generator/baggage_creator_3d.py:1833-1893` — the top-up loop reuses `min_dim`/`max_dim`/`diff_dim` leaked from the last iteration (possibly metal size 3–5), and `np.random.choice(target_list)` raises on an empty list. Fix: reset the dimensions and guard the empty case.
47. `lib/bag_generator/baggage_creator_3d.py:1203-1209` — phantom metadata records the corner in working-volume coordinates as `center` and labels cylinders as `'B'`. Fix: true centre in image frame and shape `'Y'`.
48. `lib/bag_generator/baggage_creator_3d.py:1261-1262` (2D `:708-709`) — mutable dict defaults for `metal_dict` and `target_dict`. Fix: `None` plus an in-body default.
49. `lib/bag_generator/shape_list_handle.py:583-635` — `_insert` and `_delete` are broken (liquid label changed once per loop pass, cascading relabel, `list.remove` while indexing) and unused. `get_table_img`, `get_tray_img`, `get_bag_boundary` (`:415-581`) and `default_sim_object` are dead and hard-code 664. Tray and table `center` equals the bag centre (`:391,400`). Fix: delete.
50. `lib/misc/stl_loader.py:197` — `np.moveaxis(mask, 1, 0)` is a transposition, so the object is mirrored; the docstring says "swap". Fix: `np.rot90` in that plane.
51. `lib/misc/util.py:220-231` — `read_fits_data` never closes the HDU list, and its default `field=1` cannot read files written by `save_fits_data` (primary HDU, index 0). Fix: `with pyfits.open(...)` and consistent HDU selection.
52. `lib/bag_generator/image_voxelizer_3d.py:221` — returns `(compton, labels)` while the module docstring shows `(gt_image, compton_image)`. Fix: correct the docstring.
53. `lib/bag_generator/baggage_creator_2d.py:663-691,1678` — duplicated init log block and unused `get_2d_plane`. Fix: delete.

### Overall assessment

- **Correctness:** the 2D creator and `ImageVoxelizer3D` do not run on the locked NumPy 2 / scikit-image 0.26 environment. The 3D creator runs, but label uniqueness is broken in two paths (items 7, 8), and the mm/voxel mismatch plus z-crop (items 5, 6) mean the default DECT configs emit volumes that disagree with their own metadata.
- **Physical realism:** placement is heuristic. Objects are plane-cut at walls, pass through the bag shell, can hang mid-air, and all sizes are voxel counts with no mm conversion. Cylinder and cone orientation and cone taper are geometrically wrong.
- **Practice:** star-import chains, bare excepts, globally suppressed warnings, unseeded global RNGs, float64 label volumes and a 1,800-line 2D/3D fork are the root causes. Fix imports, seeding, the label allocator and the mm→voxel conversion before trusting generated datasets.
## D. Tests, packaging, Docker/CI, configs, docs

Static reading only; nothing was executed, built or modified. Evidence comes from the cited lines plus read-only `git ls-files` / `git status` / `git cat-file -s` and diffs. Items marked `[INFERENCE]` depend on behaviour I could not confirm by reading.

### Critical

1. `docker/Dockerfile:33`, `.github/workflows/workflow.yml:16` — `COPY deps/Gpufit_build /build/src` copies a directory that is not in the repo. `git status` shows `?? deps/Gpufit_build/` (a nested, private git repo; no `.gitmodules`), so the CI build fails on any clean checkout. Fix: add it as a pinned submodule, or clone a pinned commit inside the Dockerfile.

2. `docker/extra/Dockerfile:16` — CMD passes `--compressed_dicom`, but the parser defines `--compress_dicom` (`run_dataset_generator.py:68`). argparse rejects it as unrecognised, so the container exits at start. Fix: rename the flag in the CMD.

3. `pyproject.toml:34-35`, `.gitignore:165`, `uv.lock:10-14` — `astra-toolbox` and `pygpufit` are pinned to local wheel paths, but `*.whl` is gitignored and neither wheel is tracked. The ASTRA wheel is also `cp312-win_amd64` with no platform marker. `uv sync` therefore fails on every fresh clone and can never work on Linux. Fix: use PyPI `astra-toolbox` (as `docker/pyproject.docker.toml` already does), add `sys_platform` markers, and publish the pygpufit wheel as a release artifact.

4. `configs/config_default_parallelbeam_2d.py:99` (and 9 other configs, e.g. `config_default_parallelbeam_3d_dect.py:110`) — `os.listdir(CUSTOM_SHAPES_DIR)` runs at import. `examples/custom_shapes/` is not tracked (`.gitignore:198`; only `examples/__init__.py` is in git), so the README quick-start (`README.md:110`) raises `FileNotFoundError` on a fresh clone. Fix: guard with `os.path.isdir`, or track a `.gitkeep`.

5. `deps/gpufit/kn_pe.cuh:19`, `deps/gpufit/gpufit.py:63-64`, `deps/gpufit/constants.h:20-21`, `deps/gpufit/material_basis.cuh:78-79` — the tracked Gpufit patch files are stale against the Python consumer and against the library actually built.
   - **PE basis:** the kernel uses `pow(e, -3)`, while `lib/misc/ctlib.py:115-122` uses `(60/e)**3`. `de_decomposer.py:332-339` builds the Jacobian spectra with the Python version. A build made per `README.md:72-74` gets model value and derivative differing by 60³, and Z_eff off by the `Kp` normalisation.
   - **Model IDs:** tracked files say `COMPTON_PE=13`, `MATERIAL_BASIS=14`; the built fork and the installed `.venv/.../pygpufit/gpufit.py:65-66` use 17/18 (13/14 are `SPLINE_4D/5D`).
   - **User-info layout:** tracked `material_basis.cuh` reads two basis arrays; the fork reads four (`m1_h, m1_l, m2_h, m2_l`).
   - Fix: delete `deps/gpufit/*.cuh|.h|.py` and build only from the pinned fork, or regenerate them from it.

### Major

**Tests that cannot run, cannot fail, or assert the wrong thing**

6. `pyproject.toml:42-45` — no `testpaths`. A bare `pytest` also collects `scripts/test_*.py` (module-level `parser.parse_args()`), `configs/config_axis_test.py`, `configs/config_runpod_threat_demo_test.py` (builds a 1024×1024×350 scanner at import) and `deps/Gpufit_build/**/tests`. `.pytest_cache/v/cache/lastfailed` lists exactly these as failures. Fix: `testpaths = ["tests"]`.

7. `tests/test_transformations.py:879,923,997,1040`, `tests/test_scale_consistency.py:443` — these run ASTRA CUDA projection/FBP (`scanner_template.py:661,757` are GPU-only) but are not marked `slow` and have no GPU guard. Only `tests/integration/test_mini_pipeline.py:23-25` checks for CUDA, and there is no `conftest.py`. `pytest -m "not slow"` on a CPU machine fails rather than skips. The marker text (`pyproject.toml:44`, "require pre-computed pipeline output") is also wrong for about 34 of the 54 slow tests. Fix: add a `gpu` marker with an auto-skip in `conftest.py`.

8. `tests/test_calibration_accuracy.py:22-24,45-48` — `RESULTS_DIR` is `results/diagnostic_cylinders/simulation_001`, which no config produces. `config_dicom_diagnostic.py:22` says `results/dicom_diagnostic/`, and the CLI overrides it anyway (`run_dataset_generator.py:94`). All 20 slow tests here — the only ones checking HU, Z_eff and DICOM against reference — skip forever. Fix: generate the data in a fixture, or take the path from an environment variable and fail when it is set but missing.

9. `tests/integration/test_mini_pipeline.py:148-152` — looks for `*gt*label*.fits*` under `images/`, but the pipeline writes it to `ground_truth/gt_label_image.fits.gz` (`src/debisim_pipeline.py:198-201,278,2133`). This fails even on a GPU machine. Fix: glob `ground_truth/`.

10. `tests/test_hu_calibration.py:76-102` — asserts that `default_scanner_parallel.recon_params['mu_w']` is not None and differs from the computed water LAC by more than 0.01 ("proves the hardcoded values are WRONG"). The test passes because a defect exists and will fail when it is fixed. That template (`template_default_parallelbeam_scanner.py:57`, `lac_1=0.155` for a 130 kVp spectrum, `img_scale=2.0`) is what the README quick-start config uses (`config_default_parallelbeam_2d.py:42-44`). `tests/test_scale_consistency.py:115` likewise notes "wrong for FBP_CUDA" with no assert. Fix: set `mu_w=None` in the template and invert the test.

11. `tests/test_transformations.py:69,150,207,337,402,434,1105,1116,1151` — about 35 tests exercise only NumPy or literals. Examples: `np.transpose` shapes, `-log(exp(-x)) == x`, an HU formula retyped with `mu_w = 0.2374`, a `/N*N` round trip, and `teflon_density > water_density`. None calls project code. Fix: delete them, or call `run_reconstructor` / the pipeline's own HU helper.

12. `tests/test_sinogram_accumulation.py:92-130,171-213,321-398`, `tests/test_scale_consistency.py:153-183`, `tests/test_polychromatic_chain.py:63-92,146-175,185-215,394-465` — arithmetic on literals (`0.24*0.1*10 == 0.24`, a zeros array has its own shape) or NumPy re-implementations of the energy loop. `generate_polychromatic_ct_projection` is never called. The narratives are also stale and contradict each other: `test_polychromatic_chain.py:8-18` and `test_sinogram_accumulation.py:321-330` describe `self.scale=0.1` and photon-weighted `mu_w` as live bugs ("water reconstructs to -640 HU"), while `test_scale_consistency.py:66` and `test_polychromatic_chain.py:94` assert the opposite design. Fix: replace with one CPU test that drives the real accumulation function with a stub projector.

13. `tests/test_decomposer.py:23-65,183-231` — re-implements the code under test, and the copy has drifted. `test_default_init_val_nonzero` sets `d.init_val` itself and then asserts it. The auto-estimate tests use 0.3/0.7 weights and a 0.1 fallback; the real code uses 0.2/0.8, floors of 0.01/0.05 and a 0.5 fallback (`cdm_decomposer.py:329-337`). Fix: extract the estimator into a function and test that.

14. `tests/test_decomposer.py:119-176` — the Z_eff tests are circular. `test_zeff_formula_scalar` retypes `Kp=(1/2.501)*60**(3/3.5)`. `test_zeff_water_from_known_pe_compton` inverts the same formula to get the input. `test_kp_unified_across_codebase` never imports `de_decomposer`. Nothing checks that water's actual PE/Compton coefficients give about 7.4. Fix: compute both coefficients from `MuDatabaseHandler.material('water')` and assert Z_eff ≈ 7.42.

15. `tests/test_transformations.py:753,870,581,621,916`, `tests/test_scale_consistency.py:230,257`, `tests/test_calibration_accuracy.py:40,697,718` — tolerances accept wrong physics. Examples: FBP LAC ±30 % ("THE critical test"), water at ±200 HU on a noiseless linear round trip, 60 % of profile points within 20 %, and `test_dense_materials_positive_hu` passing at -499 HU. `test_transformations.py:916` only requires `ratio > 0.3` and justifies it with "ASTRA divides by 2 (half-angle)", which is not ASTRA behaviour. Several tests have no meaningful assert at all: `:329` (`> -1.0`), `:489-506`, `:1040-1077`, `:1165-1182`. Fix: tighten to about 2–3 % / ±20 HU for noiseless phantoms and assert the printed ratios.

16. `tests/test_bhc.py:80-120` — the "cupping reduced" test feeds a perfectly linear sinogram (`sino[d] = path * 0.18`, line 97), so `err_orig == 0` and the assert `err_corr <= err_orig + 0.1` only bounds BHC distortion. Line 59 (`corrected >= large*0.99`) also permits a decrease. No test compares the LUT to the forward model, and the two differ: `lib/forward_model/bhc.py:110` weights by `spec`, the pipeline by `spec*e` (`src/debisim_pipeline.py:944`). Fix: build the input from the polychromatic model with the pipeline's weights and assert linearity.

17. `tests/` (gaps) — nothing in the CPU-runnable suite executes these: the energy loop and noise, the HU/MHU conversion in `run_reconstructor`, `CDMDecomposer.decompose_dect_sinograms` (a CPU solver exists), `MetalArtifactReductor`, scatter/ring/motion, XCOM compound creation, the 2D bag creator, cone-beam, and the multi-worker path. `tests/test_pipeline_imports.py:247-277` checks only `callable(getattr(...))`. The single end-to-end module is GPU-gated and asserts only that files exist, values are finite and the range exceeds 10 (`test_mini_pipeline.py:220`). Fix: add CPU tests for the decomposer round trip, HU conversion and noise statistics.

18. `configs/*.py`, `src/`, `lib/` — no seed anywhere (grep for `seed` across `src lib configs run_*.py benchmarks` returns nothing). Bag geometry and Poisson/Gaussian noise are irreproducible, and no test can pin outputs. Fix: add a `seed` config parameter applied to `numpy`, `random` and `torch`, derived per bag.

**CI and Docker**

19. `.github/workflows/workflow.yml:4-9,16` — three defects in one workflow.
    - `--build-arg=${{ inputs.CUDA_VAR }}` expands to `--build-arg=cuda12.6` with no `CUDA_VERSION=`, so the image is always built with 12.8.1 but tagged and pushed as `cuda12.6` and `latest`.
    - It is `workflow_dispatch` only and runs no tests or lint.
    - The input is interpolated straight into the shell.
    - Fix: `--build-arg CUDA_VERSION=...`, derive the tag from it, and add a PR-triggered CPU test job.

20. `.dockerignore:26` — `*.npz` removes `include/bags/bag_{1,2}_template.npz` from the image. The 2D slicewise path loads `bag_%i_template.npz` by default (`shape_list_handle.py:357`, `template=2` at `src/debisim_pipeline.py:387,433`), so the 2D configs crash in the container. Fix: add `!include/bags/*.npz`.

21. `docker/Dockerfile:67,84-90`, `docker/pyproject.docker.toml:6-25` — the build is not reproducible.
    - `uv` is fetched from `releases/latest` with no checksum.
    - Every dependency is unpinned and `uv.lock` is not used.
    - `torch` comes from the CUDA index but `torchvision` resolves from PyPI in the second install, which can replace torch `[INFERENCE]`.
    - The manifest has drifted from the root: `xraydb`, `pytest`, `pytest-mock` exist only here; `zstandard` only in root, so the container's archive falls back to gzip.
    - Fix: one manifest with platform markers and `uv sync --frozen`.

22. `docker/README.md:10,12,19-20,27-30,43-45` — references `Dockerfile.gpufit`, `build_gpufit_wheel.sh` and compose services `debisim2`, `test`, `benchmark`. None exist (the only service is `debisim2p5`). The claim "if absent, the image still builds" is false because stage 1 is mandatory. Fix: rewrite against the current files.

**Packaging, docs, licensing**

23. `pyproject.toml:4,7,8,10,14,19` — dependency list problems.
    - `pip==26.0.1` and `scipy-stubs` are runtime dependencies.
    - `pyyaml` and `brt` (a 2021 `0.0.1b11` package) are never imported.
    - `torchvision` is used only by `run_dataset_generator_for_two_view_scanner.py:29`.
    - `xraydb` is imported (`mu_database_handler.py:250`) but not declared, so the Z_eff fallback silently returns NaN.
    - `pytest` is absent and there is no dev group.
    - `description` is still the template placeholder.
    - Fix: prune, add a `dev` group, declare `xraydb`.

24. `pyproject.toml` (whole file) — no `[build-system]` and no package layout. Top-level packages are named `lib` and `src`, and imports depend on cwd plus `sys.path.insert` in nearly every test (e.g. `tests/test_bhc.py:12`). `from lib.__init__ import ...` (`test_mini_pipeline.py:27`) loads the package init a second time under another name. Fix: package as `debisim2/` with a build backend.

25. `README.md:33,44,51,63,72-74` — instructions do not match the repo.
    - `environment.yaml` does not exist.
    - `constants.cuh` is actually `constants.h`, and `material_basis.cuh` is omitted from the copy list.
    - It asks for "CUDA 5.5 or higher" while the requirements say ≥12 and the lock uses cu130.
    - The clone URL points at upstream, not this fork.
    - There is no mention of uv, Docker, DICOM output or the tests.
    - Fix: rewrite the install section around the working path.

26. `README.md:160`, `LICENSE:1`, `LICENSES.md:11,43-45` — three incompatible licence statements. The README says "Public Domain, Copyright ©"; `LICENSE` is the full GPL-3.0 text; source headers say "Public Domain". `LICENSES.md` says ASTRA must not be shipped in images, while the workflow pushes images containing it to Docker Hub. Fix: pick one licence with the original authors and align all four places.

**Configs, benchmark, build scripts**

27. `configs/config_water_zn_neon.py:3-5,38`, `configs/config_calibration_phantom_dect.py:31,44,72`, `configs/config_dicom_diagnostic.py:13-15,60` — solid metal cylinders far beyond penetration.
    - 60 mm Zn at 160 kVp attenuates by about e⁻²¹, leaving under 0.01 photon of 5e6, yet the config promises "clean interior sampling".
    - 60 mm Fe/Cu/Zn/Ti at 130 kVp with 2e5 photons is the Docker default CMD.
    - The diagnostic header claims thin metal inserts (≤3 mm Cu/Zn), but `create_calibration_phantom` has a single `block_size` (`baggage_creator_3d.py:1097-1098`), so Cu is 40 mm.
    - Metal ROIs are pure starvation and clamp, not calibration data.
    - Fix: per-material diameters, or drop metals from calibration grids.

28. `benchmarks/bench_pipeline.py:46-55,125-240` — two measurement errors. "GPU peak" is `torch.cuda.max_memory_allocated`, which does not see ASTRA or Gpufit allocations, so the decomposer stage reads near zero. `flush_async_io()` is never called (the real driver calls it), so async FITS writes are not counted or are charged to later stages. Fix: sample `nvidia-smi`/NVML and flush inside each timed stage.

29. `deps/gpufit/gpufit.py:24` ↔ `lib/decomposer/cdm_decomposer.py:54-57` — `cdll.LoadLibrary` runs at import and raises `OSError` (missing CUDA runtime, wrong arch), but the consumer catches only `ImportError`. Importing the decomposer crashes instead of reaching the `gf = None` path and its error at `cdm_decomposer.py:138-142`. Fix: `except (ImportError, OSError)`.

30. `deps/gpufit/build_gpufit.sh:128-135` — on Linux the rebuilt library is copied to `pygpufit/Gpufit.so`, but the loader opens `libGpufit.so` (`gpufit.py:20`). The script prints "Done. sm_XX Gpufit active" while the old library stays in use. Fix: `TARGET="$PYGPUFIT_DIR/$(basename "$NEW_LIB")"`.

31. `deps/gpufit/build_gpufit.sh:66,86-92`, `build_gpufit.ps1:78-110` — the patch is two unchecked string replaces, and the idempotence marker is inserted by the first. If the second misses (CRLF vs LF, upstream drift), every later run prints "already patched" and builds with the legacy arch selection. Fix: verify both replacements and fail otherwise.

### Minor

32. `run_dataset_generator.py:94-96` vs every `configs/*.py` — `sim_dir` and `bags_to_create` in configs are dead; the CLI always overrides them. Without `--sim_dir`, every config writes to `results/example_default_parallelbeam_2d/`. Fix: override only when the flag is passed.

33. `configs/config_runpod_threat_demo_test.py` — byte-identical to `config_runpod_threat_demo.py` (empty `diff`), and its `_test.py` suffix gets it collected by pytest. Fix: delete.

34. `configs/config_runpod_threat_demo.py:37,102` — "full angular sampling" with 720 views for 1024 detector columns (about π/2·N ≈ 1600 needed). The comment `# 5-15` sits on `count_range=(3, 5)`. Fix: raise views or correct the comments.

35. `configs/config_calibration_phantom_dect.py:72-73` — comment says "30 mm at 1 mm/voxel" but the scanner is 2 mm/voxel (60 mm). `config_2_firearm_only_parallelbeam_3d_dect.py:54` has `pixel_size_mm=1.0  # 2 mm/voxel`. `config_explosive_cylinders.py:20` says `.tar.gz` where the code makes `dicom.zip`. Fix: correct the comments.

36. `configs/config_default_parallelbeam_3d_dect.py:136-141` (same block in sibling configs) — the "explosives" threat class is assigned ethanol/acetal/acrylic although `rdx`, `tatp`, `h2o2_30` exist in the targets database. Labels for detection training are physically meaningless. Fix: use target materials.

37. `configs/config_siemens_sensation32_cbct_dect.py:154-159,224` — titled "dual energy CT setup" but `decomposer='none'` and `cdm_args` is unused. The comment says STLs are in mm while `mesh_units='m'`. Fix: enable the decomposer or rename.

38. `tests/test_decomposer.py:101-110` — docstring says KN approaches "Thomson ≈ 1" and blames 1.28 on "forward scattering enhancement". The function is the un-normalised form with limit 4/3 (1.283 at 10 keV is 4/3 × 0.963); KN never exceeds Thomson. The 0.9–1.5 band is loose. Fix: assert `≈ 4/3·(1−2α)` to 1 %.

39. `tests/test_transformations.py:324-329,481-484,496-498,1173` — reconstructions are `(n_slices, x, y)` (`test_scale_consistency.py:463`) but are indexed as `(x, y, z)`. The "corner" at `rec[0,0,cz]` is actually an edge midpoint; the tests pass by symmetry. Fix: reuse the `_sample_interior` helper.

40. `tests/test_polychromatic_chain.py:44-52` — the spectrum path is cwd-relative, so running pytest from another directory silently skips 9 tests. Fix: anchor to `__file__`.

41. `tests/test_scale_consistency.py:47`, `tests/test_calibration_accuracy.py:768-771`, `tests/test_io_roundtrips.py:253,166` — `mkdtemp()` is never removed; a test writes a CSV into `results/`; `except Exception: pass` wraps the call under test; an archive writer thread is not closed if an assert fails. Fix: `tmp_path` and `try/finally`.

42. `tests/test_sinogram_accumulation.py:115`, `tests/test_scale_consistency.py:92` — exact float equality (`hu_wrong == -900.0`, `product == 10.0`) on computed values. Fix: `pytest.approx`.

43. `tests/test_scale_consistency.py:417-422`, `tests/test_io_roundtrips.py:266-320`, `tests/test_decomposer.py:238-268` — assertions on source text or AST. `"x" in source or "recon_params" in source` is effectively always true. The `GFmaxIter` check breaks after the first branch and never sees the `= 20` branch (`cdm_decomposer.py:406`). Fix: test behaviour.

44. `tests/test_calibration_accuracy.py:849-861`, `include/mu/compounds_density.txt` — the density test asserts only `>= 0` inside `try/except: pass`, so implausible values pass. Pyrex is 2.889 g/cm³ (NIST borosilicate 2.23), PVC 1.700 (about 1.3–1.45), bone 1.320 (ICRU cortical 1.92). Water μ/ρ at 60 keV = 0.2059 and the compound Z_eff values check out. Fix: compare against a small reference table.

45. `docker/Dockerfile:17,46` — the documented override `CUDA_VERSION=12.6.3` and the workflow default `cuda12.6` cannot compile the hard-coded `sm_100`/`sm_120` gencode flags `[INFERENCE: Blackwell support arrives in CUDA 12.8]`. Fix: derive the arch list from the CUDA version.

46. `docker/Dockerfile:99`, `docker/docker-compose.yml:19` — the container user `debisim` is created after the base image's uid-1000 user, then `../results` is bind-mounted. Writes fail on Linux hosts whose user is uid 1000 `[INFERENCE]`. Fix: add a `UID` build arg or `user:` in compose.

47. `docker/Dockerfile:55-58,135-136`, `docker/docker-compose.yml:7-8` — three small Docker issues. `ARG CUDA_VERSION` sits before the `FROM`, so stage 2's `ENV CUDA_VERSION=$CUDA_VERSION` works only if the base image exports it `[INFERENCE]`. The HEALTHCHECK re-imports torch and ASTRA every 60 s with a 10 s timeout on a batch job. `CUDA_TAG` and `CUDA_VERSION` are independent, so image and tag can disagree. Fix: redeclare the ARG after `FROM`, drop the healthcheck, derive the tag.

48. `.dockerignore:36`, `docker/extra/Dockerfile.dockerignore` — `deps/Gpufit_build/build_local/` (Windows build tree) and the nested `.git/` go into the builder context. The extra image copies `examples/scanner.log` (3 MB) because `*.log` is not excluded there. Fix: add the excludes.

49. `include/mu/xcom/XCOM/a.out`, `include/mu/xcom/XCOM/.rsrc/*`, `include/mu/tmp`, `.idea/*` — tracked files that should not be: a prebuilt Linux ELF executable (the XCOM command at `lib/__init__.py:31`, unusable on Windows), a duplicate copy of all 100 XCOM data files, an XCOM scratch output, and IDE files despite `.gitignore:192`. No tracked blob exceeds 5.9 MB (`ramlak.mat`). Fix: build XCOM from `XCOM.f`, `git rm --cached` the rest.

50. `.gitattributes:1-4` — only `*.sh`, `Dockerfile` and compose are pinned to LF. With `core.autocrlf=true` (set on this checkout) the spectra, `.scanner` and XCOM `.DAT` files are CRLF in the working tree and get baked into Linux images built from Windows `[INFERENCE on impact]`. Fix: `* text=auto eol=lf` plus explicit `binary` rules.

51. `test_simulator_for_artifact_generation.sh:7,42,48` — the default `IN_DIR` contains a space (`example_for artifact_simulation`) and is expanded unquoted, so the default invocation breaks; the README spells it with an underscore. Both shell scripts call `python scripts/...` relative to cwd. Fix: correct the typo, quote, and `cd "$ROOT_DIR"`.

52. `benchmarks/bench_pipeline.py:19,33,97` — blanket `warnings.filterwarnings('ignore')` hides the deprecation of `torch.set_default_tensor_type` (torch is unpinned). `os.chdir` at import changes the meaning of relative `--config`/`--sim_dir`. The file is a third hand-copied driver, alongside two in `debisim_dataset_generator.py`. Fix: reuse one driver with timing hooks.

53. `LICENSES.md:14-30` — omits what is actually bundled: Gpufit-derived sources in `deps/gpufit/` (MIT, no copyright notice kept), NIST XCOM source and data, FreeCT filter files in `deps/freect/`, plus `zstandard`, `torchvision`, `xraydb`, `brt`. It lists `matplotlib`, which is neither imported nor locked. Fix: regenerate from `uv.lock` and add notices for vendored code.

54. `deps/gpufit/build_gpufit.sh:47-52`, `build_gpufit.ps1:56` — under `set -euo pipefail` a missing `nvidia-smi` exits before the friendly error. The PowerShell version pipes `2>&1` into the value, so an error string becomes the compute capability. Fix: check `command -v nvidia-smi` and validate with `^[0-9]+\.[0-9]$`.

55. Repo root (untracked) — `bm4d_gpu-1.0.0-cp314-cp314-win_amd64.whl` and `__pycache__/run_dataset_generator.cpython-314.pyc` conflict with `requires-python >=3.12,<3.13` and nothing imports `bm4d`. There are also duplicate pygpufit wheels in root, `dist/` and `docker/`. Fix: remove, and add a `.python-version`.

### Overall assessment

- **Tests:** about 280 tests, but roughly half are arithmetic or NumPy tautologies, re-implementations that have already drifted, or source-text checks. The physics-bearing ones are either GPU-only with ±20–30 % tolerances or permanently skipped, and one asserts that a known HU-calibration defect stays in place.
- **Packaging and delivery:** the project cannot be installed or built from a clean clone on any platform. The CI workflow, the `extra` image and both READMEs are broken or stale, and licensing is stated three incompatible ways.
- **Configs:** kVp and spectrum files are consistent, but several "calibration" phantoms are dominated by photon starvation, nothing is seeded, and the tracked `deps/gpufit` kernels no longer match the Python decomposer.