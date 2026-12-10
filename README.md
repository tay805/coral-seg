# CoRAL-Seg

Code, data split and results for the paper **"CoRAL-Seg: A Convolutional and Transformer Ensemble for Brain Tumor Segmentation"**.

CoRAL-Seg combines two trained networks, SegResNet (convolutional) and SwinUNETR (transformer), without any additional training. It fuses their sigmoid probabilities with region-specific weights, enforces the nesting of the tumor regions, and removes small fragments of the whole tumor. The notebook also contains the benchmark of four networks (UNETR, SwinUNETR, 3D U-Net and SegResNet) trained under identical conditions on BraTS 2023.

## Repository contents

```
coral_seg_brats23.ipynb   Complete notebook with the outputs of the runs reported in the paper
data/split.json           Case IDs of the training, validation and primary test sets
data/case_ids.csv         Split, case ID and patient ID of every case used (Supplementary Table S1)
results/                  Result files produced by the notebook (see below)
LICENSE
```

## Requirements

* Google Colab with a GPU runtime. All reported times and memory values were measured on an NVIDIA A100 (40 GB).
* Python 3.13, MONAI 1.6.1, PyTorch 2.11.0, PyTorch Lightning 2.6.6 (installed by section 2 of the notebook).
* Google Drive with about 15 GB of free space for the data cache, checkpoints and results.

## Data

The notebook uses the labelled cases of the BraTS 2023 adult glioma (GLI) training data (1,251 cases), which can be obtained through the BraTS challenge after registration. The data are not included in this repository.

The cases are expected in two parts:

* **Part 1** (625 cases): used for training (500 cases) and validation (125 cases).
* **Part 2** (626 cases): the first 40 cases in sorted order form the primary test set; all remaining cases whose patient does not appear in the training, validation or primary test set form the extended test set (586 cases, of which 3 could not be read, leaving 583 cases from 581 patients).

Each part can be a folder of case folders, a `.zip` file, or a folder containing `.zip` files. Place them in your Google Drive and set the path in the first code cell:

```
USE_YOUR_PATH/
  data/
    brats2023-part-1/
    brats2023-part-2/
```

`USE_YOUR_PATH` is the folder in your Google Drive that holds the data, for example `/content/gdrive/MyDrive/coral-seg`. The notebook writes all outputs to `USE_YOUR_PATH/work/`.

The exact cases of every set are listed in `data/case_ids.csv`. To reproduce the split exactly, copy `data/split.json` to `USE_YOUR_PATH/work/split.json` before running section 4; the notebook then reuses this split instead of creating a new one.

## Settings

| Setting | Value |
|---|---|
| Split seed (`random_state`) | 42 |
| Training seed (`set_determinism`) | 0 |
| Training / validation / primary test cases | 500 / 125 / 40 |
| Input patch | 96 × 96 × 96 voxels, channels T1c, T1, FLAIR, T2 |
| Loss and optimizer | soft Dice loss, AdamW (learning rate 1e-4, weight decay 1e-5), cosine schedule |
| Batch size, precision, gradient clipping | 2, 16-bit mixed precision, 1.0 |
| Epochs | at most 30, early stopping with patience 5 on the validation mean Dice of the first 5 validation cases |
| Inference | sliding window 96³, overlap 0.5, sigmoid threshold 0.5 |
| CoRAL-Seg SegResNet weights | TC 0.75, WT 0.25, ET 0.5 (SwinUNETR receives 1 − weight) |
| CoRAL-Seg fragment threshold | whole tumor components smaller than 100 voxels removed (26-connectivity) |

## Notebook steps

Run the notebook from the top with *Runtime > Run all*. Every training run, evaluation and validation step is resumable: finished runs and finished cases are saved to Drive immediately and skipped when the notebook is run again after a disconnect.

**1. Configuration and Google Drive.** Mounts Google Drive and defines the data paths, the output folders and all experiment settings listed above.

**1b. Benchmark and ablation settings.** Defines the six training runs: UNETR, 3D U-Net, SegResNet and SwinUNETR with full augmentation, and two UNETR runs with reduced augmentation (spatial augmentation only, and random cropping only). `RUNS_TO_TRAIN` selects which runs are trained.

**2. Install and imports.** Installs MONAI and PyTorch Lightning while keeping the PyTorch version preinstalled in Colab, and imports all libraries.

**3. Stage the data on local disk.** Extracts both parts from Drive to the local disk of the Colab session. Each `.nii` file is stored as a lossless `.nii.gz` to fit the available disk. For part 2, only the first 40 cases are extracted here. The compressed copy is cached on Drive (`work/data_cache/`), so later sessions only unpack it.

**4. Build the case lists and the train/validation split.** Collects the four modalities and the label of each case, sorts the cases, and splits part 1 into 80% training and 20% validation with `random_state = 42`. The split is saved to `work/split.json` and reused in every later session.

**5. Label conversion.** Converts the BraTS 2023 labels (1 = necrotic tumor core, 2 = edema, 3 = enhancing tumor) into three overlapping channels: TC = labels 1 and 3, WT = labels 1, 2 and 3, ET = label 3.

**6. Transforms and data loaders.** Defines the preprocessing (orientation, 1 mm spacing, channel-wise intensity normalization), the training augmentation (random 96³ crop, flips, affine and elastic deformation, intensity scaling and shifting, Gaussian noise, bias field) and the data loaders.

**7. Data checks and visualization.** Prints image and label shapes and shows the raw labels, the converted channels and the four input modalities of example cases.

**8. Models and training.** Builds the four networks with MONAI and trains every run in `RUNS_TO_TRAIN` with identical settings. The checkpoint with the highest validation mean Dice is kept for each run.

**9. Training curves.** Plots the training loss and the validation Dice per epoch and per region for each run.

**10. Qualitative results on validation cases.** Shows predictions of UNETR on validation cases next to the ground truth, including a 3D rendering of the whole tumor.

**11. Test set evaluation.** Evaluates every run on the 40 primary test cases with sliding window inference. For each case it records Dice and HD95 for TC, WT and ET, the ground truth and predicted volumes, the inference time and the peak GPU memory (`results/test_<run>.csv`).

**12. Benchmark under limited compute.** Measures the training throughput of each network (20 timed steps after 5 warm-up steps on tensors of the training batch shape), estimates the GPU training time from the number of steps actually run, and combines it with the test results in `results/benchmark_table.csv`. It also runs paired Wilcoxon signed-rank tests against UNETR with Holm correction and plots accuracy against compute.

**13. Augmentation ablation (UNETR).** Compares the three UNETR runs with different augmentation.

**14. Failure analysis (UNETR).** Relates the per-case Dice to the ground truth tumor volume, lists the worst test cases per region and shows the worst tumor core case. The last cell of this section compares the four networks on two test cases.

**15. CoRAL-Seg.** Builds the framework from the trained SegResNet and SwinUNETR, without new training. All parameters are selected on the 120 validation cases that were not used for checkpoint selection; the test cases are not used.

* **15a. Settings and helpers.** Defines the weighted fusion, region consistency (TC = TC ∧ WT, then ET = ET ∧ TC), the fragment cleanup and the metrics.
* **15b. Validation step 1: region weights.** For each region, tests the SegResNet weights 0, 0.25, 0.5, 0.75 and 1 and selects the weight with the highest mean validation Dice (`results/fw_val_weights.csv`).
* **15c. Validation step 2: fragment cleanup.** With the selected weights and region consistency, tests the fragment thresholds 0, 100, 500, 1000 and 5000 voxels and selects the one with the lowest mean validation HD95 among those that do not lower the mean validation Dice (tolerance 0.001). During this step, an HD95 for which exactly one of prediction and ground truth is empty is set to 373.13 mm. The selected configuration is saved to `work/results/fw_config.json` (`results/fw_val_cleanup.csv`).
* **15d. Frozen test evaluation and component ablation.** Applies the frozen configuration once to the 40 primary test cases and computes every combination of ensemble, region consistency and fragment cleanup from the same network outputs, together with the inference time of the complete framework.
* **15e. Results and paired tests.** Summarises CoRAL-Seg against the four networks (`results/fw_main_table.csv`), the component ablation, and the paired Wilcoxon signed-rank tests with Holm correction.
* **15f. Figures.** Per-case Dice box plots and a qualitative comparison of selected test cases.

**16. Extended test set.** Applies the four trained networks and the frozen CoRAL-Seg configuration, without any change, to every labelled case of part 2 whose patient does not appear in the training, validation or primary test set. Nothing is trained or tuned in this section. To run only this section, run the cells of sections 1, 1b and 2, then 16a, 16b and 16c.

* **16a. Setup.** Loads the saved split and the CoRAL-Seg configuration and defines only what this section needs.
* **16b. Inference and per-case metrics.** Extracts all of part 2 to the local disk and evaluates seven methods per case: the four networks, an equal-weight average of SegResNet and SwinUNETR, the region-weighted ensemble without post-processing, and CoRAL-Seg. For every case and method it records Dice, HD95, sensitivity, precision and volumetric similarity for TC, WT and ET, the volumes, the preprocessing, inference and post-processing times and the peak GPU memory (`results/ext_test.csv`). Cases whose files cannot be read are listed in `results/ext_test_skipped.json`.
* **16c. Summary and statistics.** Computes the summary per method, paired Wilcoxon signed-rank tests of CoRAL-Seg against every other method with Holm correction, 95% bootstrap confidence intervals of the mean difference (2000 resamples), the matched-pairs rank-biserial correlation, a patient-level check, Dice by tumor volume and the timing summary.

## Trained checkpoints

The weights of the four trained networks are available in the release [v1.0](https://github.com/tay805/coral-seg/releases/tag/v1.0). They are the checkpoints with the highest validation mean Dice, saved as PyTorch state dictionaries, and are the files used for all reported test results.

| File | Network | Notebook path |
|---|---|---|
| `unetr.pth` | UNETR | `work/best_metric_model.pth` |
| `swinunetr.pth` | SwinUNETR | `work/runs/swinunetr/best_model.pth` |
| `unetr3d.pth` | 3D U-Net | `work/runs/unet3d/best_model.pth` |
| `segresnet.pth` | SegResNet | `work/runs/segresnet/best_model.pth` |

To evaluate without training, place each file at its notebook path, create an empty file `training_done.txt` in the same folder (the notebook uses it to mark a finished training run), and set `RUNS_TO_TRAIN = []` in section 1b. Sections 10, 11, 14, 15 and 16 then run with the released weights. Sections 9, 12 and 13 also need the training logs, which are only produced by training. A file can also be loaded directly with `net = build_model(arch); net.load_state_dict(torch.load(path, map_location=device))`, where `build_model` is defined in section 8.

## Results files

| File | Content |
|---|---|
| `results/training_history.json` | Training loss and validation Dice per epoch of the UNETR run (section 9) |
| `results/unetr_test_summary.csv` | Mean, SD and count of the UNETR test metrics (section 11) |
| `results/failure_worst_cases.csv`, `results/failure_volume_correlation.csv` | Worst test cases per region and Spearman correlation of Dice with tumor volume for UNETR (section 14) |
| `results/failure_worst_cases_coralseg.csv`, `results/failure_volume_correlation_coralseg.csv` | The same failure analysis for CoRAL-Seg, as reported in the paper |
| `results/fw_val_weight_table.csv`, `results/fw_val_cleanup_table.csv` | Mean validation results per SegResNet weight and per fragment threshold used to select the CoRAL-Seg configuration (steps 15b and 15c) |
| `results/ext_test_ids.json` | Case IDs of the extended test set before the three unreadable cases were excluded (section 16) |
| `results/test_<run>.csv` | Per-case Dice, HD95, volumes, inference time and peak GPU memory of each training run on the primary test set (section 11) |
| `results/throughput.json` | Training time per step and training peak GPU memory per network (section 12) |
| `results/benchmark_table.csv` | Four networks and two UNETR ablation runs on the primary test set: parameters, epochs, best validation Dice, training throughput, estimated GPU hours, peak memory, inference time, Dice and HD95 (mean and SD) |
| `results/wilcoxon_vs_unetr.csv` | Paired Wilcoxon tests of each run against UNETR with Holm correction (section 12) |
| `results/ablation_table.csv` | UNETR augmentation ablation (section 13) |
| `results/fw_val_weights.csv` | Per-case validation Dice for every SegResNet weight (step 15b) |
| `results/fw_val_cleanup.csv` | Per-case validation Dice and HD95 for every fragment threshold (step 15c) |
| `results/fw_config.json` | The frozen CoRAL-Seg configuration selected on the validation cases (step 15c) |
| `results/fw_test.csv` | Per-case results of every ablation variant and of CoRAL-Seg on the primary test set (step 15d) |
| `results/fw_main_table.csv` | CoRAL-Seg and the four networks on the primary test set |
| `results/fw_ablation_table.csv` | Component ablation of CoRAL-Seg on the primary test set (step 15e) |
| `results/fw_wilcoxon.csv` | Paired Wilcoxon tests of CoRAL-Seg against the four networks with Holm correction (step 15e) |
| `results/fw_postprocessing_wilcoxon.csv` | Paired tests of CoRAL-Seg against the ensemble without post-processing (step 15e) |
| `results/ext_test.csv` | Per-case metrics of all seven methods on the extended test set |
| `results/ext_summary.csv` | Mean and SD of every metric per method on the extended test set |
| `results/ext_wilcoxon.csv` | Paired comparisons of CoRAL-Seg with every method: mean and median difference, 95% bootstrap CI, rank-biserial correlation, p-value and Holm-corrected p-value |
| `results/ext_patient_level.csv` | Paired comparisons after averaging the cases of each patient |
| `results/ext_volume_bins.csv` | Mean Dice by whole tumor volume (< 10, 10 to 50, ≥ 50 cm³) |
| `results/ext_timing.csv` | Preprocessing, inference and post-processing time per case and peak GPU memory |
| `results/ext_test_skipped.json` | The three extended test cases whose files could not be read |

## License

See `LICENSE`.
