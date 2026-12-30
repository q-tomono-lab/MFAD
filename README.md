# MFAD: code for the Model-Factory Acoustic anomaly Dataset

Code for the data descriptor of **MFAD**, a set of machine-sound recordings of a four-device model factory line
(conveyor C1, vacuum evaporator P1, spray units S1 and S2) in a soundproof room, recorded with three shotgun
microphones and a 360-degree microphone, for unsupervised anomaly detection and identification of the anomalous device.

- **Dataset (audio, metadata, splits)**: Zenodo, DOI [10.5281/zenodo.25626424](https://doi.org/10.5281/zenodo.25626424), CC BY 4.0
- **Code (this repository)**: https://github.com/q-tomono-lab/MFAD — AR features and the reference results. The
  audio is not stored here.

## Reference pipeline

1. **AR features.** In each 0.5-s frame of the 11.025-kHz signal, an 8th-order autoregressive model is fitted by the
   Yule–Walker equations; its 8 coefficients, standardized with the training frames, are the features
   (as in T. Tomono and K. Tsujimura, IEEE QCE 2025, pp. 1776–1784,
   doi:10.1109/QCE65121.2025.00195).
   **MFCC features** (option `mfcc`): on the same frames, Hann window, power spectrum, 40 mel bands (HTK scale,
   20–5500 Hz), log, orthonormal DCT-II; coefficients 1–8 (coefficient 0, the overall level, is left out).
   **MFCC-PCA features** (option `mfcc_pca`, with `k`): MFCC coefficients 1–20, standardized, then a PCA fitted on the
   normal training frames; the first `k` component scores (order of explained variance, not whitened) are the
   features, so the quantum kernel uses `k` qubits.
2. **Regions.** The first 30 % of the frames of each test take form the validation region (hyperparameter selection,
   thresholds); results are reported on the remaining 70 %.
3. **Main comparison**, trained on normal frames only: one-class SVM (ν = 0.05) with the RBF kernel and with the
   8-qubit quantum fidelity kernel of the standard ZZ feature map (Havlíček et al., Nature 567, 209 (2019); equal to
   Qiskit's ZZFeatureMap with reps=2 and full entanglement, computed exactly by state-vector simulation; no quantum
   hardware or Qiskit needed). Reference values: isolation forest, autoencoder, and (upper reference) a random forest
   trained with anomaly labels, cross-validated by take.
4. **Metrics**: frame-level ROC-AUC, AUC of 5-s windows, and recall of 5-s windows at 1 % false positives on normal
   validation windows.

## Benchmark 1: neighbor-day benchmark with drift control

`splits/splits_neighbor_day_benchmark.csv` (also in the dataset). Normal and anomalous recordings were made at most
one day apart:

| Role | Recordings (one channel) |
|---|---|
| train | normal, one device running alone, `cnt` takes 1–7: C1, S1, S2 (2026-01-14), P1 (2026-01-15) |
| test_normal | the same recordings, `cnt` takes 8–10, and the normal `ind` takes of C1 alone (01-14) and P1 alone (01-15) |
| test_anomaly | anomalous device running alone, 2026-01-15: C1_1 and C1_2 (`cnt` and `ind`), S1_1 and S2_1 (`ind`) |
| test_drift | normal, S1 alone (`ind`, 2026-03-02) and S2 alone (`ind`, 2026-02-20) |

The drift-control takes are normal but were recorded weeks later. They are never used for model selection or
thresholds. `drift_AUC` (later-day normal against normal test frames; 0.5 means no day effect) and the fraction of
later-day normal windows above the detection threshold (`false_alarm_later_days`, to be compared with
`false_alarm_ind_same_days`) show how much a detector reacts to the recording day rather than to anomalies.

```bash
git clone https://github.com/q-tomono-lab/MFAD.git
cd MFAD
pip install -r requirements.txt          # Python 3.10 or later
bash scripts/run_benchmark.sh /path/to/MFAD_v1 CH2          # AR features
bash scripts/run_benchmark.sh /path/to/MFAD_v1 CH2 mfcc     # MFCC features
bash scripts/run_benchmark.sh /path/to/MFAD_v1 CH2 mfcc_pca 8   # MFCC 1-20 -> PCA -> 8 components = 8 qubits
```

`/path/to/MFAD_v1` is the folder where the MFAD ZIP files from Zenodo were extracted. Channels are `CH1`–`CH3`
(shotgun microphones) and `ZCH1`–`ZCH4` (Zoom H3-VR, Ambisonics W, Y, Z, X). The script builds `work/nd/<channel>/`
with the takes resampled to 11.025 kHz (first 60 s of each 180-s take, whole 20-s takes), then writes `results.csv`
and the per-frame scores `scores.npz` (suffix `_mfcc` or `_mfcc_pca<k>` for the other feature sets). One channel takes about 5–10 minutes on two CPU cores.

## Reference 2: all devices running, one and two anomalies (cross-day)

`bash scripts/run_allrunning.sh /path/to/MFAD_v1 CH1 [mfcc | mfcc_pca k]` uses `splits/splits_allrunning_crossday.csv`: training on
normal recordings with all devices running (2026-01-15, `cnt` takes 1–7), testing on takes 8–10, on single anomalies
with the other devices running (case 3, 8 labels) and on two simultaneous anomalies (case 4, 13 pairs), `cnt` takes.
All anomalous recordings of these cases were made on other days than the normal recordings, so the results include
day-to-day drift; treat them as cross-day reference values.

### AR versus MFCC

With MFCC features the frame AUCs are higher on most channels (OC-SVM RBF 0.79–0.94 against 0.74–0.89 with AR on the
neighbor-day benchmark), but the normal S2 takes recorded 37 days later are flagged in 70–100 % of 5-s windows on all
seven channels (AR: 0–5 % on ZCH1–ZCH3). Higher AUCs with a feature set should therefore always be read together
with the drift-control columns.

### MFCC-PCA: principal components as qubits

With MFCC 1–20 reduced by PCA to k components (k = 4–12), the RBF kernel reaches frame AUCs of 0.77–0.91 at k = 8 on
the neighbor-day benchmark; with all devices running the AUC rises with k. The ZZ kernel is below the RBF kernel for
every k (significantly lower on five or six of seven channels on the neighbor-day benchmark, never significantly
higher there). The ZZ states are computed exactly with fast Walsh–Hadamard transforms, so k = 12 runs on a laptop.

## Rebuilding the full aligned recordings

The takes of a recording are consecutive segments of one recording aligned across all seven channels.
`python scripts/rebuild_aligned_full.py --mfad /path/to/MFAD_v1 --out aligned_full` concatenates them into one
multichannel WAV per recording and microphone (shotgun: 3 channels, 16 bit; Zoom: W, Y, Z, X, 24 bit; 44.1 kHz),
136 files in total, for example `sg_case1_20260115_cnt_all_full_1800s.wav`. `--only <condition_id> ...` rebuilds
selected recordings (`condition_id` in `metadata.csv`).

## Contents

| Path | Content |
|---|---|
| `scripts/prepare_inputs.py` | Builds the input folder of one benchmark and one channel from the MFAD release |
| `scripts/mfad_baselines.py` | AR features, detectors and metrics (benchmark 1) |
| `scripts/mfad_allrunning.py` | Detectors and metrics for the all-devices-running reference |
| `scripts/run_benchmark.sh`, `scripts/run_allrunning.sh` | Run both steps for one channel |
| `scripts/rebuild_aligned_full.py` | Rebuilds the full aligned multichannel recordings from the takes |
| `splits/` | The two split files (copies of the files in the dataset) |
| `results/benchmark_results.csv` | Benchmark 1, all methods and channels: frame AUC, 5-s AUC, 5-s recall, drift control, selected hyperparameters |
| `results/allrunning_results.csv` | Reference 2, all methods and channels, one and two anomalies |
| `results/bootstrap_zz_vs_rbf.csv` | Take-level bootstrap of the frame-AUC difference ZZ − RBF (99 % intervals, p values), both evaluations |
| `results/detection_rate_per_label.csv` | Fraction of 5-s windows above the threshold, per method, label and recording mode |
| `results/*_mfcc.csv` | The same four tables with MFCC features instead of AR features |
| `results/*mfcc_pca*.csv` | MFCC-PCA features, OC-SVM RBF and ZZ for k = 4, 6, 8, 10, 12 (and k = 8 whitened): results, bootstrap ZZ − RBF, later-day false alarms by device, detection rate per label |
| `results/finite_shots.csv` | Frame AUC of the ZZ kernel with kernel entries estimated from 100 or 1000 shots |
| `results/drift_tone_levels.csv` | Level differences of each device's tones between recordings (Fig. 3 of the paper) |

## License

Code: MIT License (see `LICENSE`). Data: CC BY 4.0 (see the Zenodo record).

## Citation

Please cite the dataset DOI and the data descriptor paper (citation to be added).

## Authors

Takao Tomono (Keio University at the time of recording; now Japan Aerospace Exploration Agency and Prefectural
University of Kumamoto from April 2027), Kazuya Tsujimura (TOPPAN Holdings Inc.) and Hidenori Tanaka (TOPPAN Holdings
Inc.). Contact: takao.tomono@ieee.org

This research was conducted with support from NEDO (Project No. JPNP23003). The recordings were made at the TOPPAN Technical Research Institute
(TOPPAN Holdings Inc.) while T. Tomono was with Keio University.
