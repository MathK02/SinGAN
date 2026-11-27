# Anomaly Transformer: reimplementation and Max Only vs Minimax study

PyTorch reimplementation from scratch of **Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy** (Xu et al., ICLR 2022), plus an experimental comparison of its two training strategies on spacecraft telemetry (MSL, SMAP), a real univariate series (NYC Taxi) and a synthetic benchmark covering five anomaly types.

Mini-project for *Machine Learning for Time Series*, MVA (ENS Paris-Saclay), 2025/2026. Authors: Tristan Lecourtois (synthetic experiments) and Mathéo Kina (real-world experiments).

[Report](report.pdf) | [Original paper](article.pdf) | [Notebook](Anomaly_transorfer.ipynb)

## Contents

- [Summary](#summary)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Experimental setup](#experimental-setup)
- [Results](#results)
- [Limitations and discussion](#limitations-and-discussion)
- [References](#references)

## Summary

| Dataset | Type | Best strategy | F1 (%) |
|---|---|---|---|
| MSL | Multivariate (55 dims) | Minimax | 88.13 |
| SMAP | Multivariate (25 dims) | Max Only | 70.80 |
| NYC Taxi (NAB) | Univariate | Max Only | about 98 |
| Synthetic (4 anomaly types) | Univariate | Minimax (only strategy reported) | 59.7 on average |

- The implementation reproduces the expected training dynamics: reconstruction loss goes down, association discrepancy goes up then stabilises.
- Minimax does **not** consistently outperform Max Only in our runs, contrary to the paper.
- Pattern anomalies (shapelet, seasonal, trend) are detected more easily than point anomalies, and the threshold choice is the main weakness.

## Method

Normal points are strongly associated with their temporal neighbours, while anomalies break this locality. Each time step is described by two attention distributions:

- **Prior-association** `P`: a Gaussian kernel with a learned scale `σ_i`, encoding the adjacent-concentration bias.
- **Series-association** `S`: standard self-attention learned from the data.

The **association discrepancy** is their symmetrised KL divergence, averaged over layers:

```
AssDis(i) = 1/L * sum_l [ KL(P_i || S_i) + KL(S_i || P_i) ]
```

The anomaly score combines it with the reconstruction error:

```
AnomalyScore(X) = Softmax(-AssDis(X)) * ||X - X_hat||^2
```

Anomalies are expected to have a low discrepancy (they can only associate locally), so a low `AssDis` combined with a high reconstruction error gives a high score.

![Model architecture](images/structure_modele.png)

### Training strategies

| Strategy | Loss |
|---|---|
| **Max Only** | Reconstruction loss while maximising `AssDis` directly. |
| **Minimax** | Alternates two phases. *Minimise*: `L = rec + λ·AssDis(P, S.detach())`, so the prior adapts to the series. *Maximise*: `L = rec − λ·AssDis(P.detach(), S)`, so the series is pushed away from the prior. This avoids the collapse of `σ` that direct maximisation causes. |

`λ = 3`, as in the original paper.

## Repository structure

```
.
├── Anomaly_transorfer.ipynb   # model, training, evaluation, all experiments
├── report.pdf                 # project report
├── article.pdf                # original paper
├── MSL/                       # MSL_{train,test,test_label}.npy   (55 dims)
├── SMAP/                      # SMAP_{train,test,test_label}.npy  (25 dims)
└── images/                    # figures used in the report
```

The notebook is organised in the following sections:

| Section | Main objects |
|---|---|
| Model | `AnomalyAttention`, `AnomalyTransformer` |
| Data | `TimeSeriesDataset` (per-channel standardisation, sliding windows), `load_dataset` |
| Losses and training | `my_kl_loss`, `train_max_only`, minimax training, `train_minimax_detailed` |
| Evaluation | `compute_anomaly_scores`, top-r% threshold, point-adjustment, P / R / F1 |
| Experiments | `compare_max_vs_minimax` (MSL, SMAP), NYC Taxi, `run_complete_benchmark` (synthetic) |

## Quick start

### Installation

```bash
git clone https://github.com/MathK02/Anomaly_transformer.git
cd Anomaly_transformer
pip install torch numpy pandas matplotlib scikit-learn jupyter
```

A GPU is recommended (`d_model=512`, 3 layers, 8 heads); the code falls back to CPU automatically.

### Data paths

In the second cell of the notebook, set `BASE_PATH` and `DATA_PATH`. They currently point to a local Windows folder, so replace them with the directory that contains the `.npy` files. The notebook expects flat file names (`MSL_train.npy`, `MSL_test.npy`, `MSL_test_label.npy`, ...), so either copy the files from `MSL/` and `SMAP/` into one folder or adapt the paths.

### Running an experiment

```bash
jupyter notebook Anomaly_transorfer.ipynb
```

Run the cells in order, or call the high-level functions directly:

```python
# Max Only vs Minimax on MSL (or 'SMAP')
results, model_max, model_minimax = compare_max_vs_minimax(
    dataset_name="MSL",
    window_size=100,
    num_epochs=10,
    threshold_ratio=0.01,
    lr=1e-4,
    k=3.0,
    device=device,
)

# Full synthetic pipeline: generation, benchmark, figures
run_complete_benchmark(output_dir="./synthetic_benchmark", device=device)
```

### Data notes

- MSL and SMAP are provided in this repository (test labels included).
- NYC Taxi and its labels are downloaded at run time from the [Numenta Anomaly Benchmark](https://github.com/numenta/NAB), so an internet connection is needed for that section.
- Synthetic datasets are generated by the notebook (`SyntheticDataGenerator`); nothing to download.
- SMD and PSM are checked by the notebook but are not included here.

## Experimental setup

| Parameter | Value |
|---|---|
| Encoder layers / heads / `d_model` | 3 / 8 / 512 |
| Window size | 100 |
| Optimiser | Adam, learning rate 1e-4 |
| Epochs / batch size | 10 / 32 |
| Association weight `λ` | 3 |
| Threshold | top 1 % highest anomaly scores |
| Metrics | Precision, Recall, F1 with point-adjustment (as in the paper) |

**Point-adjustment.** If any point of a ground-truth anomalous segment is detected, the whole segment counts as detected. This follows the original paper and reflects the fact that one alert triggers an investigation of the surrounding window, but it also makes scores more optimistic than strict point-wise metrics, so they should be compared with that in mind.

## Results

### MSL and SMAP

| Dataset | Strategy | P (%) | R (%) | F1 (%) |
|---|---|---|---|---|
| MSL | Max Only | 91.72 | 83.87 | 87.62 |
| MSL | Minimax | 92.40 | 84.00 | **88.13** |
| SMAP | Max Only | 89.40 | 58.60 | **70.80** |
| SMAP | Minimax | 89.10 | 56.40 | 69.00 |

Minimax brings a very small gain on MSL and is slightly worse on SMAP. Training behaves as expected: the reconstruction loss decreases while the association discrepancy increases and then stabilises.

<p align="center">
  <img src="images/msl_rec_loss.png" width="45%" alt="Reconstruction loss on MSL">
  <img src="images/msl_assoc_dis.png" width="45%" alt="Association discrepancy on MSL">
</p>

<p align="center">
  <img src="images/ground_truth_msl.png" width="45%" alt="Ground truth anomalies on MSL">
  <img src="images/anomaly_score_msl.png" width="45%" alt="Anomaly score on MSL">
</p>

### NYC Taxi (NAB)

| Strategy | Recall (%) | F1 (%) |
|---|---|---|
| Max Only | 100 | about 98 |
| Minimax | 90.7 | about 93 |

On this simple univariate series, the extra complexity of Minimax does not pay off.

<p align="center">
  <img src="images/training_curves_taxi.png" width="45%" alt="Training curves on NYC Taxi">
  <img src="images/confusion%20matrix_taxi.png" width="45%" alt="Confusion matrix on NYC Taxi">
</p>

### Synthetic benchmark

Univariate series following the taxonomy of Lai et al. (NeurIPS 2021): five anomaly types, each injected alone (1 to 3 % of the test set), 20k points for train and for test, Minimax training.

![Anomaly types](images/example_anomaly_types.png)

| Anomaly type | P (%) | R (%) | F1 (%) |
|---|---|---|---|
| Point-global | 47.5 | 72.0 | 57.5 |
| Pattern-shapelet | 48.0 | 100.0 | 64.6 |
| Pattern-seasonal | 39.0 | 89.0 | 54.0 |
| Pattern-trend | 49.0 | 88.0 | 62.5 |
| **Average** | 45.9 | 87.3 | 59.7 |

Point-contextual anomalies are excluded from the table because the results were very poor.

## Limitations and discussion

- **No consistent gain from Minimax.** Our results differ from the paper. Likely causes are the threshold and window choices, the number of epochs, and other training details we did not tune.
- **Threshold sensitivity.** On the synthetic data, recall is high but precision is low (about 46 % on average): the detector flags too many points, and a fixed top-1 % rule is a poor fit when the real anomaly ratio differs.
- **Point-contextual anomalies** are essentially not detected.
- **Dataset dependence.** Minimax is expected to help on large, complex multivariate data, whereas simple series are well handled by Max Only.
- **Single runs.** Results come from one training run per setting; there are no confidence intervals over seeds.

Possible extensions: threshold selection that does not rely on a known anomaly ratio, evaluation without point-adjustment, multiple seeds, and the SMD and PSM datasets.

## References

- J. Xu, H. Wu, J. Wang, M. Long. *Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy.* ICLR 2022.
- K.-H. Lai, D. Zha, J. Xu, Y. Zhao, G. Wang, X. Hu. *Revisiting Time Series Outlier Detection: Definitions and Benchmarks.* NeurIPS Datasets and Benchmarks 2021.
- Numenta Anomaly Benchmark (NAB): https://github.com/numenta/NAB
