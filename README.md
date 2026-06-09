# EEG Seizure Prediction

Binary classification of preictal vs interictal EEG epochs using the CHB-MIT dataset.

## What this project does
Predicts seizure onset by classifying 10-second EEG windows as either:
- **Preictal** - within 30 minutes before a seizure (label = 1)
- **Interictal** - normal brain activity, far from any seizure (label = 0)

## Dataset
- **Source:** CHB-MIT Scalp EEG Database (PhysioNet)
- **Patients used:** chb01 (training), chb02 (cross-patient validation)
- **Channels:** 23 | **Sampling rate:** 256 Hz | **Epoch length:** 10 seconds
- **Total epochs:** 989 (chb01) - 18% preictal, 82% interictal

## Pipeline
1. Load `.edf` files with MNE-Python
2. Label epochs as preictal (30 min before seizure) or interictal
3. Extract 207 features per epoch: band power (δ θ α β γ) + mean, variance, skewness, kurtosis per channel
4. Train/test split by time - no shuffling, no data leakage
5. Train Random Forest (200 trees, class_weight=balanced) and 1D CNN (3 conv blocks, AdaptiveAvgPool)
6. Evaluate on held-out test set and unseen patient

## Results

| Model | AUC | Sensitivity | Specificity | Missed Seizures |
|---|---|---|---|---|
| Random Forest (same-patient) | 0.992 | 100.0% | 88.3% | 0 / 36 |
| 1D CNN (same-patient) | 0.864 | 97.2% | 66.7% | 1 / 36 |
| Random Forest (cross-patient) | 0.431 | 0.0% | 100.0% | 12 / 12 |

## Key findings
- Random Forest outperforms the 1D CNN on this dataset - hand-crafted frequency features encode domain knowledge a CNN must learn from scratch, and 989 epochs is too small for the CNN to generalize
- Gamma band suppression was the dominant predictor across all 23 channels
- Cross-patient validation revealed complete generalization failure - EEG seizure signatures are highly patient-specific and the model cannot transfer without retraining

## Limitations
- Trained on a single seizure from a single patient
- No generalization to unseen patients without patient-specific retraining
- 30-minute preictal window is a modelling assumption, not a clinical ground truth
- CNN would likely close the gap with RF given 10x more training data

## How to run
```bash
pip install mne numpy scipy scikit-learn matplotlib torch
```
Open `Seizure_Prediction.ipynb` in Jupyter or Google Colab and run cells in order.
Data downloads automatically from PhysioNet (free account required).

## Stack
Python, MNE-Python, PyTorch, scikit-learn, NumPy, SciPy, Matplotlib
"""

with open(f'{save_path}/README.md', 'w') as f:
    f.write(readme)

print("README.md saved to Drive")
print()
print(readme)
