# Progressive Prediction Networks for Clinical Decision Support

**Aligning model architecture with the temporal flow of acute care data**

[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

A four-stage progressive neural network that mirrors the temporal flow of clinical information during trauma triage. Unlike conventional prediction models that require all variables simultaneously, this architecture generates calibrated predictions at each successive stage of data availability — from prehospital dispatch through emergency department assessment to diagnostic imaging.

Demonstrated on **569,784 patients** with traumatic spinal fractures from the National Trauma Data Standard Participant Use File (2014–2018).

### Key Results

| Stage | Clinical Phase | Mean AUC | Available Features |
|-------|---------------|----------|-------------------|
| 1 | Prehospital transport | 0.744 | Demographics, EMS vitals, mechanism |
| 2 | ED primary survey | 0.787 | + ED vitals, GCS, respiratory status |
| 3 | Clinical workup | 0.830 | + Comorbidities, labs, hospital characteristics |
| 4 | Spine assessment | 0.836 | + Fracture classification, cord injury status |

Five simultaneous outcome predictions: in-hospital mortality (AUC 0.930), major complication (0.851), ED-to-OR transfer (0.827), non-routine discharge (0.763), and prolonged length of stay (0.806).

## Architecture

```
Stage 1 ──► Stage 2 ──► Stage 3 ──► Stage 4
  │            │            │            │
  ▼            ▼            ▼            ▼
5 outputs   5 outputs   5 outputs   5 outputs

Each stage: BatchNorm → Dense(128) → GELU → Dropout(0.3) → Dense(128) → GELU → Dropout(0.3)
Hidden state (128d) passes forward to next stage
```

## Repository Structure

```
├── SCI_Triage_Model_retrained.py    # Main training pipeline (data loading → training → evaluation → figures)
├── rebuild_data_only.py             # Re-run data pipeline without retraining (saves intermediate_data.pkl)
├── sensitivity_analyses.py          # ISS-excluded and sparse 10-feature sensitivity analyses
├── sci_subgroup_paper.py            # SCI-specific subgroup analysis (n=38,144 cord-injured patients)
├── requirements.txt                 # Python dependencies
└── README.md
```

## Data

This study uses the **National Trauma Data Standard Participant Use File (NTDS PUF)** for calendar years 2014–2018, a de-identified extract of the American College of Surgeons Trauma Quality Improvement Program (TQIP) registry. The NTDS PUF is available to researchers through the [American College of Surgeons](https://www.facs.org/quality-programs/trauma/quality/national-trauma-data-bank/) upon completion of a data use agreement.

Use of de-identified PUF data was exempt from institutional review board approval per the Common Rule (45 CFR 46.101(b)(4)).

## Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0 (CUDA recommended)
- scikit-learn, pandas, numpy
- xgboost, captum, matplotlib

```bash
pip install -r requirements.txt
```

## Usage

### Full pipeline (training + evaluation + figures)

```bash
python SCI_Triage_Model_retrained.py
```

This runs the complete pipeline: data loading, cohort assembly, feature engineering, model training, test evaluation, bootstrap CIs, subgroup analysis, calibration, feature importance, baseline comparisons, ablation study, temporal validation, and all manuscript figures/tables. Outputs to `SCI_output/`.

### Sensitivity analyses only (requires prior full run)

```bash
# Step 1: Rebuild data arrays without retraining (~5 min)
python rebuild_data_only.py

# Step 2: Run ISS-excluded and sparse model analyses (~20 min)
python sensitivity_analyses.py
```

### SCI subgroup analysis

```bash
python sci_subgroup_paper.py
```

## Hardware

Developed and tested on:
- NVIDIA GeForce RTX 5070 Ti (17.1 GB VRAM)
- 63.5 GB system RAM
- Training time: ~15 minutes for full pipeline

## Citation

*Manuscript under review.*

## License

This project is licensed under the MIT License.
