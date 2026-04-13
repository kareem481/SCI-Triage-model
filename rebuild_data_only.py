"""
REBUILD DATA PIPELINE & SAVE — No model training
=================================================
This script re-executes ONLY the data loading and feature engineering
from SCI_Triage_Model_retrained.py (lines 1–1748), skipping all
model training, evaluation, and analysis.

Takes ~5 min on your machine (data loading + feature engineering).
Saves intermediate_data.pkl for sensitivity_analyses.py.

Usage:
  python rebuild_data_only.py
"""

import sys, os

MAIN_SCRIPT = 'SCI_Triage_Model_retrained.py'

if not os.path.exists(MAIN_SCRIPT):
    print(f'ERROR: {MAIN_SCRIPT} not found in current directory.')
    print(f'  Run from: cd "C:\\Users\\akmak\\Desktop\\SCI triage model"')
    sys.exit(1)

print('=' * 70)
print('REBUILDING DATA PIPELINE ONLY (no training)')
print('=' * 70)

# Read the main script
with open(MAIN_SCRIPT, 'r', encoding='utf-8') as f:
    full_source = f.read()

# Extract everything UP TO the scaling step (line ~1749)
# This includes: imports, data loading, cohort assembly, feature engineering,
# stage assignment, one-hot encoding, missingness indicators, and train/val/test split.
# It does NOT include model training or any analysis.

marker = '# ---- 5. Scale (fit on train only) ----'
if marker not in full_source:
    print(f'ERROR: Could not find marker "{marker}" in {MAIN_SCRIPT}')
    print('  The main script may have been modified. Aborting.')
    sys.exit(1)

data_pipeline_code = full_source.split(marker)[0]

print(f'  Executing data pipeline ({len(data_pipeline_code.splitlines()):,} lines)...')
print(f'  This loads 5 years of PUF data and builds the feature matrix.')
print(f'  No model training will occur.')
print()

# Execute the data pipeline in the current namespace
exec(data_pipeline_code, globals())

# Now we have: X_df, df_sci, TARGET_COLS, train_idx, temp_idx,
#              stage_indices, STAGE_DIMS, y, X_train, X_temp, etc.

print()
print('=' * 70)
print('SAVING INTERMEDIATE DATA')
print('=' * 70)

import numpy as np, pickle
from pathlib import Path

# These variables were created by the exec'd code
save_data = {
    'feature_names': list(X_df.columns),
    'X_raw': X_df.values.astype(np.float32),
    'y': df_sci[TARGET_COLS].values.astype(np.float32),
    'train_idx': train_idx,
    'temp_idx': temp_idx,
    'stage_indices': stage_indices,
    'STAGE_DIMS': STAGE_DIMS,
    'TARGET_COLS': TARGET_COLS,
}

save_path = OUTPUT_DIR / 'intermediate_data.pkl'
with open(save_path, 'wb') as f:
    pickle.dump(save_data, f, protocol=4)

print(f'  Saved: {save_path}')
print(f'  Size:  {save_path.stat().st_size / 1e9:.2f} GB')
print(f'  Features: {len(save_data["feature_names"])}')
print(f'  Patients: {save_data["X_raw"].shape[0]:,}')
print()
print(f'  Now run: python sensitivity_analyses.py')
print('=' * 70)
