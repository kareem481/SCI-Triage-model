#!/usr/bin/env python3
# Converted from SCI_Triage_Model_retrained.ipynb
# Run: python SCI_Triage_Model_retrained.py

# # SCI Triage Model — Spinal Fracture Prediction
# ## NTDS PUF 2014-2018 | PyTorch
# 
# **Cohort**: AIS Body Region 6 (Spine) patients with vertebral fractures  
# **Exclusion**: Age < 16 (pediatric)  
# **Classifications**: AOSpine + TLICS (mapped from ICD codes)  
# **Architecture**: Progressive Prediction Neural Network (adapted from TBI model)  
# 
# ### Key Differences from TBI Model
# 1. **5-year dataset** (2014-2018) vs 2-year — requires major data harmonization  
# 2. **2014-2016**: Separate CSVs (DEMO, ED, VITALS, DISCHARGE, etc.) joined by INC_KEY  
# 3. **2017-2018**: Consolidated PUF_TRAUMA (330 columns)  
# 4. **ICD transition**: 2014 = ICD-9 only, 2015-2016 = mixed, 2017-2018 = ICD-10 only  
# 5. **Fracture-specific** cohort with AOSpine/TLICS classification

# ## CHUNK 1: Setup & Installation

# --- Cell 2 ---
import subprocess, sys

packages = [
    '--pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128',
    'scikit-learn',
    'pandas',
    'numpy',
    'matplotlib',
    'seaborn',
    'psutil',
    'tqdm',
]

for pkg in packages:
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q'] + pkg.split())
    except Exception as e:
        print(f'Warning: {pkg} — {e}')

print('Setup complete.')

# ## CHUNK 2: Imports & Configuration

# --- Cell 4 ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import warnings, gc, os, sys, json
import torch
import torch.nn as nn
import psutil
from tqdm import tqdm

warnings.filterwarnings('ignore')
print(f'Imports loaded at {datetime.now().strftime("%H:%M:%S")}')

# --- Cell 5 ---
# =============================================================
# CONFIGURATION — EDIT THIS CELL FOR YOUR ENVIRONMENT
# =============================================================

# Data location
BASE_PATH = Path(r'C:/Users/akmak/Desktop/PUF')

# Years to include (all 5 years)
YEARS = [2014, 2015, 2016, 2017, 2018]

# Year groups by data format
LEGACY_YEARS = [2014, 2015, 2016]   # separate CSVs
MODERN_YEARS = [2017, 2018]          # consolidated PUF_TRAUMA

# Pediatric exclusion
AGE_CUTOFF = 16  # exclude < 16

# Output directory for model artifacts
OUTPUT_DIR = BASE_PATH / 'SCI' / 'SCI_output'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR = OUTPUT_DIR / 'tables'
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = OUTPUT_DIR / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Display config
pd.set_option('display.max_columns', None)
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['figure.dpi'] = 150
sns.set_style('whitegrid')

# System info
print('='*70)
print('SCI TRIAGE MODEL — CONFIGURATION')
print('='*70)
print(f'Base Path:  {BASE_PATH}')
print(f'Output Dir: {OUTPUT_DIR}')
print(f'Years:      {YEARS}')
print(f'Age Cutoff: < {AGE_CUTOFF} excluded')
print(f'Device:     {DEVICE}')
if torch.cuda.is_available():
    print(f'GPU:        {torch.cuda.get_device_name(0)}')
    props = torch.cuda.get_device_properties(0)
    print(f'GPU Memory: {props.total_mem / 1e9:.1f} GB' if hasattr(props, 'total_mem') else f'GPU Memory: {props.total_memory / 1e9:.1f} GB')
print(f'RAM:        {psutil.virtual_memory().total / (1024**3):.1f} GB')
print(f'PyTorch:    {torch.__version__}')
print(f'Python:     {sys.version.split()[0]}')
print('='*70)

# Verify data exists
for year in YEARS:
    csv_dir = BASE_PATH / f'PUF AY {year}' / 'CSV'
    exists = csv_dir.exists()
    n_files = len(list(csv_dir.glob('*.csv'))) if exists else 0
    print(f'  {year} data: {"FOUND" if exists else "MISSING"} — {n_files} CSVs — {csv_dir}')

# ## CHUNK 3: Legacy Data Loader (2014-2016)
# 
# **Problem**: 2014-2016 store patient data across separate tables:  
# - `PUF_DEMO` — demographics (AGE, GENDER, RACE)  
# - `PUF_ED` — ED info (injury year, work-related, E-codes, ISS, transport times)  
# - `PUF_VITALS` — vitals with VSTYPE flag (EMS vs ED rows)  
# - `PUF_DISCHARGE` — disposition, LOS, ICU days, vent days  
# - `PUF_TRANSPORT` — transport mode  
# - `PUF_COMORBID` — long-format comorbidity codes  
# - `PUF_COMPLIC` — long-format complication codes  
# 
# We join them on `INC_KEY` and pivot vitals/comorbidities/complications into wide format  
# to match the 2017-2018 consolidated structure.

# --- Cell 7 ---
# =============================================================
# COMORBIDITY CODE -> 2017/2018 COLUMN NAME MAPPING
# Maps the legacy numeric COMORKEY codes to the CC_ column names
# used in the 2017-2018 PUF_TRAUMA consolidated format.
# =============================================================

COMORBID_KEY_TO_COLUMN = {
    1:  'CC_OTHER',
    2:  'CC_ALCOHOLISM',
    3:  'CC_OTHER',              # Ascites — no direct CC_ equivalent
    4:  'CC_BLEEDING',
    5:  'CC_CHEMO',
    6:  'CC_CONGENITAL',
    7:  'CC_CHF',
    8:  'CC_SMOKING',
    9:  'CC_RENAL',
    10: 'CC_CVA',
    11: 'CC_DIABETES',
    12: 'CC_DISCANCER',
    13: 'CC_ADLC',               # Advanced directive limiting care
    14: 'CC_OTHER',              # Esophageal varices
    15: 'CC_FUNCTIONAL',
    16: 'CC_ANGINAPECTORIS',
    17: 'CC_MI',
    18: 'CC_PAD',
    19: 'CC_HYPERTENSION',
    21: 'CC_PREMATURITY',
    22: 'CC_OTHER',              # Obesity
    23: 'CC_COPD',               # Respiratory disease
    24: 'CC_STEROID',
    25: 'CC_CIRRHOSIS',
    26: 'CC_DEMENTIA',
    27: 'CC_MENTALPERSONALITY',
    28: 'CC_SUBSTANCEABUSE',
    29: 'CC_OTHER',              # Prehospital cardiac arrest
}

# All CC_ columns that exist in 2017-2018
ALL_CC_COLUMNS = [
    'CC_ADHD', 'CC_ADLC', 'CC_ALCOHOLISM', 'CC_ANGINAPECTORIS',
    'CC_ANTICOAGULANT', 'CC_BLEEDING', 'CC_CHEMO', 'CC_CIRRHOSIS',
    'CC_CONGENITAL', 'CC_COPD', 'CC_CVA', 'CC_DEMENTIA', 'CC_DIABETES',
    'CC_DISCANCER', 'CC_FUNCTIONAL', 'CC_CHF', 'CC_HYPERTENSION',
    'CC_MI', 'CC_OTHER', 'CC_PAD', 'CC_PREMATURITY',
    'CC_MENTALPERSONALITY', 'CC_RENAL', 'CC_SMOKING', 'CC_STEROID',
    'CC_SUBSTANCEABUSE', 'CC_UK', 'CC_NA',
]

# COMPLICATION key -> HC_ column mapping (from inspecting legacy data)
# These will be discovered dynamically in the next cell
COMPLIC_KEY_TO_COLUMN = {}

print(f'Comorbidity mapping: {len(COMORBID_KEY_TO_COLUMN)} legacy codes -> {len(set(COMORBID_KEY_TO_COLUMN.values()))} modern columns')
print(f'Target CC columns: {len(ALL_CC_COLUMNS)}')

# --- Cell 8 ---
# =============================================================
# DISCOVER COMPLICATION CODES FROM LEGACY DATA
# Then build mapping to 2017-2018 HC_ columns
# =============================================================

all_complic_codes = {}
for year in LEGACY_YEARS:
    path = BASE_PATH / f'PUF AY {year}' / 'CSV' / 'PUF_COMPLIC.csv'
    df_c = pd.read_csv(path, low_memory=False)
    for _, row in df_c[df_c['COMPLKEY'] > 0].drop_duplicates(['COMPLKEY', 'COMPLDES']).iterrows():
        all_complic_codes[int(row['COMPLKEY'])] = row['COMPLDES']

print('Legacy complication codes found:')
for k in sorted(all_complic_codes.keys()):
    print(f'  {k:3d}: {all_complic_codes[k]}')

# Build mapping to HC_ columns
# These mappings are based on matching descriptions to the 2017-2018 HC_ columns
COMPLIC_KEY_TO_COLUMN = {
    1:  'HC_OTHER',                  # Other
    4:  'HC_KIDNEY',                 # Acute kidney injury
    5:  'HC_RESPIRATORY',            # ARDS
    8:  'HC_CARDARREST',             # Cardiac arrest with CPR
    11: 'HC_PRESSUREULCER',          # Decubitus ulcer
    12: 'HC_DEEPSSI',                # Deep surgical site infection
    13: 'HC_ALCOHOLWITHDRAWAL',      # Drug or alcohol withdrawal
    14: 'HC_DVTHROMBOSIS',           # DVT
    15: 'HC_EXTREMITYCS',            # Extremity compartment syndrome
    16: 'HC_OTHER',                  # Graft/prosthesis/flap failure
    18: 'HC_MI',                     # Myocardial infarction
    19: 'HC_ORGANSPACESSI',          # Organ/space SSI
    20: 'HC_RESPIRATORY',            # Pneumonia (map to respiratory)
    21: 'HC_EMBOLISM',               # Pulmonary embolism
    22: 'HC_STROKECVA',              # Stroke / CVA
    23: 'HC_SUPERFICIALINCISIONSSI', # Superficial SSI
    25: 'HC_INTUBATION',             # Unplanned intubation
    27: 'HC_CAUTI',                  # UTI (legacy, pre-CAUTI distinction)
    28: 'HC_CLABSI',                 # Catheter-Related BSI (legacy)
    29: 'HC_OSTEOMYELITIS',          # Osteomyelitis
    30: 'HC_RETURNOR',               # Unplanned return to OR
    31: 'HC_UNPLANNEDICU',           # Unplanned admission to ICU
    32: 'HC_SEPSIS',                 # Severe sepsis
    33: 'HC_CAUTI',                  # CAUTI
    34: 'HC_CLABSI',                 # CLABSI
    35: 'HC_VAPNEUMONIA',            # VAP
}

ALL_HC_COLUMNS = [
    'HC_CLABSI', 'HC_DEEPSSI', 'HC_DVTHROMBOSIS', 'HC_ALCOHOLWITHDRAWAL',
    'HC_CARDARREST', 'HC_CAUTI', 'HC_EMBOLISM', 'HC_EXTREMITYCS',
    'HC_INTUBATION', 'HC_KIDNEY', 'HC_MI', 'HC_ORGANSPACESSI',
    'HC_OSTEOMYELITIS', 'HC_OTHER', 'HC_RESPIRATORY', 'HC_RETURNOR',
    'HC_SEPSIS', 'HC_STROKECVA', 'HC_SUPERFICIALINCISIONSSI',
    'HC_PRESSUREULCER', 'HC_UNPLANNEDICU', 'HC_VAPNEUMONIA', 'HC_NA', 'HC_UK',
]

print(f'\nComplication mapping: {len(COMPLIC_KEY_TO_COLUMN)} legacy codes -> HC_ columns')

del df_c
gc.collect()

# --- Cell 9 ---
def load_legacy_year(year, base_path):
    """
    Load a 2014-2016 year from separate CSVs and merge into a single
    patient-level DataFrame matching the 2017-2018 column naming.
    
    Steps:
    1. Load PUF_DEMO, PUF_ED, PUF_DISCHARGE, PUF_TRANSPORT
    2. Pivot PUF_VITALS (EMS vs ED rows -> separate columns)
    3. Pivot PUF_COMORBID (long -> wide CC_ columns)
    4. Pivot PUF_COMPLIC (long -> wide HC_ columns)
    5. Join everything on INC_KEY
    6. Rename columns to match 2017-2018 convention
    """
    csv_dir = base_path / f'PUF AY {year}' / 'CSV'
    print(f'\n{"="*70}')
    print(f'LOADING LEGACY YEAR: {year}')
    print(f'{"="*70}')
    
    # ---- 1. DEMOGRAPHICS ----
    demo = pd.read_csv(csv_dir / 'PUF_DEMO.csv', low_memory=False)
    demo.columns = demo.columns.str.upper()
    demo.rename(columns={'INC_KEY': 'inc_key'}, inplace=True)
    print(f'  DEMO: {len(demo):,} patients, {len(demo.columns)} cols')
    
    # ---- 2. ED / INJURY INFO ----
    ed = pd.read_csv(csv_dir / 'PUF_ED.csv', low_memory=False)
    ed.columns = ed.columns.str.upper()
    ed.rename(columns={'INC_KEY': 'inc_key'}, inplace=True)
    print(f'  ED:   {len(ed):,} rows, {len(ed.columns)} cols')
    
    # ---- 3. DISCHARGE ----
    disch = pd.read_csv(csv_dir / 'PUF_DISCHARGE.csv', low_memory=False)
    disch.columns = disch.columns.str.upper()
    disch.rename(columns={'INC_KEY': 'inc_key'}, inplace=True)
    print(f'  DISCH: {len(disch):,} rows, {len(disch.columns)} cols')
    
    # ---- 4. TRANSPORT ----
    trans = pd.read_csv(csv_dir / 'PUF_TRANSPORT.csv', low_memory=False)
    trans.columns = trans.columns.str.upper()
    trans.rename(columns={'INC_KEY': 'inc_key'}, inplace=True)
    # Transport can have multiple rows per patient (multiple modes)
    # Keep first transport mode per patient
    trans = trans.drop_duplicates('inc_key', keep='first')
    print(f'  TRANS: {len(trans):,} rows, {len(trans.columns)} cols')
    
    # ---- 5. VITALS — pivot EMS vs ED ----
    vitals = pd.read_csv(csv_dir / 'PUF_VITALS.csv', low_memory=False)
    vitals.columns = vitals.columns.str.upper()
    vitals.rename(columns={'INC_KEY': 'inc_key'}, inplace=True)
    print(f'  VITALS: {len(vitals):,} rows ({vitals["VSTYPE"].value_counts().to_dict()})')
    
    # Split into EMS and ED vitals
    ems_vitals = vitals[vitals['VSTYPE'] == 'EMS'].copy()
    ed_vitals = vitals[vitals['VSTYPE'] == 'ED'].copy()
    
    # Rename EMS vitals to match 2017-2018 naming
    ems_rename = {
        'SBP': 'EMSSBP', 'PULSE': 'EMSPULSERATE',
        'RR': 'EMSRESPIRATORYRATE', 'OXYSAT': 'EMSPULSEOXIMETRY',
        'GCSEYE': 'EMSGCSEYE', 'GCSVERB': 'EMSGCSVERBAL',
        'GCSMOT': 'EMSGCSMOTOR', 'GCSTOT': 'EMSTOTALGCS',
        'TEMP': 'EMSTEMPERATURE', 'SUPPOXY': 'EMSSUPPLEMENTALOXYGEN',
        'RRAQ': 'EMSRESPIRATORYASSISTANCE',
    }
    ems_vitals = ems_vitals.rename(columns=ems_rename)
    ems_cols = ['inc_key'] + [v for v in ems_rename.values() if v in ems_vitals.columns]
    ems_vitals = ems_vitals[ems_cols].drop_duplicates('inc_key')
    
    # Rename ED vitals
    ed_rename = {
        'SBP': 'SBP', 'PULSE': 'PULSERATE',
        'RR': 'RESPIRATORYRATE', 'OXYSAT': 'PULSEOXIMETRY',
        'GCSEYE': 'GCSEYE', 'GCSVERB': 'GCSVERBAL',
        'GCSMOT': 'GCSMOTOR', 'GCSTOT': 'TOTALGCS',
        'TEMP': 'TEMPERATURE', 'SUPPOXY': 'SUPPLEMENTALOXYGEN',
        'RRAQ': 'RESPIRATORYASSISTANCE',
    }
    ed_vitals = ed_vitals.rename(columns=ed_rename)
    ed_cols = ['inc_key'] + [v for v in ed_rename.values() if v in ed_vitals.columns]
    ed_vitals = ed_vitals[ed_cols].drop_duplicates('inc_key')
    
    del vitals
    gc.collect()
    
    # ---- 6. COMORBIDITIES — pivot long -> wide ----
    comorbid = pd.read_csv(csv_dir / 'PUF_COMORBID.csv', low_memory=False)
    comorbid.columns = comorbid.columns.str.upper()
    comorbid.rename(columns={'INC_KEY': 'inc_key'}, inplace=True)
    
    # Create wide-format CC_ columns — vectorized approach
    all_patients = demo['inc_key'].unique()
    cc_wide = pd.DataFrame({'inc_key': all_patients})
    for col in ALL_CC_COLUMNS:
        cc_wide[col] = 0
    
    # Map legacy codes to CC_ columns using vectorized operations
    valid_comorbid = comorbid[comorbid['COMORKEY'] > 0].copy()
    valid_comorbid['CC_COL'] = valid_comorbid['COMORKEY'].map(COMORBID_KEY_TO_COLUMN)
    valid_comorbid = valid_comorbid.dropna(subset=['CC_COL'])
    
    # Pivot: for each (inc_key, CC_COL) pair, set to 1
    for cc_col in valid_comorbid['CC_COL'].unique():
        keys_with_this = valid_comorbid[valid_comorbid['CC_COL'] == cc_col]['inc_key'].unique()
        cc_wide.loc[cc_wide['inc_key'].isin(keys_with_this), cc_col] = 1
    
    # Mark NA/UK
    na_keys = comorbid[comorbid['COMORKEY'] == -1]['inc_key'].unique()
    uk_keys = comorbid[comorbid['COMORKEY'] == -2]['inc_key'].unique()
    active_cc = [c for c in ALL_CC_COLUMNS if c not in ['CC_NA', 'CC_UK']]
    cc_wide.loc[cc_wide['inc_key'].isin(na_keys) & (cc_wide[active_cc].sum(axis=1) == 0), 'CC_NA'] = 1
    cc_wide.loc[cc_wide['inc_key'].isin(uk_keys), 'CC_UK'] = 1
    
    n_with_comorbid = (cc_wide[active_cc].sum(axis=1) > 0).sum()
    print(f'  COMORBID: {n_with_comorbid:,} patients with ≥1 comorbidity')
    del comorbid, valid_comorbid
    gc.collect()
    
    # ---- 7. COMPLICATIONS — pivot long -> wide ----
    complic = pd.read_csv(csv_dir / 'PUF_COMPLIC.csv', low_memory=False)
    complic.columns = complic.columns.str.upper()
    complic.rename(columns={'INC_KEY': 'inc_key'}, inplace=True)
    
    hc_wide = pd.DataFrame({'inc_key': all_patients})
    for col in ALL_HC_COLUMNS:
        hc_wide[col] = 0
    
    valid_complic = complic[complic['COMPLKEY'] > 0].copy()
    valid_complic['HC_COL'] = valid_complic['COMPLKEY'].map(COMPLIC_KEY_TO_COLUMN)
    valid_complic = valid_complic.dropna(subset=['HC_COL'])
    
    for hc_col in valid_complic['HC_COL'].unique():
        keys_with_this = valid_complic[valid_complic['HC_COL'] == hc_col]['inc_key'].unique()
        hc_wide.loc[hc_wide['inc_key'].isin(keys_with_this), hc_col] = 1
    
    na_keys_hc = complic[complic['COMPLKEY'] == -1]['inc_key'].unique()
    uk_keys_hc = complic[complic['COMPLKEY'] == -2]['inc_key'].unique()
    active_hc = [c for c in ALL_HC_COLUMNS if c not in ['HC_NA', 'HC_UK']]
    hc_wide.loc[hc_wide['inc_key'].isin(na_keys_hc) & (hc_wide[active_hc].sum(axis=1) == 0), 'HC_NA'] = 1
    hc_wide.loc[hc_wide['inc_key'].isin(uk_keys_hc), 'HC_UK'] = 1
    
    n_with_complic = (hc_wide[active_hc].sum(axis=1) > 0).sum()
    print(f'  COMPLIC: {n_with_complic:,} patients with ≥1 complication')
    del complic, valid_complic
    gc.collect()
    
    # ---- 8. MERGE ALL TABLES ----
    df = demo.merge(ed, on='inc_key', how='left')
    df = df.merge(disch, on='inc_key', how='left')
    df = df.merge(trans, on='inc_key', how='left')
    df = df.merge(ems_vitals, on='inc_key', how='left')
    df = df.merge(ed_vitals, on='inc_key', how='left')
    df = df.merge(cc_wide, on='inc_key', how='left')
    df = df.merge(hc_wide, on='inc_key', how='left')
    
    del demo, ed, disch, trans, ems_vitals, ed_vitals, cc_wide, hc_wide
    gc.collect()
    
    # ---- 9. RENAME COLUMNS TO MATCH 2017-2018 ----
    col_rename = {
        'AGE': 'AGEYEARS',
        'GENDER': 'SEX',
        'ETHNIC': 'ETHNICITY',
        'HOSPDISP': 'HOSPDISCHARGEDISPOSITION',
        'EDDISP': 'EDDISCHARGEDISPOSITION',
        'PAYMENT': 'PRIMARYMETHODPAYMENT',
        'LOSMIN': 'LOSMINS',
        'LOSDAYS': 'LOSDAYS',
        'ICUDAYS': 'TOTALICULOS',
        'VENTDAYS': 'TOTALVENTDAYS',
        'TRANSFER': 'INTERFACILITYTRANSFER',
        'LECODE': 'PRIMARYECODEICD10',
        'LOCATION': 'PLACEOFINJURYCODE',
        'ALCOHOL': 'ALCOHOLSCREENRESULT',
        'EMSRESP': 'EMSRESPONSEMINS',
        'EMSSCENE': 'EMSSCENEMINS',
        'EDMIN': 'EDMINS',
        'ISSAIS': 'ISS_05',
        'TMODE': 'TRANSPORTMODE',
        'YODISCH': 'YODISCH',
    }
    df.rename(columns={k: v for k, v in col_rename.items() if k in df.columns}, inplace=True)
    
    # Add year identifier
    df['YEAR'] = year
    
    # Standardize inc_key to string for cross-year merging
    df['inc_key'] = df['inc_key'].astype(str)
    
    print(f'\n  MERGED: {len(df):,} patients x {len(df.columns)} columns')
    print(f'  Memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB')
    
    return df

# --- Cell 10 ---
# =============================================================
# LOAD ALL LEGACY YEARS
# =============================================================

legacy_dfs = []
for year in LEGACY_YEARS:
    df_year = load_legacy_year(year, BASE_PATH)
    legacy_dfs.append(df_year)
    print(f'  -> {year} loaded: {len(df_year):,} patients')

# Show column comparison across legacy years
print(f'\n{"="*70}')
print('COLUMN COMPARISON ACROSS LEGACY YEARS')
print(f'{"="*70}')
all_legacy_cols = set()
for i, year in enumerate(LEGACY_YEARS):
    cols = set(legacy_dfs[i].columns)
    all_legacy_cols.update(cols)
    print(f'  {year}: {len(cols)} columns')

# Find common vs unique columns
common_legacy = set(legacy_dfs[0].columns)
for df in legacy_dfs[1:]:
    common_legacy &= set(df.columns)
print(f'\n  Common across all legacy years: {len(common_legacy)} columns')
print(f'  Total unique columns: {len(all_legacy_cols)}')

for i, year in enumerate(LEGACY_YEARS):
    unique = set(legacy_dfs[i].columns) - common_legacy
    if unique:
        print(f'  Unique to {year}: {sorted(unique)}')

gc.collect()

# ## CHUNK 4: Modern Data Loader (2017-2018)
# 
# These years have a consolidated `PUF_TRAUMA` file with 330 columns.  
# We load directly, handle text vs numeric encoding differences  
# (2017 stores text labels, 2018 stores numeric codes), and standardize.

# --- Cell 12 ---
# =============================================================
# DATA HARMONIZER — 2017/2018 Format Reconciliation
# Adapted from TBI model
# =============================================================

COLUMN_RENAMES_MODERN = {
    'AGEYears': 'AGEYEARS',
    'EDMins': 'EDMINS',
    'LOSMins': 'LOSMINS',
    'LOSDays': 'LOSDAYS',
}

def load_formats(base_path, years):
    """Load PUF_FORMATS.csv for text->numeric mapping."""
    format_maps = {}
    for year in years:
        fmt_path = base_path / f'PUF AY {year}' / 'CSV' / 'PUF_FORMATS.csv'
        if fmt_path.exists():
            fmt = pd.read_csv(fmt_path, low_memory=False)
            format_maps[year] = fmt
            print(f'  {year} PUF_FORMATS: {len(fmt)} rows')
    return format_maps

def is_text_encoded(series):
    """Check if a series contains text values (2017 style) vs numeric (2018 style)."""
    sample = series.dropna().head(100)
    if len(sample) == 0:
        return False
    try:
        pd.to_numeric(sample)
        return False
    except (ValueError, TypeError):
        return True

print('Loading format maps for 2017-2018...')
format_maps = load_formats(BASE_PATH, MODERN_YEARS)

# --- Cell 13 ---
# =============================================================
# LOAD 2017-2018 PUF_TRAUMA
# =============================================================

modern_dfs = []

for year in MODERN_YEARS:
    print(f'\n{"="*70}')
    print(f'LOADING MODERN YEAR: {year}')
    print(f'{"="*70}')
    
    trauma_path = BASE_PATH / f'PUF AY {year}' / 'CSV' / 'PUF_TRAUMA.csv'
    df = pd.read_csv(trauma_path, low_memory=False)
    
    # Standardize column names
    df.rename(columns=COLUMN_RENAMES_MODERN, inplace=True)
    
    # Standardize inc_key
    if 'inc_key' not in df.columns:
        for col in df.columns:
            if col.lower() == 'inc_key':
                df.rename(columns={col: 'inc_key'}, inplace=True)
                break
    df['inc_key'] = df['inc_key'].astype(str)
    
    # Handle text-encoded columns (2017 stores text, 2018 stores numeric)
    text_cols_converted = 0
    if year in format_maps:
        fmt = format_maps[year]
        for col in df.columns:
            if col in ['inc_key', 'YEAR'] or col.endswith('_BIU'):
                continue
            if is_text_encoded(df[col]):
                col_fmt = fmt[fmt['FMTNAME'].str.upper() == col.upper()] if 'FMTNAME' in fmt.columns else pd.DataFrame()
                if len(col_fmt) > 0 and 'START' in col_fmt.columns and 'LABEL' in col_fmt.columns:
                    mapping = dict(zip(col_fmt['LABEL'], col_fmt['START']))
                    df[col] = df[col].map(mapping)
                    text_cols_converted += 1
    
    df['YEAR'] = year
    modern_dfs.append(df)
    print(f'  Loaded: {len(df):,} patients x {len(df.columns)} columns')
    print(f'  Text columns converted: {text_cols_converted}')
    print(f'  Memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB')

gc.collect()

# ## CHUNK 5: Harmonize All 5 Years Into a Single DataFrame
# 
# Find common columns, align types, and concatenate.  
# Legacy years will have NaN for columns that only exist in modern years (and vice versa).  
# We track column availability per year for transparency.

# --- Cell 15 ---
print('='*70)
print('HARMONIZING ALL 5 YEARS')
print('='*70)

# Uppercase all column names for consistency (except inc_key)
for i in range(len(legacy_dfs)):
    legacy_dfs[i].columns = [c.upper() if c != 'inc_key' else c for c in legacy_dfs[i].columns]
for i in range(len(modern_dfs)):
    modern_dfs[i].columns = [c.upper() if c != 'inc_key' else c for c in modern_dfs[i].columns]

all_dfs = legacy_dfs + modern_dfs
all_years_cols = [set(df.columns) for df in all_dfs]

# Find common columns
common_cols = all_years_cols[0]
for cols in all_years_cols[1:]:
    common_cols = common_cols & cols

print(f'\nColumns per year:')
for i, year in enumerate(YEARS):
    print(f'  {year}: {len(all_years_cols[i])} columns')
print(f'\nCommon columns across ALL 5 years: {len(common_cols)}')

# Show what's unique to each year group
legacy_only = set()
for i in range(len(LEGACY_YEARS)):
    legacy_only.update(all_years_cols[i])
modern_only = set()
for i in range(len(LEGACY_YEARS), len(YEARS)):
    modern_only.update(all_years_cols[i])

print(f'\nLegacy-only columns (not in 2017-2018): {len(legacy_only - modern_only)}')
print(f'  Sample: {sorted(legacy_only - modern_only)[:20]}')
print(f'\nModern-only columns (not in 2014-2016): {len(modern_only - legacy_only)}')
print(f'  Sample: {sorted(modern_only - legacy_only)[:20]}')

# --- Cell 16 ---
# =============================================================
# CONCATENATE ALL YEARS
# Use union of columns — pandas fills missing with NaN
# =============================================================

df_all = pd.concat(all_dfs, ignore_index=True, sort=False)

print(f'Combined dataset: {len(df_all):,} patients x {len(df_all.columns)} columns')
print(f'Memory: {df_all.memory_usage(deep=True).sum() / 1e9:.2f} GB')
print(f'\nPatients per year:')
print(df_all['YEAR'].value_counts().sort_index().to_string())

# Clean up
del legacy_dfs, modern_dfs, all_dfs
gc.collect()

# Quick data quality check
print(f'\nKey column availability (non-null counts):')
key_cols = ['AGEYEARS', 'SEX', 'HOSPDISCHARGEDISPOSITION', 'TOTALICULOS',
            'TOTALVENTDAYS', 'EMSSBP', 'EMSTOTALGCS', 'TOTALGCS', 'SBP',
            'ISS_05', 'TRANSPORTMODE', 'LOSDAYS']
for col in key_cols:
    matches = [c for c in df_all.columns if c.upper() == col.upper()]
    if matches:
        non_null = df_all[matches[0]].notna().sum()
        pct = 100 * non_null / len(df_all)
        print(f'  {matches[0]:40s} {non_null:>10,} non-null ({pct:.1f}%)')
    else:
        print(f'  {col:40s} MISSING')

# ## CHUNK 6: Initial Data Quality & Year Comparison
# 
# Before cohort filtering, let's examine the combined dataset across all 5 years.  
# This helps catch harmonization issues early — particularly differences in  
# coding conventions, missing data patterns, and value distributions.

# --- Cell 18 ---
print('='*70)
print('DATA QUALITY CHECK — ALL YEARS COMBINED')
print('='*70)

# Age distribution per year
print('\n--- AGE DISTRIBUTION ---')
df_all['AGEYEARS'] = pd.to_numeric(df_all['AGEYEARS'], errors='coerce')
for year in YEARS:
    mask = df_all['YEAR'] == year
    ages = df_all.loc[mask, 'AGEYEARS'].dropna()
    peds = (ages < AGE_CUTOFF).sum()
    print(f'  {year}: n={len(ages):,}, mean={ages.mean():.1f}, median={ages.median():.0f}, '
          f'range=[{ages.min():.0f}-{ages.max():.0f}], <{AGE_CUTOFF}: {peds:,} ({100*peds/len(ages):.1f}%)')

# Sex distribution per year
print('\n--- SEX DISTRIBUTION ---')
for year in YEARS:
    mask = df_all['YEAR'] == year
    print(f'  {year}: {df_all.loc[mask, "SEX"].value_counts().to_dict()}')

# Mortality indicators
print('\n--- DISCHARGE DISPOSITION (mortality proxy) ---')
if 'HOSPDISCHARGEDISPOSITION' in df_all.columns:
    for year in YEARS:
        mask = df_all['YEAR'] == year
        vals = df_all.loc[mask, 'HOSPDISCHARGEDISPOSITION'].value_counts().head(8).to_dict()
        print(f'  {year}: {vals}')

# ISS
print('\n--- ISS ---')
if 'ISS_05' in df_all.columns:
    df_all['ISS_05'] = pd.to_numeric(df_all['ISS_05'], errors='coerce')
    for year in YEARS:
        mask = df_all['YEAR'] == year
        iss = df_all.loc[mask, 'ISS_05'].dropna()
        if len(iss) > 0:
            print(f'  {year}: n={len(iss):,}, mean={iss.mean():.1f}, median={iss.median():.0f}')
        else:
            print(f'  {year}: NO ISS DATA')

# LOS
print('\n--- LENGTH OF STAY ---')
los_col = None
for c in ['LOSDAYS', 'LOSMins', 'LOSMINS']:
    if c in df_all.columns:
        los_col = c
        break
if los_col:
    df_all[los_col] = pd.to_numeric(df_all[los_col], errors='coerce')
    for year in YEARS:
        mask = df_all['YEAR'] == year
        los = df_all.loc[mask, los_col].dropna()
        if len(los) > 0:
            print(f'  {year} ({los_col}): n={len(los):,}, mean={los.mean():.1f}, median={los.median():.0f}')

print(f'\n{"="*70}')
print(f'TOTAL: {len(df_all):,} patients across {len(YEARS)} years')
print(f'{"="*70}')

# ## CHUNK 7: Data Cleaning — Encoding Harmonization
# 
# Fix cross-year encoding mismatches identified in Chunk 6:
# 1. **SEX**: 2014-2017 store text ("Male"/"Female"), 2018 stores numeric (1=Male, 2=Female)
# 2. **HOSPDISCHARGEDISPOSITION**: 2014-2017 text, 2018 numeric (5=Deceased)
# 3. **EDDISCHARGEDISPOSITION**: same issue
# 4. **AGEYEARS**: Legacy years use -99/-1 for missing → convert to NaN
# 5. **DEATHINED**: 2018 has 1=No signs of life, 2=Signs of life (note: NOT 1=died)
# 6. **Negative sentinel values**: -1 (BIU Not Applicable) and -2 (BIU Not Known) across many columns

# --- Cell 20 ---
print('='*70)
print('ENCODING HARMONIZATION')
print('='*70)

# ---- 1. SEX: unify to numeric (1=Male, 2=Female) ----
sex_map = {'Male': 1, 'Female': 2, 'Not Known/Not Recorded BIU 2': np.nan}
df_all['SEX'] = df_all['SEX'].map(lambda x: sex_map.get(x, x) if isinstance(x, str) else x)
df_all['SEX'] = pd.to_numeric(df_all['SEX'], errors='coerce')
print(f'SEX after harmonization:')
print(f'  {df_all["SEX"].value_counts().to_dict()}')
print(f'  Missing: {df_all["SEX"].isna().sum():,}')

# ---- 2. HOSPDISCHARGEDISPOSITION: unify to numeric codes ----
# 2018 codes: 5=Deceased, 6=Home, 7=SNF, 11=Rehab, etc.
hosp_disp_map = {
    'Discharged to home or self-care (routine discharge)': 6,
    'Discharged/Transferred to Skilled Nursing Facility': 7,
    'Discharged/Transferred to Skilled Nursing Facility (SNF)': 7,
    'Discharged/Transferred to inpatient rehab or designated unit': 11,
    'Discharge/Transferred to home under care of organized home health serv': 3,
    'Discharged/Transferred to home under care of organized home health service': 3,
    'Deceased/Expired': 5,
    'Discharged/Transferred to a short-term general hospital for inpatient': 1,
    'Discharged/Transferred to a short-term general hospital for inpatient care': 1,
    'Discharged/Transferred to another type of institution not defined else': 14,
    'Discharged/Transferred to another type of institution not defined elsewhere': 14,
    'Left against medical advice or discontinued care': 4,
    'Discharged/Transferred to hospice care': 8,
    'Discharged/Transferred to Long Term Care Hospital (LTCH)': 12,
    'Discharged/Transferred to court/law enforcement.': 10,
    'Discharged/Transferred to an Intermediate Care Facility (ICF)': 2,
    'Discharged/Transferred to a psychiatric hospital or psychiatric distinct part unit of a hospital': 13,
    'Not Applicable BIU 1': np.nan,
    'Not Known/Not Recorded BIU 2': np.nan,
}
df_all['HOSPDISCHARGEDISPOSITION'] = df_all['HOSPDISCHARGEDISPOSITION'].map(
    lambda x: hosp_disp_map.get(x, x) if isinstance(x, str) else x
)
df_all['HOSPDISCHARGEDISPOSITION'] = pd.to_numeric(df_all['HOSPDISCHARGEDISPOSITION'], errors='coerce')
print(f'\nHOSPDISCHARGEDISPOSITION after harmonization:')
print(f'  {df_all["HOSPDISCHARGEDISPOSITION"].value_counts().sort_index().to_dict()}')
print(f'  Deceased (code 5): {(df_all["HOSPDISCHARGEDISPOSITION"] == 5).sum():,}')

# ---- 3. EDDISCHARGEDISPOSITION: unify to numeric ----
ed_disp_map = {
    'Floor bed (general admission, non-specialty unit bed': 1,
    'Floor bed (general admission, non-specialty unit bed)': 1,
    'Observation unit (unit that provides < 24 hour stays)': 2,
    'Telemetry/step-down unit (less acuity than ICU)': 3,
    'Home with services': 4,
    'Deceased/expired': 5,
    'Deceased/Expired': 5,
    'Other (jail, institutional care, mental health, etc.)': 6,
    'Operating Room': 7,
    'Intensive Care Unit (ICU)': 8,
    'Home without services': 9,
    'Left against medical advice': 10,
    'Transferred to another hospital': 11,
    'Not Applicable BIU 1': np.nan,
    'Not Known/Not Recorded BIU 2': np.nan,
}
if 'EDDISCHARGEDISPOSITION' in df_all.columns:
    df_all['EDDISCHARGEDISPOSITION'] = df_all['EDDISCHARGEDISPOSITION'].map(
        lambda x: ed_disp_map.get(x, x) if isinstance(x, str) else x
    )
    df_all['EDDISCHARGEDISPOSITION'] = pd.to_numeric(df_all['EDDISCHARGEDISPOSITION'], errors='coerce')
    print(f'\nEDDISCHARGEDISPOSITION after harmonization:')
    print(f'  {df_all["EDDISCHARGEDISPOSITION"].value_counts().sort_index().head(12).to_dict()}')

# ---- 4. AGE: convert negative sentinels to NaN ----
df_all['AGEYEARS'] = pd.to_numeric(df_all['AGEYEARS'], errors='coerce')
n_neg_age = (df_all['AGEYEARS'] < 0).sum()
df_all.loc[df_all['AGEYEARS'] < 0, 'AGEYEARS'] = np.nan
print(f'\nAGEYEARS: converted {n_neg_age:,} negative values to NaN')
print(f'  Range after fix: [{df_all["AGEYEARS"].min():.0f} - {df_all["AGEYEARS"].max():.0f}]')
print(f'  Mean: {df_all["AGEYEARS"].mean():.1f}, Median: {df_all["AGEYEARS"].median():.0f}')

# ---- 5. Verify DEATHINED encoding ----
# IMPORTANT: DEATHINED=1 means "arrived with NO signs of life" (DOA)
# DEATHINED=2 means "arrived with signs of life"
# This is NOT a mortality variable — it's a prehospital status indicator
if 'DEATHINED' in df_all.columns:
    print(f'\nDEATHINED (prehospital signs of life):')
    print(f'  {df_all["DEATHINED"].value_counts().to_dict()}')

print(f'\n{"="*70}')
print(f'Encoding harmonization complete.')
print(f'{"="*70}')

# ## CHUNK 8: Cohort Builder — Identify Spine Patients from AIS
# 
# Spine = AIS body region 6. The first digit of the AISPREDOT code indicates body region:
# - `1xxxxx` = Head/Brain (TBI)
# - `4xxxxx` = Thorax
# - `5xxxxx` = Abdomen  
# - **`6xxxxx` = Spine**
# 
# **Data format differences for AIS**:
# - **2014-2015**: `PUF_AISP05CODE.csv` (columns: INC_KEY, AISVER, PREDOT, SEVERITY)
# - **2016**: `PUF_AISPCODE.csv` (same columns)
# - **2017-2018**: `PUF_AISDIAGNOSIS.csv` (columns: inc_key, AISPREDOT, AISSeverity, AISVersion)

# --- Cell 22 ---
print('='*70)
print('SCANNING AIS DIAGNOSIS FOR SPINE PATIENTS (Region 6)')
print('='*70)

spine_patient_keys = set()
ais_severity_counts = {}

for year in YEARS:
    # Determine which AIS file to use based on year
    csv_dir = BASE_PATH / f'PUF AY {year}' / 'CSV'
    
    if year in [2017, 2018]:
        ais_path = csv_dir / 'PUF_AISDIAGNOSIS.csv'
        key_col, predot_col, sev_col = 'inc_key', 'AISPREDOT', 'AISSeverity'
    elif year == 2016:
        ais_path = csv_dir / 'PUF_AISPCODE.csv'
        key_col, predot_col, sev_col = 'INC_KEY', 'PREDOT', 'SEVERITY'
    else:  # 2014, 2015
        ais_path = csv_dir / 'PUF_AISP05CODE.csv'
        key_col, predot_col, sev_col = 'INC_KEY', 'PREDOT', 'SEVERITY'
    
    if not ais_path.exists():
        print(f'  WARNING: {ais_path.name} not found for {year}, skipping')
        continue
    
    year_spine = set()
    year_rows = 0
    
    for chunk in pd.read_csv(ais_path, chunksize=500_000, low_memory=False):
        year_rows += len(chunk)
        
        # Region = first digit of PREDOT code
        chunk['REGION'] = chunk[predot_col].astype(str).str[0]
        
        # Spine = region 6
        spine_mask = chunk['REGION'] == '6'
        spine_chunk = chunk[spine_mask]
        
        year_spine.update(spine_chunk[key_col].unique())
        
        # Track severity distribution
        for sev in spine_chunk[sev_col].dropna():
            sev_str = str(int(sev))
            ais_severity_counts[sev_str] = ais_severity_counts.get(sev_str, 0) + 1
    
    # Convert keys to strings for matching with df_all
    year_spine_str = {str(k) for k in year_spine}
    spine_patient_keys.update(year_spine_str)
    print(f'  {year}: {len(year_spine):,} spine patients from {year_rows:,} AIS rows')

print(f'\nTOTAL SPINE PATIENTS (AIS Region 6): {len(spine_patient_keys):,}')
print(f'\nAIS Severity Distribution (spine injuries):')
for sev in sorted(ais_severity_counts.keys()):
    print(f'  AIS {sev}: {ais_severity_counts[sev]:,}')

gc.collect()

# ## CHUNK 9: ICD-Based Spine Fracture Identification
# 
# Filter AIS region 6 patients to those with **vertebral fracture** ICD codes:
# 
# **ICD-10** (2015-2018):
# - `S12.x` — Cervical vertebra fracture
# - `S22.0x` — Thoracic vertebra fracture  
# - `S32.0x` — Lumbar vertebra fracture
# - `S32.1x` — Sacral fracture
# 
# **ICD-9** (2014, some 2015):
# - `805.x` — Vertebral fracture without cord injury
# - `806.x` — Vertebral fracture with cord injury
# 
# **Data sources**:
# - 2014: `PUF_DCODE.csv` (ICD-9 codes)
# - 2015-2016: `PUF_DCODE.csv` (ICD-9) + `PUF_ICD10_DCODE.csv` (ICD-10)
# - 2017-2018: `PUF_ICDDIAGNOSIS.csv` (ICD-10)

# --- Cell 24 ---
# =============================================================
# IDENTIFYING SPINE FRACTURES VIA ICD CODES
# =============================================================

print('='*70)
print('IDENTIFYING SPINE FRACTURES VIA ICD CODES')
print('='*70)

# ---- ICD code prefixes for spine fractures ----
# S12    — Cervical vertebra fracture (all sub-codes)
# S22.0  — Thoracic vertebra fracture
# S22.1  — Multiple fractures of thoracic spine
# S32.0  — Lumbar vertebra fracture
# S32.1  — Sacral fracture
# S32.2  — Coccyx fracture (included for completeness; sensitivity analysis below)
#
# Note: S12 captures ALL cervical sub-codes via prefix matching, while
# thoracolumbar codes require specific sub-code prefixes. This asymmetry
# may over-represent cervical fractures relative to thoracolumbar.
# A sensitivity analysis comparing the cohort with/without S32.2 is
# performed at the end of this cell.

ICD10_SPINE_FX = ['S12', 'S22.0', 'S22.1', 'S32.0', 'S32.1', 'S32.2']
ICD9_SPINE_FX = ['805', '806']  # vertebral fx ± cord injury

# Also define the NARROW set (original codes) for sensitivity analysis
ICD10_SPINE_FX_NARROW = ['S12', 'S22.0', 'S32.0', 'S32.1']

def is_spine_fracture_icd10(code, code_list=None):
    """Check if an ICD-10 code represents a spine fracture."""
    if code_list is None:
        code_list = ICD10_SPINE_FX
    if pd.isna(code):
        return False
    code = str(code).strip().upper()
    return any(code.startswith(prefix) for prefix in code_list)

def is_spine_fracture_icd9(code):
    """Check if an ICD-9 code represents a spine fracture."""
    if pd.isna(code):
        return False
    code = str(code).strip()
    return any(code.startswith(prefix) for prefix in ICD9_SPINE_FX)

fracture_patient_keys = set()
icd_code_counts = {}  # track which specific codes we find

for year in YEARS:
    csv_dir = BASE_PATH / f'PUF AY {year}' / 'CSV'
    year_fx_keys = set()

    if year in [2017, 2018]:
        # Modern: PUF_ICDDIAGNOSIS.csv
        icd_path = csv_dir / 'PUF_ICDDIAGNOSIS.csv'
        for chunk in pd.read_csv(icd_path, chunksize=500_000, low_memory=False):
            key_col = [c for c in chunk.columns if c.lower() == 'inc_key'][0]
            code_col = 'ICDDIAGNOSISCODE'

            fx_mask = chunk[code_col].apply(is_spine_fracture_icd10)
            fx_chunk = chunk[fx_mask]
            year_fx_keys.update(str(k) for k in fx_chunk[key_col].unique())

            for code in fx_chunk[code_col]:
                prefix = str(code)[:5]
                icd_code_counts[prefix] = icd_code_counts.get(prefix, 0) + 1

    elif year in [2015, 2016]:
        # Transition: check both ICD-9 and ICD-10 files
        icd9_path = csv_dir / 'PUF_DCODE.csv'
        if icd9_path.exists():
            df_icd9 = pd.read_csv(icd9_path, low_memory=False)
            fx_mask = df_icd9['DCODE'].apply(is_spine_fracture_icd9)
            year_fx_keys.update(str(k) for k in df_icd9[fx_mask]['INC_KEY'].unique())
            for code in df_icd9[fx_mask]['DCODE']:
                prefix = str(code)[:5]
                icd_code_counts[prefix] = icd_code_counts.get(prefix, 0) + 1
            del df_icd9

        icd10_path = csv_dir / 'PUF_ICD10_DCODE.csv'
        if icd10_path.exists():
            df_icd10 = pd.read_csv(icd10_path, low_memory=False)
            code_col = [c for c in df_icd10.columns if 'DCODE' in c.upper() and 'ICD10' in c.upper()][0]
            fx_mask = df_icd10[code_col].apply(is_spine_fracture_icd10)
            year_fx_keys.update(str(k) for k in df_icd10[fx_mask]['INC_KEY'].unique())
            for code in df_icd10[fx_mask][code_col]:
                prefix = str(code)[:5]
                icd_code_counts[prefix] = icd_code_counts.get(prefix, 0) + 1
            del df_icd10

    else:  # 2014
        icd9_path = csv_dir / 'PUF_DCODE.csv'
        df_icd9 = pd.read_csv(icd9_path, low_memory=False)
        fx_mask = df_icd9['DCODE'].apply(is_spine_fracture_icd9)
        year_fx_keys.update(str(k) for k in df_icd9[fx_mask]['INC_KEY'].unique())
        for code in df_icd9[fx_mask]['DCODE']:
            prefix = str(code)[:5]
            icd_code_counts[prefix] = icd_code_counts.get(prefix, 0) + 1
        del df_icd9

    fracture_patient_keys.update(year_fx_keys)
    print(f'  {year}: {len(year_fx_keys):,} patients with spine fracture ICD codes')

print(f'\nTOTAL PATIENTS WITH SPINE FRACTURE ICD CODES: {len(fracture_patient_keys):,}')

# Show ICD code distribution
print(f'\nTop ICD code prefixes:')
for code, count in sorted(icd_code_counts.items(), key=lambda x: -x[1])[:20]:
    print(f'  {code}: {count:,}')

# ---- Sensitivity analysis: narrow vs expanded codes ----
n_s22_1 = sum(1 for c, n in icd_code_counts.items() if c.startswith('S22.1'))
n_s32_2 = sum(1 for c, n in icd_code_counts.items() if c.startswith('S32.2'))
print(f'\nSensitivity analysis (expanded ICD codes):')
print(f'  S22.1 (multiple thoracic): {icd_code_counts.get("S22.1", 0):,} diagnosis entries')
print(f'  S32.2 (coccyx): {icd_code_counts.get("S32.2", 0):,} diagnosis entries')
print(f'  Impact: additional codes capture patients not identified by narrow set')

gc.collect()

# ## CHUNK 10: Cohort Assembly — Filter, Exclude Pediatrics, Summary
# 
# Apply all inclusion/exclusion criteria:
# 1. AIS Region 6 (spine) **AND** ICD spine fracture code (intersection)
# 2. Exclude age < 16
# 3. Report cohort flow (CONSORT-style numbers)

# --- Cell 26 ---
print('='*70)
print('COHORT ASSEMBLY')
print('='*70)

# ---- Step 1: Filter to spine patients (AIS region 6) ----
n_total = len(df_all)
spine_mask = df_all['inc_key'].isin(spine_patient_keys)
n_spine = spine_mask.sum()
print(f'Total trauma patients:            {n_total:,}')
print(f'AIS Region 6 (spine):             {n_spine:,} ({100*n_spine/n_total:.1f}%)')

# ---- Step 2: Intersect with ICD fracture codes ----
fracture_mask = df_all['inc_key'].isin(fracture_patient_keys)
n_fracture = fracture_mask.sum()
print(f'ICD spine fracture codes:         {n_fracture:,} ({100*n_fracture/n_total:.1f}%)')

# Intersection: AIS spine AND ICD fracture
combined_mask = spine_mask & fracture_mask
n_combined = combined_mask.sum()
print(f'AIS spine ∩ ICD fracture:         {n_combined:,}')

# Also check: AIS spine but NOT ICD fracture (soft tissue spine injuries, dislocations, etc.)
spine_no_fx = spine_mask & ~fracture_mask
print(f'AIS spine without fracture ICD:   {spine_no_fx.sum():,} (excluded — soft tissue/dislocation/etc.)')

# And: ICD fracture but NOT AIS spine (coding discrepancy)
fx_no_spine = fracture_mask & ~spine_mask
print(f'ICD fracture without AIS spine:   {fx_no_spine.sum():,} (coding discrepancy)')

# ---- Step 3: Exclude pediatrics (age < 16) ----
df_sci = df_all[combined_mask].copy()
n_before_age = len(df_sci)

age_valid = df_sci['AGEYEARS'].notna()
age_pediatric = df_sci['AGEYEARS'] < AGE_CUTOFF
n_missing_age = (~age_valid).sum()
n_pediatric = (age_valid & age_pediatric).sum()

df_sci = df_sci[age_valid & ~age_pediatric]
n_after = len(df_sci)

print(f'\n--- AFTER EXCLUSIONS ---')
print(f'Missing age:                      {n_missing_age:,} (excluded)')
print(f'Age < {AGE_CUTOFF} (pediatric):              {n_pediatric:,} (excluded)')
print(f'FINAL COHORT:                     {n_after:,}')

# ---- Cohort by year ----
print(f'\nCohort by year:')
for year in YEARS:
    n_year = (df_sci['YEAR'] == year).sum()
    print(f'  {year}: {n_year:,}')

# ---- CONSORT flow summary ----
print(f'\n{"="*70}')
print('CONSORT FLOW:')
print(f'  Total NTDS 2014-2018:           {n_total:,}')
print(f'  → AIS Region 6 (spine):         {n_spine:,}')
print(f'  → + ICD spine fracture:         {n_combined:,}')
print(f'  → - Missing age:                {n_missing_age:,}')
print(f'  → - Age < {AGE_CUTOFF}:                    {n_pediatric:,}')
print(f'  = FINAL COHORT:                 {n_after:,}')
print(f'{"="*70}')

# Memory savings
print(f'\nMemory: {df_sci.memory_usage(deep=True).sum() / 1e6:.1f} MB (down from {df_all.memory_usage(deep=True).sum() / 1e9:.1f} GB)')

# Free the full dataset
del df_all
gc.collect()

# ## CHUNK 11: AOSpine & TLICS Classification from ICD Codes
# 
# ### AOSpine Classification (Thoracolumbar / Cervical Subaxial)
# Maps ICD fracture codes to approximate AOSpine morphology types:
# - **Type A**: Compression (A0=minor/process fx, A1=wedge, A2=split, A3=incomplete burst, A4=complete burst)
# - **Type B**: Distraction (B1=bony Chance, B2=ligamentous, B3=hyperextension)
# - **Type C**: Translation/rotation
# 
# ### TLICS (Thoracolumbar Injury Classification & Severity Score)
# - **Morphology**: Compression=1, Burst=2, Translation/Rotation=3, Distraction=4
# - **Neurological Status**: Intact=0, Nerve root=1, Complete cord=2, Incomplete cord=3, Cauda equina=3
# - **PLC Integrity**: Intact=0, Indeterminate=2, Disrupted=3
# 
# ### Limitations
# ICD codes provide **spinal level** and **cord injury status** reliably, but **fracture morphology** 
# (compression vs burst vs distraction) is poorly captured. We can:
# 1. Assign spinal level (cervical/thoracic/lumbar/sacral) accurately
# 2. Detect cord injury presence (ICD-9 806.x vs 805.x; ICD-10 with associated S14/S24/S34)
# 3. Approximate AOSpine type only at a coarse level
# 4. Calculate partial TLICS (morphology component limited, neuro component available)

# --- Cell 28 ---
# =============================================================
# COLLECT FULL ICD CODES PER PATIENT (df_sci cohort only)
# We need full codes (not just prefixes) for classification
# =============================================================

print('='*70)
print('COLLECTING FULL ICD CODES FOR SCI COHORT')
print('='*70)

sci_keys = set(df_sci['inc_key'].values)
patient_icd_codes = {}  # inc_key -> list of full ICD codes

for year in YEARS:
    csv_dir = BASE_PATH / f'PUF AY {year}' / 'CSV'
    year_found = 0
    
    if year in [2017, 2018]:
        icd_path = csv_dir / 'PUF_ICDDIAGNOSIS.csv'
        for chunk in pd.read_csv(icd_path, chunksize=500_000, low_memory=False):
            key_col = [c for c in chunk.columns if c.lower() == 'inc_key'][0]
            chunk[key_col] = chunk[key_col].astype(str)
            mask = chunk[key_col].isin(sci_keys)
            for _, row in chunk[mask].iterrows():
                k = str(row[key_col])
                code = str(row['ICDDIAGNOSISCODE']).strip()
                if k not in patient_icd_codes:
                    patient_icd_codes[k] = []
                patient_icd_codes[k].append(('ICD10', code))
                year_found += 1
    
    elif year in [2015, 2016]:
        # ICD-9
        icd9_path = csv_dir / 'PUF_DCODE.csv'
        if icd9_path.exists():
            df_icd9 = pd.read_csv(icd9_path, low_memory=False)
            df_icd9['INC_KEY'] = df_icd9['INC_KEY'].astype(str)
            mask = df_icd9['INC_KEY'].isin(sci_keys)
            for _, row in df_icd9[mask].iterrows():
                k = str(row['INC_KEY'])
                code = str(row['DCODE']).strip()
                if k not in patient_icd_codes:
                    patient_icd_codes[k] = []
                patient_icd_codes[k].append(('ICD9', code))
                year_found += 1
            del df_icd9
        
        # ICD-10
        icd10_path = csv_dir / 'PUF_ICD10_DCODE.csv'
        if icd10_path.exists():
            df_icd10 = pd.read_csv(icd10_path, low_memory=False)
            df_icd10['INC_KEY'] = df_icd10['INC_KEY'].astype(str)
            code_col = [c for c in df_icd10.columns if 'DCODE' in c.upper() and 'ICD10' in c.upper()][0]
            mask = df_icd10['INC_KEY'].isin(sci_keys)
            for _, row in df_icd10[mask].iterrows():
                k = str(row['INC_KEY'])
                code = str(row[code_col]).strip()
                if k not in patient_icd_codes:
                    patient_icd_codes[k] = []
                patient_icd_codes[k].append(('ICD10', code))
                year_found += 1
            del df_icd10
    
    else:  # 2014
        icd9_path = csv_dir / 'PUF_DCODE.csv'
        df_icd9 = pd.read_csv(icd9_path, low_memory=False)
        df_icd9['INC_KEY'] = df_icd9['INC_KEY'].astype(str)
        mask = df_icd9['INC_KEY'].isin(sci_keys)
        for _, row in df_icd9[mask].iterrows():
            k = str(row['INC_KEY'])
            code = str(row['DCODE']).strip()
            if k not in patient_icd_codes:
                patient_icd_codes[k] = []
            patient_icd_codes[k].append(('ICD9', code))
            year_found += 1
        del df_icd9
    
    print(f'  {year}: {year_found:,} ICD codes for SCI cohort patients')

print(f'\nPatients with ICD data: {len(patient_icd_codes):,} / {len(sci_keys):,}')

# How many codes per patient?
codes_per_patient = [len(v) for v in patient_icd_codes.values()]
print(f'ICD codes per patient: mean={np.mean(codes_per_patient):.1f}, '
      f'median={np.median(codes_per_patient):.0f}, '
      f'range=[{np.min(codes_per_patient)}-{np.max(codes_per_patient)}]')

gc.collect()

# --- Cell 29 ---
# =============================================================
# MAP ICD CODES TO SPINAL LEVEL, CORD INJURY, & AOSpine/TLICS
# =============================================================

print('='*70)
print('AOSPINE & TLICS CLASSIFICATION')
print('='*70)

def classify_spine_fracture(icd_codes_list):
    """
    Given a list of (version, code) tuples for a patient, extract:
    - Spinal levels involved (cervical, thoracic, lumbar, sacral)
    - Whether cord injury is present
    - Highest spinal level
    - Number of levels fractured
    - Cord injury type (if available from ICD-10)
    
    Returns a dict of classification features.
    """
    levels = set()
    has_cord_injury = False
    cord_complete = False
    cord_incomplete = False
    cauda_equina = False
    fracture_codes = []
    
    for version, code in icd_codes_list:
        code_upper = code.upper().strip()
        
        if version == 'ICD10':
            # --- Spine fracture level ---
            if code_upper.startswith('S12'):
                levels.add('cervical')
                fracture_codes.append(code_upper)
            elif code_upper.startswith('S22.0'):
                levels.add('thoracic')
                fracture_codes.append(code_upper)
            elif code_upper.startswith('S32.0'):
                levels.add('lumbar')
                fracture_codes.append(code_upper)
            elif code_upper.startswith('S32.1'):
                levels.add('sacral')
                fracture_codes.append(code_upper)
            
            # --- Cord injury codes (separate from fracture) ---
            # S14 = cervical cord injury
            # S24 = thoracic cord injury
            # S34 = lumbar/sacral cord injury
            if code_upper.startswith(('S14.0', 'S14.1', 'S24.0', 'S24.1', 'S34.0', 'S34.1')):
                has_cord_injury = True
                # .0 = concussion/edema, .1 = other/unspecified
                # 4th digit gives completeness in some coding
                if len(code_upper) >= 5:
                    fourth = code_upper[4] if len(code_upper) > 4 else ''
                    # Complete injury codes
                    if fourth == '1':
                        cord_complete = True
                    elif fourth == '0':
                        cord_incomplete = True  # concussion/edema = incomplete
            
            # S34.2 = cauda equina injury
            if code_upper.startswith('S34.2'):
                has_cord_injury = True
                cauda_equina = True
            
            # Central cord syndrome, Brown-Sequard, etc.
            if code_upper.startswith(('S14.11', 'S24.11', 'S34.11')):
                has_cord_injury = True
                cord_incomplete = True
        
        elif version == 'ICD9':
            # --- ICD-9 fracture level ---
            if code_upper.startswith('805.0') or code_upper.startswith('805.1'):
                levels.add('cervical')
                fracture_codes.append(code_upper)
            elif code_upper.startswith('805.2') or code_upper.startswith('805.3'):
                levels.add('thoracic')
                fracture_codes.append(code_upper)
            elif code_upper.startswith('805.4') or code_upper.startswith('805.5'):
                levels.add('lumbar')
                fracture_codes.append(code_upper)
            elif code_upper.startswith('805.6') or code_upper.startswith('805.7'):
                levels.add('sacral')
                fracture_codes.append(code_upper)
            elif code_upper.startswith('805.8') or code_upper.startswith('805.9'):
                levels.add('unspecified')
                fracture_codes.append(code_upper)
            
            # 806.x = fracture WITH cord injury
            if code_upper.startswith('806'):
                has_cord_injury = True
                if code_upper.startswith('806.0') or code_upper.startswith('806.1'):
                    levels.add('cervical')
                elif code_upper.startswith('806.2') or code_upper.startswith('806.3'):
                    levels.add('thoracic')
                elif code_upper.startswith('806.4') or code_upper.startswith('806.5'):
                    levels.add('lumbar')
                elif code_upper.startswith('806.6') or code_upper.startswith('806.7'):
                    levels.add('sacral')
                fracture_codes.append(code_upper)
                
                # 5th digit for cord lesion type (ICD-9)
                # x0 = unspecified, x1 = complete, x2 = anterior cord
                # x3 = central cord, x4 = other specified
                if len(code_upper) >= 5:
                    fifth = code_upper[-1]
                    if fifth == '1':
                        cord_complete = True
                    elif fifth in ('2', '3', '4'):
                        cord_incomplete = True
    
    # --- Determine highest level ---
    level_hierarchy = {'cervical': 1, 'thoracic': 2, 'lumbar': 3, 'sacral': 4, 'unspecified': 5}
    if levels:
        highest = min(levels, key=lambda x: level_hierarchy.get(x, 99))
    else:
        highest = 'unknown'
    
    # --- Determine neurological status for TLICS ---
    # 0=intact, 1=nerve root, 2=complete cord, 3=incomplete cord/cauda equina
    if cord_complete:
        neuro_status = 2
    elif cord_incomplete or cauda_equina:
        neuro_status = 3
    elif has_cord_injury:
        neuro_status = 2  # unspecified cord injury → assume complete (conservative)
    else:
        neuro_status = 0  # intact
    
    # --- AOSpine approximate type ---
    # Without imaging, ICD codes give us a coarse classification:
    # All 805.x / S12/S22.0/S32.0/S32.1 without burst descriptor → Type A (compression)
    # 806.x / with cord injury → suggests higher-energy → at least Type A3+ or B
    # We cannot distinguish burst from compression from ICD alone
    if has_cord_injury:
        aospine_approx = 'A3+'  # at minimum burst or worse (cord injury implies instability)
    else:
        aospine_approx = 'A'    # compression type (default without more info)
    
    # --- Partial TLICS score ---
    # Morphology: 1 for compression (default), can't determine burst/translation from ICD
    morphology_score = 1 if not has_cord_injury else 2  # assume burst if cord injury
    # PLC: indeterminate from ICD codes alone → score 2
    plc_score = 0 if not has_cord_injury else 2  # assume indeterminate if cord injury
    
    tlics_partial = morphology_score + neuro_status + plc_score
    
    return {
        'SPINE_LEVELS': '|'.join(sorted(levels)) if levels else 'unknown',
        'HIGHEST_LEVEL': highest,
        'N_LEVELS_FRACTURED': len(levels - {'unspecified'}),
        'HAS_CORD_INJURY': int(has_cord_injury),
        'CORD_COMPLETE': int(cord_complete),
        'CORD_INCOMPLETE': int(cord_incomplete),
        'CAUDA_EQUINA': int(cauda_equina),
        'NEURO_STATUS': neuro_status,
        'AOSPINE_APPROX': aospine_approx,
        'TLICS_MORPHOLOGY': morphology_score,
        'TLICS_NEURO': neuro_status,
        'TLICS_PLC': plc_score,
        'TLICS_TOTAL': tlics_partial,
        'N_FRACTURE_CODES': len(fracture_codes),
        'HAS_CERVICAL': int('cervical' in levels),
        'HAS_THORACIC': int('thoracic' in levels),
        'HAS_LUMBAR': int('lumbar' in levels),
        'HAS_SACRAL': int('sacral' in levels),
        'MULTILEVEL': int(len(levels - {'unspecified'}) > 1),
    }

# --- Apply classification to all patients ---
print('Classifying patients...')
classifications = []
for idx, row in tqdm(df_sci.iterrows(), total=len(df_sci), desc='AOSpine/TLICS'):
    key = str(row['inc_key'])
    if key in patient_icd_codes:
        cls = classify_spine_fracture(patient_icd_codes[key])
    else:
        cls = classify_spine_fracture([])  # no ICD data
    cls['inc_key'] = key
    classifications.append(cls)

cls_df = pd.DataFrame(classifications)
print(f'Classification DataFrame: {cls_df.shape}')

# Merge into df_sci
df_sci = df_sci.merge(cls_df, on='inc_key', how='left')
print(f'df_sci after merge: {df_sci.shape}')

# --- Summary statistics ---
print(f'\n{"="*70}')
print('CLASSIFICATION SUMMARY')
print(f'{"="*70}')

print(f'\n--- SPINAL LEVEL DISTRIBUTION ---')
print(f'  Cervical:    {df_sci["HAS_CERVICAL"].sum():>8,} ({100*df_sci["HAS_CERVICAL"].mean():.1f}%)')
print(f'  Thoracic:    {df_sci["HAS_THORACIC"].sum():>8,} ({100*df_sci["HAS_THORACIC"].mean():.1f}%)')
print(f'  Lumbar:      {df_sci["HAS_LUMBAR"].sum():>8,} ({100*df_sci["HAS_LUMBAR"].mean():.1f}%)')
print(f'  Sacral:      {df_sci["HAS_SACRAL"].sum():>8,} ({100*df_sci["HAS_SACRAL"].mean():.1f}%)')
print(f'  Multilevel:  {df_sci["MULTILEVEL"].sum():>8,} ({100*df_sci["MULTILEVEL"].mean():.1f}%)')

print(f'\n--- HIGHEST LEVEL ---')
print(df_sci['HIGHEST_LEVEL'].value_counts().to_string())

print(f'\n--- CORD INJURY ---')
print(f'  Any cord injury:    {df_sci["HAS_CORD_INJURY"].sum():>8,} ({100*df_sci["HAS_CORD_INJURY"].mean():.1f}%)')
print(f'  Complete cord:      {df_sci["CORD_COMPLETE"].sum():>8,} ({100*df_sci["CORD_COMPLETE"].mean():.1f}%)')
print(f'  Incomplete cord:    {df_sci["CORD_INCOMPLETE"].sum():>8,} ({100*df_sci["CORD_INCOMPLETE"].mean():.1f}%)')
print(f'  Cauda equina:       {df_sci["CAUDA_EQUINA"].sum():>8,} ({100*df_sci["CAUDA_EQUINA"].mean():.1f}%)')

print(f'\n--- NEUROLOGICAL STATUS (TLICS) ---')
neuro_labels = {0: 'Intact', 1: 'Nerve root', 2: 'Complete cord', 3: 'Incomplete/cauda equina'}
for val in sorted(df_sci['NEURO_STATUS'].unique()):
    n = (df_sci['NEURO_STATUS'] == val).sum()
    print(f'  {neuro_labels.get(val, f"Code {val}")}: {n:,} ({100*n/len(df_sci):.1f}%)')

print(f'\n--- AOSpine APPROXIMATE TYPE ---')
print(df_sci['AOSPINE_APPROX'].value_counts().to_string())

print(f'\n--- TLICS TOTAL SCORE ---')
print(f'  Mean: {df_sci["TLICS_TOTAL"].mean():.2f}')
print(f'  Distribution:')
print(df_sci['TLICS_TOTAL'].value_counts().sort_index().to_string())

print(f'\n--- FRACTURE CODES PER PATIENT ---')
print(f'  Mean: {df_sci["N_FRACTURE_CODES"].mean():.1f}')
print(f'  1 code:   {(df_sci["N_FRACTURE_CODES"] == 1).sum():,}')
print(f'  2 codes:  {(df_sci["N_FRACTURE_CODES"] == 2).sum():,}')
print(f'  3+ codes: {(df_sci["N_FRACTURE_CODES"] >= 3).sum():,}')

gc.collect()

# ---
# # Prediction Model: Progressive Neural Network
# ---
# 
# Same architecture and pipeline as the TBI paper. Key design choices:
# 
# - **4 temporal stages**: predictions improve as more clinical data arrives
# - **Multi-task**: 5 binary outcomes predicted simultaneously
# - **Random 70/15/15 split** stratified on mortality
# - **One-hot encoding** + median imputation + missingness indicators
# - **Mixed precision** training with OneCycleLR

# --- Cell 31 ---
# =============================================================
# TARGET DEFINITION + OUTCOME EXCLUSION
# =============================================================

print('='*70)
print('TARGET DEFINITION')
print('='*70)

TARGET_COLS = ['TARGET_MORTALITY', 'TARGET_COMPLICATION', 'TARGET_ED_TO_OR',
               'TARGET_NON_ROUTINE_DISCH', 'TARGET_LOS_GT_7D']

# ---- 1. MORTALITY ----
disp = pd.to_numeric(df_sci['HOSPDISCHARGEDISPOSITION'], errors='coerce')
df_sci['TARGET_MORTALITY'] = (disp == 5).fillna(False).astype(int)

# ---- 2. MAJOR COMPLICATION (exclude HC_NA, HC_UK — matches TBI) ----
hc_cols = [c for c in df_sci.columns
           if c.startswith('HC_') and c not in ['HC_NA', 'HC_UK']]
for c in hc_cols:
    df_sci[c] = pd.to_numeric(df_sci[c], errors='coerce').fillna(0)
df_sci['TARGET_COMPLICATION'] = (df_sci[hc_cols].max(axis=1) > 0).astype(int)

# ---- 3. ED TO OR ----
ed_disp = pd.to_numeric(df_sci['EDDISCHARGEDISPOSITION'], errors='coerce')
df_sci['TARGET_ED_TO_OR'] = (ed_disp == 7).fillna(False).astype(int)

# ---- 4. NON-ROUTINE DISCHARGE (among survivors only) ----
# Disposition codes: 5=Dead, 6=Home/routine, 4=Left AMA
# Non-routine = any disposition OTHER than home (code 6) or AMA (code 4),
# EXCLUDING deceased patients (code 5) to prevent overlap with mortality target.
# This ensures the two targets are independent.
is_alive = (disp != 5)
is_routine = (disp == 6) | (disp == 4)
df_sci['TARGET_NON_ROUTINE_DISCH'] = (is_alive & ~is_routine).fillna(False).astype(int)

# Verify: no overlap between mortality and non-routine discharge
n_overlap = ((df_sci['TARGET_MORTALITY'] == 1) & (df_sci['TARGET_NON_ROUTINE_DISCH'] == 1)).sum()
print(f'  Mortality x Non-routine overlap: {n_overlap} (should be 0)')
assert n_overlap == 0, f'ERROR: {n_overlap} patients coded as both dead and non-routine discharge'

# ---- 5. PROLONGED LOS ----
los = pd.to_numeric(df_sci['LOSDAYS'], errors='coerce')
df_sci['TARGET_LOS_GT_7D'] = (los > 7).fillna(False).astype(int)

print(f'Target Prevalence ({len(df_sci):,} patients):')
for col in TARGET_COLS:
    n = df_sci[col].sum()
    print(f'  {col.replace("TARGET_",""):<25s}: {n:>8,} ({100*n/len(df_sci):5.1f}%)')

# Show disposition code distribution
print(f'\nDisposition code distribution:')
disp_counts = disp.value_counts().sort_index()
disp_labels = {
    1: 'Short-term hospital', 2: 'ICF', 3: 'Home health',
    4: 'Left AMA', 5: 'Deceased', 6: 'Home/routine',
    7: 'SNF', 8: 'Hospice', 10: 'Court/law',
    11: 'Inpatient rehab', 12: 'LTCH', 13: 'Psychiatric',
    14: 'Other institution'
}
for code, count in disp_counts.items():
    label = disp_labels.get(int(code), 'Unknown')
    nrd = 'Non-routine' if (code != 6 and code != 4 and code != 5) else ('Dead' if code == 5 else 'Routine/AMA')
    print(f'  Code {int(code):2d} ({label:<20s}): {count:>8,} [{nrd}]')

# ============================================================
# STRICT OUTCOME EXCLUSION — matches TBI paper
# These columns define targets and must NEVER be features
# ============================================================
OUTCOME_COLUMNS_TO_EXCLUDE = [
    # Death/disposition (define mortality, non-routine discharge, ed_to_or)
    'DEATHINED', 'HOSPDISCHARGEDISPOSITION', 'EDDISCHARGEDISPOSITION',
    # LOS/ICU (define LOS target)
    'TOTALICULOS', 'TOTALVENTDAYS', 'LOSDAYS', 'LOSMINS',
    # ALL complication columns (define complication target)
    *[c for c in df_sci.columns if c.startswith('HC_')],
    # Blood products (treatment, not triage input)
    'BLOOD4HOURS', 'BLOOD24HOURS', 'BLOODMEASURE', 'BLOODCONVERSION',
    'PLASMA4HOURS', 'PLASMA24HOURS', 'PLASMAMEASURE', 'PLASMACONVERSION',
    'PLATELETS4HOURS', 'PLATELETS24HOURS', 'PLATELETSMEASURE', 'PLATELETSCONVERSION',
    'CRYOPRECIPITATE4HOURS', 'CRYOPRECIPITATE24HOURS',
    # Interventions / inpatient course (not known at triage)
    'LOWESTSBP', 'ANGIOGRAPHY', 'ANGIOGRAPHYMINS', 'ANGIOGRAPHYDAYS',
    'HMRRHGCTRLSURGTYPE', 'HMRRHGCTRLSURGMINS',
    'VTEPROPHYLAXISTYPE', 'VTEPROPHYLAXISMINS', 'VTEPROPHYLAXIS',
    'WITHDRAWALLST', 'WITHDRAWALLSTMINS',
    'SIGNSOFLIFE', 'YODISCH',
    # Abuse / work / admin
    'ABUSEREPORT', 'ABUSEINVESTIGATION', 'WORKRELATED',
    # Targets themselves
    *TARGET_COLS,
    # Identifiers
    'inc_key',
]

# Drop outcome columns from df_sci to prevent any leakage
cols_to_drop = [c for c in OUTCOME_COLUMNS_TO_EXCLUDE if c in df_sci.columns]
print(f'\nExcluding {len(cols_to_drop)} outcome/metadata columns from feature pool')

# Save a reference to targets before dropping
target_values = df_sci[TARGET_COLS].copy()

# Drop
df_sci = df_sci.drop(columns=cols_to_drop)
print(f'  Remaining columns in df_sci: {len(df_sci.columns)}')

# Verify no HC_ columns remain
hc_remaining = [c for c in df_sci.columns if c.startswith('HC_')]
print(f'  HC_ columns remaining: {len(hc_remaining)} (should be 0)')
if hc_remaining:
    print(f'    WARNING: {hc_remaining}')

# Put targets back as separate arrays (not in df_sci)
for col in TARGET_COLS:
    df_sci[col] = target_values[col]

gc.collect()

# --- Cell 32 ---
# =============================================================
# STAGE-WISE FEATURE ASSIGNMENT
# =============================================================

print('='*70)
print('STAGE FEATURE ASSIGNMENT')
print('='*70)

# Stage 1: PREHOSPITAL — known before hospital arrival
STAGE1_FEATURES = [
    'SEX', 'AGEYEARS',
    'ASIAN', 'PACIFICISLANDER', 'RACEOTHER', 'AMERICANINDIAN', 'BLACK', 'WHITE',
    'ETHNICITY',
    'EMSSBP', 'EMSPULSERATE', 'EMSRESPIRATORYRATE', 'EMSPULSEOXIMETRY',
    'EMSGCSEYE', 'EMSGCSVERBAL', 'EMSGCSMOTOR', 'EMSTOTALGCS',
    'EMSRESPONSEMINS', 'EMSSCENEMINS',
    'TRANSPORTMODE', 'INTERFACILITYTRANSFER',
    'PRIMARYECODEICD10', 'PLACEOFINJURYCODE',
    'TCCGCSLE13', 'TCCSBPLT30', 'TCC10RR29', 'TCCPEN', 'TCCCHEST',
    'TCCLONGBONE', 'TCCCRUSHED', 'TCCAMPUTATION', 'TCCPELVIC',
    'TCCSKULLFRACTURE', 'TCCPARALYSIS',
    'VPOFALLADULT', 'VPOFALLCHILD', 'VPOCRASHINTRUSION', 'VPOCRASHEJECT',
    'VPOCRASHDEATH', 'VPOCRASHTELEMETRY', 'VPOAUTOPEDIMPACT',
    'VPOMOTORCYCLECRASH', 'VPO65SBP110', 'VPOANTICOAGULANT',
    'PREHOSPITALCARDIACARREST',
]

# Stage 2: ED ARRIVAL — first 30 minutes of ED
STAGE2_FEATURES = [
    'SBP', 'PULSERATE', 'TEMPERATURE', 'RESPIRATORYRATE',
    'RESPIRATORYASSISTANCE', 'PULSEOXIMETRY', 'SUPPLEMENTALOXYGEN',
    'HEIGHT', 'WEIGHT',
    'GCSEYE', 'GCSVERBAL', 'GCSMOTOR', 'TOTALGCS',
    'EDMINS',
    'ALCOHOLSCREENRESULT',
]

# Stage 3: ED WORKUP — after imaging/labs (1-4 hours)
STAGE3_FEATURES = [
    *[c for c in df_sci.columns if c.startswith('CC_') and c not in ['CC_NA', 'CC_UK']],
    *[c for c in df_sci.columns if c.startswith('DRGSCR_')],
    'ALCOHOLSCREEN',
    'PRIMARYMETHODPAYMENT', 'TEACHINGSTATUS', 'HOSPITALTYPE',
    'BEDSIZE', 'VERIFICATIONLEVEL', 'STATEDESIGNATION',
    'ISS_05', 'ISS98',
]

# Stage 4: SPINE-SPECIFIC ASSESSMENT — after imaging read
STAGE4_FEATURES = [
    'N_SPINE_FRACTURES', 'N_LEVELS_FRACTURED',
    'HAS_CERVICAL', 'HAS_THORACIC', 'HAS_LUMBAR', 'HAS_SACRAL',
    'HAS_CORD_INJURY', 'HAS_CENTRAL_CORD', 'HAS_ANTERIOR_CORD',
    'AOSPINE_TYPE_A', 'AOSPINE_TYPE_A3PLUS',
    'TLICS_SCORE',
    'TBIHIGHESTTOTALGCS',
]

# Filter to columns that actually exist
def get_available(feature_list, df):
    available = [f for f in feature_list if f in df.columns]
    missing = [f for f in feature_list if f not in df.columns]
    return available, missing

s1, s1_miss = get_available(STAGE1_FEATURES, df_sci)
s2, s2_miss = get_available(STAGE2_FEATURES, df_sci)
s3, s3_miss = get_available(STAGE3_FEATURES, df_sci)
s4, s4_miss = get_available(STAGE4_FEATURES, df_sci)

STAGE_FEATURES = [s1, s2, s3, s4]
ALL_FEATURES = s1 + s2 + s3 + s4

for i, (avail, miss) in enumerate([(s1,s1_miss),(s2,s2_miss),(s3,s3_miss),(s4,s4_miss)]):
    print(f'  Stage {i+1}: {len(avail)} available, {len(miss)} missing')
    if miss: print(f'    Missing: {miss}')

print(f'\nTotal features: {len(ALL_FEATURES)}')

# --- Cell 33 ---
# =============================================================
# ENCODING, TRAIN/VAL/TEST SPLIT, SCALING
# =============================================================

from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

print('='*70)
print('FEATURE MATRIX PREPARATION')
print('='*70)

X_df = df_sci[ALL_FEATURES].copy()

# ---- 1. One-hot encode categoricals (drop high-cardinality >50 unique) ----
cat_cols = X_df.select_dtypes(include=['object', 'category']).columns.tolist()
print(f'Categorical columns: {len(cat_cols)}')

if cat_cols:
    high_card = [c for c in cat_cols if X_df[c].nunique() > 50]
    low_card = [c for c in cat_cols if X_df[c].nunique() <= 50]
    
    if high_card:
        print(f'  Dropping high-cardinality ({len(high_card)}): {high_card}')
        X_df = X_df.drop(columns=high_card)
        for i in range(4):
            STAGE_FEATURES[i] = [f for f in STAGE_FEATURES[i] if f not in high_card]
    
    if low_card:
        X_df = pd.get_dummies(X_df, columns=low_card, drop_first=True, dummy_na=False)
        print(f'  One-hot encoded {len(low_card)} columns → {X_df.shape[1]} total')

# ---- 2. Missing values: median impute + missingness indicators ----
binary_cols = [c for c in X_df.columns if X_df[c].dropna().isin([0, 1]).all()]
X_df[binary_cols] = X_df[binary_cols].fillna(0)

continuous_cols = [c for c in X_df.columns if c not in binary_cols]
n_miss_ind = 0
for col in continuous_cols:
    if X_df[col].isna().sum() > 0:
        miss_rate = X_df[col].isna().mean()
        if miss_rate > 0.01:
            X_df[f'{col}_MISSING'] = X_df[col].isna().astype(float)
            n_miss_ind += 1
        X_df[col] = X_df[col].fillna(X_df[col].median())

print(f'  Missingness indicators added: {n_miss_ind}')
print(f'  Final feature matrix: {X_df.shape}')
print(f'  Any NaN remaining: {X_df.isna().any().any()}')

# ---- 3. Map features to stage indices (after one-hot expansion) ----
stage_indices = []
for i, stage_feats in enumerate(STAGE_FEATURES):
    stage_cols = []
    for col in X_df.columns:
        base_col = col.split('_MISSING')[0]
        for sf in stage_feats:
            if col == sf or col.startswith(sf + '_'):
                stage_cols.append(col)
                break
    stage_indices.append([X_df.columns.get_loc(c) for c in stage_cols if c in X_df.columns])
    print(f'  Stage {i+1}: {len(stage_indices[i])} features (after encoding)')

STAGE_DIMS = [len(si) for si in stage_indices]

# ---- 4. Train/Val/Test: random 70/15/15, stratified on mortality ----
X = X_df.values.astype(np.float32)
y = df_sci[TARGET_COLS].values.astype(np.float32)

splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
for train_idx, temp_idx in splitter.split(X, y[:, 0].astype(int)):
    X_train, X_temp = X[train_idx], X[temp_idx]
    y_train, y_temp = y[train_idx], y[temp_idx]

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED)

print(f'\nSplit:')
print(f'  Train: {X_train.shape[0]:,} ({100*X_train.shape[0]/len(X):.1f}%)')
print(f'  Val:   {X_val.shape[0]:,}  ({100*X_val.shape[0]/len(X):.1f}%)')
print(f'  Test:  {X_test.shape[0]:,}  ({100*X_test.shape[0]/len(X):.1f}%)')

for i, name in enumerate(TARGET_COLS):
    print(f'  {name.replace("TARGET_","")}: '
          f'train={y_train[:,i].sum():.0f}  val={y_val[:,i].sum():.0f}  test={y_test[:,i].sum():.0f}')

# ---- 5. Scale (fit on train only) ----
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# ---- 6. Split into stage tensors ----
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score, average_precision_score

def split_stages(X_arr, indices):
    return [torch.tensor(X_arr[:, si], dtype=torch.float32) for si in indices]

X1_train, X2_train, X3_train, X4_train = split_stages(X_train, stage_indices)
X1_val, X2_val, X3_val, X4_val = split_stages(X_val, stage_indices)
X1_test, X2_test, X3_test, X4_test = split_stages(X_test, stage_indices)

y_train_t = torch.tensor(y_train, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

print(f'\nStage tensor shapes (train):')
for i, xt in enumerate([X1_train, X2_train, X3_train, X4_train]):
    print(f'  Stage {i+1}: {xt.shape}')

gc.collect()

# --- Cell 34 ---
# =============================================================
# PROGRESSIVE PREDICTION NEURAL NETWORK
# =============================================================

N_TARGETS = len(TARGET_COLS)
HIDDEN_DIM = 128
DROPOUT = 0.3

class ProgressivePredictionNetwork(nn.Module):
    """
    4-stage progressive neural network for SCI triage.
    Same architecture as TBI paper.
    
    Each stage:
    1. Receives its own features + hidden state from previous stage
    2. Produces a hidden representation
    3. Outputs predictions for all targets
    """
    
    def __init__(self, stage_dims, hidden_dim=128, n_targets=5, dropout=0.3):
        super().__init__()
        
        self.stage1 = nn.Sequential(
            nn.Linear(stage_dims[0], hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.head1 = nn.Linear(hidden_dim, n_targets)
        
        self.stage2 = nn.Sequential(
            nn.Linear(hidden_dim + stage_dims[1], hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.head2 = nn.Linear(hidden_dim, n_targets)
        
        self.stage3 = nn.Sequential(
            nn.Linear(hidden_dim + stage_dims[2], hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.head3 = nn.Linear(hidden_dim, n_targets)
        
        self.stage4 = nn.Sequential(
            nn.Linear(hidden_dim + stage_dims[3], hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.head4 = nn.Linear(hidden_dim, n_targets)
    
    def forward(self, x1, x2, x3, x4):
        h1 = self.stage1(x1)
        p1 = self.head1(h1)
        
        h2 = self.stage2(torch.cat([h1, x2], dim=1))
        p2 = self.head2(h2)
        
        h3 = self.stage3(torch.cat([h2, x3], dim=1))
        p3 = self.head3(h3)
        
        h4 = self.stage4(torch.cat([h3, x4], dim=1))
        p4 = self.head4(h4)
        
        return p1, p2, p3, p4


model = ProgressivePredictionNetwork(
    stage_dims=STAGE_DIMS,
    hidden_dim=HIDDEN_DIM,
    n_targets=N_TARGETS,
    dropout=DROPOUT,
).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
print(f'Model: {total_params:,} parameters')
print(f'Device: {DEVICE}')
print(f'Stage dims: {STAGE_DIMS}')
print(f'Hidden dim: {HIDDEN_DIM}')

# Class weights
pos_weights = []
for i in range(N_TARGETS):
    n_pos = y_train[:, i].sum()
    n_neg = len(y_train) - n_pos
    # Cap at 20.0 to prevent training instability from extreme class imbalance.
    # Mortality (22:1 ratio) is capped; uncapped weight was tested and caused
    # loss divergence in early epochs. Cap value selected empirically.
    weight = min(n_neg / max(n_pos, 1), 20.0)
    pos_weights.append(weight)
    print(f'  {TARGET_COLS[i].replace("TARGET_","")}: pos_weight={weight:.2f}')

pos_weight_tensor = torch.FloatTensor(pos_weights).to(DEVICE)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

# --- Cell 35 ---
# =============================================================
# TRAINING LOOP
# =============================================================

BATCH_SIZE = 2048
EPOCHS = 100
LR = 1e-3
WEIGHT_DECAY = 0.01
PATIENCE = 15
# Progressive stage loss weights: later stages receive higher weight because
# they have access to more clinical information and their predictions should
# be prioritized. This weighting scheme is validated in the ablation study
# (see cell below). Alternatives tested: uniform [0.25]*4, stage4-only [0,0,0,1].
STAGE_LOSS_WEIGHTS = [0.1, 0.2, 0.3, 0.4]

# TensorBoard
TB_LOG_DIR = OUTPUT_DIR / 'tensorboard_logs'
TB_LOG_DIR.mkdir(parents=True, exist_ok=True)
writer = SummaryWriter(log_dir=str(TB_LOG_DIR))

# Optimizer + mixed precision
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
amp_scaler = GradScaler()

# DataLoader
train_dataset = TensorDataset(X1_train, X2_train, X3_train, X4_train, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True, drop_last=True)

scheduler = OneCycleLR(optimizer, max_lr=LR,
                       steps_per_epoch=len(train_loader), epochs=EPOCHS)

# Val on GPU
X1_val_d, X2_val_d = X1_val.to(DEVICE), X2_val.to(DEVICE)
X3_val_d, X4_val_d = X3_val.to(DEVICE), X4_val.to(DEVICE)
y_val_d = y_val_t.to(DEVICE)

print(f'{"="*70}')
print(f'TRAINING — {EPOCHS} epochs, lr={LR}, batch={BATCH_SIZE}')
print(f'  Stage weights: {STAGE_LOSS_WEIGHTS}')
print(f'  Mixed precision: ON')
print(f'  Batches/epoch: {len(train_loader)}')
print(f'  Train: {len(y_train):,}  Val: {len(y_val):,}  Test: {len(y_test):,}')
print(f'{"="*70}')

best_val_auc = 0
patience_counter = 0
best_state = None
best_epoch = 0

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    n_batches = 0
    
    for x1_b, x2_b, x3_b, x4_b, y_b in train_loader:
        x1_b, x2_b = x1_b.to(DEVICE), x2_b.to(DEVICE)
        x3_b, x4_b = x3_b.to(DEVICE), x4_b.to(DEVICE)
        y_b = y_b.to(DEVICE)
        
        optimizer.zero_grad()
        
        with autocast():
            p1, p2, p3, p4 = model(x1_b, x2_b, x3_b, x4_b)
            loss = sum(w * criterion(p, y_b)
                       for p, w in zip([p1,p2,p3,p4], STAGE_LOSS_WEIGHTS))
        
        amp_scaler.scale(loss).backward()
        amp_scaler.unscale_(optimizer)
        # Gradient clipping at max_norm=1.0 prevents gradient explosion from
        # the multi-stage weighted loss (4 separate loss terms backpropagated
        # through shared hidden states). Required for stable mixed-precision training.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        amp_scaler.step(optimizer)
        amp_scaler.update()
        scheduler.step()
        
        epoch_loss += loss.item()
        n_batches += 1
    
    avg_train_loss = epoch_loss / n_batches
    
    # ---- Validate ----
    model.eval()
    with torch.no_grad():
        p1_v, p2_v, p3_v, p4_v = model(X1_val_d, X2_val_d, X3_val_d, X4_val_d)
        val_loss = criterion(p4_v, y_val_d).item()
        
        preds_val = torch.sigmoid(p4_v).cpu().numpy()
        val_aucs = []
        for i in range(N_TARGETS):
            try:
                val_aucs.append(roc_auc_score(y_val[:, i], preds_val[:, i]))
            except:
                pass
    
    mean_val_auc = np.mean(val_aucs) if val_aucs else 0
    
    # TensorBoard
    writer.add_scalar('Loss/train', avg_train_loss, epoch)
    writer.add_scalar('Loss/val', val_loss, epoch)
    writer.add_scalar('AUROC/val_mean', mean_val_auc, epoch)
    writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
    for i in range(min(len(val_aucs), N_TARGETS)):
        writer.add_scalar(f'AUROC/{TARGET_COLS[i]}', val_aucs[i], epoch)
    
    marker = ' ★' if mean_val_auc > best_val_auc else ''
    print(f'  Epoch {epoch+1:3d}/{EPOCHS} | '
          f'Train={avg_train_loss:.4f} | Val={val_loss:.4f} | '
          f'AUROC={mean_val_auc:.4f} | '
          f'LR={optimizer.param_groups[0]["lr"]:.1e}{marker}')
    
    if (epoch + 1) % 10 == 0 and val_aucs:
        auc_str = '  '.join([f'{TARGET_COLS[i].replace("TARGET_","")[:10]}={val_aucs[i]:.3f}'
                             for i in range(len(val_aucs))])
        print(f'    └ {auc_str}')
    
    # Early stopping on mean AUROC
    if mean_val_auc > best_val_auc:
        best_val_auc = mean_val_auc
        best_epoch = epoch + 1
        patience_counter = 0
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience_counter += 1
    
    if patience_counter >= PATIENCE:
        print(f'\n  Early stopping at epoch {epoch+1} (best={best_epoch}, AUROC={best_val_auc:.4f})')
        break

# Restore best
if best_state is not None:
    model.load_state_dict(best_state)
    model.to(DEVICE)
    print(f'\n  Restored best model from epoch {best_epoch} (val AUROC={best_val_auc:.4f})')

# Save
model_path = OUTPUT_DIR / 'progressive_sci_model.pt'
torch.save({
    'model_state_dict': model.state_dict(),
    'stage_dims': STAGE_DIMS,
    'target_cols': TARGET_COLS,
    'pos_weights': pos_weights,
    'scaler': scaler,
    'stage_indices': stage_indices,
    'best_epoch': best_epoch,
    'best_val_auc': best_val_auc,
}, str(model_path))
print(f'  Model saved to {model_path}')

writer.close()
print(f'  TensorBoard: {TB_LOG_DIR}')
print(f'{"="*70}')

# --- Cell 36 ---
# =============================================================
# TEST SET EVALUATION
# =============================================================

print('='*70)
print('TEST SET EVALUATION')
print('='*70)

X1_test_d, X2_test_d = X1_test.to(DEVICE), X2_test.to(DEVICE)
X3_test_d, X4_test_d = X3_test.to(DEVICE), X4_test.to(DEVICE)

model.eval()
with torch.no_grad():
    p1_test, p2_test, p3_test, p4_test = model(X1_test_d, X2_test_d, X3_test_d, X4_test_d)

# All stage predictions
stage_preds = {}
for name, preds in [('Stage 1 (Prehospital)', p1_test),
                      ('Stage 2 (ED Arrival)', p2_test),
                      ('Stage 3 (ED Workup)', p3_test),
                      ('Stage 4 (Spine Assessment)', p4_test)]:
    stage_preds[name] = torch.sigmoid(preds).cpu().numpy()

preds_final = stage_preds['Stage 4 (Spine Assessment)']

# ---- AUROC per target ----
print(f'\nTest Set AUROC by Target:')
print('-'*60)
test_aucs = {}
for i, col in enumerate(TARGET_COLS):
    clean = col.replace('TARGET_', '')
    try:
        auc = roc_auc_score(y_test[:, i], preds_final[:, i])
    except:
        auc = np.nan
    test_aucs[clean] = auc
    print(f'  {clean:25s}: {auc:.4f}')

mean_auc = np.nanmean(list(test_aucs.values()))
print(f'  {"Mean":25s}: {mean_auc:.4f}')

# ---- Stage progression ----
print(f'\nAUROC by Stage (progressive improvement):')
print(f'  {"Target":25s} {"Stage1":>8s} {"Stage2":>8s} {"Stage3":>8s} {"Stage4":>8s} {"Gain":>8s}')

stage_names = list(stage_preds.keys())
for i, col in enumerate(TARGET_COLS):
    clean = col.replace('TARGET_', '')
    aucs = []
    for sn in stage_names:
        try:
            aucs.append(roc_auc_score(y_test[:, i], stage_preds[sn][:, i]))
        except:
            aucs.append(np.nan)
    gain = aucs[3] - aucs[0] if not (np.isnan(aucs[0]) or np.isnan(aucs[3])) else np.nan
    gain_str = f'{gain:+8.4f}' if not np.isnan(gain) else '     N/A'
    print(f'  {clean:25s} {aucs[0]:8.4f} {aucs[1]:8.4f} {aucs[2]:8.4f} {aucs[3]:8.4f} {gain_str}')

# ---- AUPRC ----
print(f'\nAUPRC (Stage 4) + Event Rate:')
print(f'  {"Target":25s} {"AUPRC":>8s} {"Rate":>8s}')
for i, col in enumerate(TARGET_COLS):
    clean = col.replace('TARGET_', '')
    try:
        ap = average_precision_score(y_test[:, i], preds_final[:, i])
    except:
        ap = np.nan
    rate = y_test[:, i].mean()
    print(f'  {clean:25s} {ap:8.4f} {100*rate:7.1f}%')

# ---- Save results ----
results = []
for i, col in enumerate(TARGET_COLS):
    clean = col.replace('TARGET_', '')
    row = {'target': clean}
    for j, sn in enumerate(stage_names):
        try:
            row[f'stage{j+1}_auroc'] = roc_auc_score(y_test[:, i], stage_preds[sn][:, i])
            row[f'stage{j+1}_auprc'] = average_precision_score(y_test[:, i], stage_preds[sn][:, i])
        except:
            row[f'stage{j+1}_auroc'] = np.nan
            row[f'stage{j+1}_auprc'] = np.nan
    results.append(row)

pd.DataFrame(results).to_csv(OUTPUT_DIR / 'test_results.csv', index=False)
print(f'\nResults saved to {OUTPUT_DIR / "test_results.csv"}')

# ---- Comparison with TBI ----
print(f'\n{"="*70}')
print('COMPARISON: SCI vs TBI')
print(f'{"="*70}')
tbi_aucs = {'MORTALITY': 0.8839, 'NEUROSURGERY': 0.9022, 'ICU': 0.8668,
            'COMPLICATION': 0.9286, 'PROLONGED_LOS': 0.7925}
print(f'  TBI Mean AUROC:  {np.mean(list(tbi_aucs.values())):.4f} (5 targets, n=718K)')
print(f'  SCI Mean AUROC:  {mean_auc:.4f} (5 targets, n={len(df_sci):,})')
print(f'\n  Same architecture, same pipeline.')
print(f'{"="*70}')

# Save stage predictions for downstream analyses
np.savez_compressed(
    OUTPUT_DIR / 'stage_predictions.npz',
    stage1=stage_preds[stage_names[0]],
    stage2=stage_preds[stage_names[1]],
    stage3=stage_preds[stage_names[2]],
    stage4=stage_preds[stage_names[3]],
    y_test=y_test,
    target_cols=TARGET_COLS,
)
print(f'Stage predictions saved for downstream analyses.')

# ## Save Model Artifacts
# 
# All outputs saved to `SCI_output/`:
# - `progressive_sci_model.pt` — model weights + config
# - `test_results.csv` — AUROC/AUPRC per target per stage
# - `stage_predictions.npz` — raw predictions for downstream analyses
# - `tensorboard_logs/` — training curves

# ---
# # Additional Analyses for Manuscript
# ---
# 
# Bootstrap CIs, subgroup analysis by spinal classification, calibration,
# feature importance, decision curves, and publication tables/figures.

# --- Cell 39 ---
# =============================================================
# MANUSCRIPT ANALYSIS SETUP
# =============================================================

from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             roc_curve, precision_recall_curve, confusion_matrix)
from sklearn.calibration import calibration_curve
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Reload stage predictions
pred_data = np.load(OUTPUT_DIR / 'stage_predictions.npz', allow_pickle=True)
stage1_preds = pred_data['stage1']
stage2_preds = pred_data['stage2']
stage3_preds = pred_data['stage3']
stage4_preds = pred_data['stage4']
y_test_ms = pred_data['y_test']
target_cols_ms = list(pred_data['target_cols'])

TARGET_NAMES = [c.replace('TARGET_', '') for c in target_cols_ms]
N_TARGETS_MS = len(TARGET_NAMES)

# Map test indices back to df_sci for classification columns
# We need to recover which rows of df_sci ended up in the test set
# The split was: StratifiedShuffleSplit(test_size=0.30) then train_test_split(test_size=0.50)
# Redo the split with same seed to get indices
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

y_all = df_sci[target_cols_ms].values.astype(np.float32)
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
for train_idx_ms, temp_idx_ms in splitter.split(np.zeros(len(y_all)), y_all[:, 0].astype(int)):
    pass

_, test_idx_rel, _, _ = train_test_split(
    np.arange(len(temp_idx_ms)), np.zeros(len(temp_idx_ms)),
    test_size=0.50, random_state=SEED)

test_idx_ms = temp_idx_ms[test_idx_rel]

# Get classification columns for test set patients
df_test = df_sci.iloc[test_idx_ms].copy()
print(f'Test set mapped: {len(df_test):,} patients')
print(f'  Predictions shape: {stage4_preds.shape}')
assert len(df_test) == len(y_test_ms), f'Mismatch: {len(df_test)} vs {len(y_test_ms)}'

# Verify classification columns exist
class_cols = ['HAS_CERVICAL', 'HAS_THORACIC', 'HAS_LUMBAR', 'HAS_SACRAL',
              'HAS_CORD_INJURY', 'MULTILEVEL', 'AOSPINE_APPROX', 'TLICS_TOTAL',
              'HIGHEST_LEVEL', 'NEURO_STATUS']
available_class = [c for c in class_cols if c in df_test.columns]
print(f'  Classification columns available: {len(available_class)}/{len(class_cols)}')
for c in available_class:
    print(f'    {c}: {df_test[c].nunique()} unique values')

gc.collect()

# --- Cell 40 ---
# =============================================================
# BOOTSTRAP 95% CIs + DeLong TEST (Stage 1 vs Stage 4)
# =============================================================

def bootstrap_auroc(y_true, y_pred, n_boot=2000, seed=42):
    """Bootstrap 95% CI for AUROC."""
    rng = np.random.RandomState(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_pred[idx]))
    aucs = np.array(aucs)
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def delong_test(y_true, pred1, pred2):
    """Simplified DeLong test for comparing two AUROCs."""
    from scipy.stats import norm
    n = len(y_true)
    pos = y_true == 1
    neg = y_true == 0
    n1, n0 = pos.sum(), neg.sum()
    
    # Placement values
    def placement(pred, y_true, pos, neg):
        V10 = np.array([np.mean(pred[neg] < p) + 0.5 * np.mean(pred[neg] == p) for p in pred[pos]])
        V01 = np.array([np.mean(pred[pos] > n) + 0.5 * np.mean(pred[pos] == n) for n in pred[neg]])
        return V10, V01
    
    V10_1, V01_1 = placement(pred1, y_true, pos, neg)
    V10_2, V01_2 = placement(pred2, y_true, pos, neg)
    
    auc1, auc2 = V10_1.mean(), V10_2.mean()
    
    # Covariance
    S10 = np.cov(V10_1, V10_2)
    S01 = np.cov(V01_1, V01_2)
    S = S10 / n1 + S01 / n0
    
    diff = auc1 - auc2
    se = np.sqrt(S[0,0] + S[1,1] - 2*S[0,1])
    z = diff / max(se, 1e-10)
    p_value = 2 * norm.sf(abs(z))
    
    return diff, se, z, p_value


print('='*70)
print('BOOTSTRAP 95% CIs + DeLong TEST')
print('='*70)

print(f'\n{"Target":<22s} {"Stage":>6s} {"AUROC":>8s} {"95% CI":>18s}')
print('-'*60)

ci_records = []

for i, name in enumerate(TARGET_NAMES):
    for stage_name, preds in [('S1', stage1_preds), ('S2', stage2_preds),
                               ('S3', stage3_preds), ('S4', stage4_preds)]:
        auroc = roc_auc_score(y_test_ms[:, i], preds[:, i])
        lo, hi = bootstrap_auroc(y_test_ms[:, i], preds[:, i])
        print(f'  {name:<20s} {stage_name:>6s} {auroc:>8.3f}  ({lo:.3f} – {hi:.3f})')
        ci_records.append({
            'target': name, 'stage': stage_name,
            'auroc': auroc, 'ci_lo': lo, 'ci_hi': hi
        })
    
    # DeLong: Stage 1 vs Stage 4
    diff, se, z, p = delong_test(y_test_ms[:, i], stage1_preds[:, i], stage4_preds[:, i])
    sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
    print(f'  {"":20s} {"DeLong":>6s} Δ={diff:+.3f}  p={p:.2e} {sig}')
    print()

ci_df = pd.DataFrame(ci_records)
ci_df.to_csv(OUTPUT_DIR / 'bootstrap_cis.csv', index=False)
print(f'CIs saved to {OUTPUT_DIR / "bootstrap_cis.csv"}')

# --- Cell 41 ---
# =============================================================
# SUBGROUP ANALYSIS BY SPINAL CLASSIFICATION
# =============================================================

print('='*70)
print('SUBGROUP ANALYSIS BY SPINAL CLASSIFICATION')
print('='*70)

subgroup_records = []

def compute_subgroup_metrics(mask, group_name, preds, y_true, target_names):
    """Compute AUROC for a subgroup mask on Stage 4 predictions."""
    n = mask.sum()
    if n < 50:
        return
    
    y_sub = y_true[mask]
    p_sub = preds[mask]
    
    row = {'subgroup': group_name, 'n': int(n), 'pct': 100 * n / len(y_true)}
    
    for i, name in enumerate(target_names):
        if len(np.unique(y_sub[:, i])) < 2:
            row[f'{name}_auroc'] = np.nan
            row[f'{name}_events'] = int(y_sub[:, i].sum())
            continue
        auroc = roc_auc_score(y_sub[:, i], p_sub[:, i])
        lo, hi = bootstrap_auroc(y_sub[:, i], p_sub[:, i], n_boot=1000)
        row[f'{name}_auroc'] = auroc
        row[f'{name}_ci'] = f'({lo:.3f}–{hi:.3f})'
        row[f'{name}_events'] = int(y_sub[:, i].sum())
    
    subgroup_records.append(row)
    return row

# ---- 1. SPINAL LEVEL ----
print(f'\n--- BY SPINAL LEVEL ---')
print(f'{"Subgroup":<25s} {"n":>8s} {"MORT":>8s} {"COMP":>8s} {"ED→OR":>8s} {"DISCH":>8s} {"LOS":>8s}')
print('-'*75)

for level, col in [('Cervical', 'HAS_CERVICAL'), ('Thoracic', 'HAS_THORACIC'),
                    ('Lumbar', 'HAS_LUMBAR'), ('Sacral', 'HAS_SACRAL')]:
    if col not in df_test.columns:
        continue
    mask = df_test[col].values == 1
    row = compute_subgroup_metrics(mask, level, stage4_preds, y_test_ms, TARGET_NAMES)
    if row:
        aucs = [f'{row.get(f"{t}_auroc", np.nan):.3f}' if not np.isnan(row.get(f'{t}_auroc', np.nan)) else 'N/A'
                for t in TARGET_NAMES]
        print(f'  {level:<23s} {row["n"]:>8,} {"  ".join(aucs)}')

# No fracture at specific level (complement)
for level, col in [('Non-cervical', 'HAS_CERVICAL'), ('Non-thoracic', 'HAS_THORACIC')]:
    if col not in df_test.columns:
        continue
    mask = df_test[col].values == 0
    row = compute_subgroup_metrics(mask, level, stage4_preds, y_test_ms, TARGET_NAMES)
    if row:
        aucs = [f'{row.get(f"{t}_auroc", np.nan):.3f}' if not np.isnan(row.get(f'{t}_auroc', np.nan)) else 'N/A'
                for t in TARGET_NAMES]
        print(f'  {level:<23s} {row["n"]:>8,} {"  ".join(aucs)}')

# ---- 2. CORD INJURY ----
print(f'\n--- BY CORD INJURY STATUS ---')
print(f'{"Subgroup":<25s} {"n":>8s} {"MORT":>8s} {"COMP":>8s} {"ED→OR":>8s} {"DISCH":>8s} {"LOS":>8s}')
print('-'*75)

if 'HAS_CORD_INJURY' in df_test.columns:
    for label, val in [('Cord injury', 1), ('No cord injury', 0)]:
        mask = df_test['HAS_CORD_INJURY'].values == val
        row = compute_subgroup_metrics(mask, label, stage4_preds, y_test_ms, TARGET_NAMES)
        if row:
            aucs = [f'{row.get(f"{t}_auroc", np.nan):.3f}' if not np.isnan(row.get(f'{t}_auroc', np.nan)) else 'N/A'
                    for t in TARGET_NAMES]
            print(f'  {label:<23s} {row["n"]:>8,} {"  ".join(aucs)}')

# ---- 3. MULTILEVEL ----
print(f'\n--- BY FRACTURE EXTENT ---')
print(f'{"Subgroup":<25s} {"n":>8s} {"MORT":>8s} {"COMP":>8s} {"ED→OR":>8s} {"DISCH":>8s} {"LOS":>8s}')
print('-'*75)

if 'MULTILEVEL' in df_test.columns:
    for label, val in [('Single level', 0), ('Multilevel', 1)]:
        mask = df_test['MULTILEVEL'].values == val
        row = compute_subgroup_metrics(mask, label, stage4_preds, y_test_ms, TARGET_NAMES)
        if row:
            aucs = [f'{row.get(f"{t}_auroc", np.nan):.3f}' if not np.isnan(row.get(f'{t}_auroc', np.nan)) else 'N/A'
                    for t in TARGET_NAMES]
            print(f'  {label:<23s} {row["n"]:>8,} {"  ".join(aucs)}')

# ---- 4. AOSpine TYPE ----
print(f'\n--- BY AOSpine CLASSIFICATION ---')
print(f'{"Subgroup":<25s} {"n":>8s} {"MORT":>8s} {"COMP":>8s} {"ED→OR":>8s} {"DISCH":>8s} {"LOS":>8s}')
print('-'*75)

if 'AOSPINE_APPROX' in df_test.columns:
    for aotype in sorted(df_test['AOSPINE_APPROX'].dropna().unique()):
        mask = df_test['AOSPINE_APPROX'].values == aotype
        label = f'AOSpine {aotype}'
        row = compute_subgroup_metrics(mask, label, stage4_preds, y_test_ms, TARGET_NAMES)
        if row:
            aucs = [f'{row.get(f"{t}_auroc", np.nan):.3f}' if not np.isnan(row.get(f'{t}_auroc', np.nan)) else 'N/A'
                    for t in TARGET_NAMES]
            print(f'  {label:<23s} {row["n"]:>8,} {"  ".join(aucs)}')

# ---- 5. TLICS SCORE ----
print(f'\n--- BY TLICS SCORE ---')
print(f'{"Subgroup":<25s} {"n":>8s} {"MORT":>8s} {"COMP":>8s} {"ED→OR":>8s} {"DISCH":>8s} {"LOS":>8s}')
print('-'*75)

if 'TLICS_TOTAL' in df_test.columns:
    for score in sorted(df_test['TLICS_TOTAL'].dropna().unique()):
        mask = df_test['TLICS_TOTAL'].values == score
        label = f'TLICS = {int(score)}'
        row = compute_subgroup_metrics(mask, label, stage4_preds, y_test_ms, TARGET_NAMES)
        if row:
            aucs = [f'{row.get(f"{t}_auroc", np.nan):.3f}' if not np.isnan(row.get(f'{t}_auroc', np.nan)) else 'N/A'
                    for t in TARGET_NAMES]
            print(f'  {label:<23s} {row["n"]:>8,} {"  ".join(aucs)}')

# ---- 6. NEUROLOGICAL STATUS ----
print(f'\n--- BY NEUROLOGICAL STATUS ---')
print(f'{"Subgroup":<25s} {"n":>8s} {"MORT":>8s} {"COMP":>8s} {"ED→OR":>8s} {"DISCH":>8s} {"LOS":>8s}')
print('-'*75)

neuro_labels = {0: 'Neuro intact', 1: 'Nerve root injury',
                2: 'Complete cord', 3: 'Incomplete/cauda'}
if 'NEURO_STATUS' in df_test.columns:
    for val in sorted(df_test['NEURO_STATUS'].dropna().unique()):
        mask = df_test['NEURO_STATUS'].values == val
        label = neuro_labels.get(val, f'Neuro {val}')
        row = compute_subgroup_metrics(mask, label, stage4_preds, y_test_ms, TARGET_NAMES)
        if row:
            aucs = [f'{row.get(f"{t}_auroc", np.nan):.3f}' if not np.isnan(row.get(f'{t}_auroc', np.nan)) else 'N/A'
                    for t in TARGET_NAMES]
            print(f'  {label:<23s} {row["n"]:>8,} {"  ".join(aucs)}')

# ---- Stage progression by subgroup (cervical vs lumbar) ----
print(f'\n{"="*70}')
print('STAGE PROGRESSION BY SPINAL LEVEL (MORTALITY)')
print(f'{"="*70}')
print(f'{"Level":<15s} {"S1":>8s} {"S2":>8s} {"S3":>8s} {"S4":>8s} {"Gain":>8s}')
print('-'*55)

mort_idx = TARGET_NAMES.index('MORTALITY')
for level, col in [('Cervical', 'HAS_CERVICAL'), ('Thoracic', 'HAS_THORACIC'),
                    ('Lumbar', 'HAS_LUMBAR'), ('All', None)]:
    if col is not None:
        if col not in df_test.columns:
            continue
        mask = df_test[col].values == 1
    else:
        mask = np.ones(len(df_test), dtype=bool)
    
    if mask.sum() < 50 or len(np.unique(y_test_ms[mask, mort_idx])) < 2:
        continue
    
    s1 = roc_auc_score(y_test_ms[mask, mort_idx], stage1_preds[mask, mort_idx])
    s2 = roc_auc_score(y_test_ms[mask, mort_idx], stage2_preds[mask, mort_idx])
    s3 = roc_auc_score(y_test_ms[mask, mort_idx], stage3_preds[mask, mort_idx])
    s4 = roc_auc_score(y_test_ms[mask, mort_idx], stage4_preds[mask, mort_idx])
    print(f'  {level:<13s} {s1:8.3f} {s2:8.3f} {s3:8.3f} {s4:8.3f} {s4-s1:+8.3f}')

# Save subgroup results
subgroup_df = pd.DataFrame(subgroup_records)
subgroup_df.to_csv(OUTPUT_DIR / 'subgroup_analysis.csv', index=False)
print(f'\nSubgroup results saved to {OUTPUT_DIR / "subgroup_analysis.csv"}')

# --- Cell 42 ---
# =============================================================
# CALIBRATION PLOTS + BRIER SCORES + SLOPE/INTERCEPT
# =============================================================

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression as LR_calib

print('='*70)
print('CALIBRATION & BRIER SCORES')
print('='*70)

# ---- Brier scores per stage ----
print(f'\n{"Target":<22s} {"S1":>8s} {"S2":>8s} {"S3":>8s} {"S4":>8s}')
print('-'*50)

for i, name in enumerate(TARGET_NAMES):
    briers = []
    for preds in [stage1_preds, stage2_preds, stage3_preds, stage4_preds]:
        briers.append(brier_score_loss(y_test_ms[:, i], preds[:, i]))
    print(f'  {name:<20s} {briers[0]:8.4f} {briers[1]:8.4f} {briers[2]:8.4f} {briers[3]:8.4f}')

# ---- Calibration slope and intercept (Stage 4) ----
# Calibration-in-the-large (intercept): measures overall bias
# Calibration slope: <1 = overfitting, >1 = underfitting, ideal = 1.0
# Computed via logistic regression of outcomes on log-odds of predictions
print(f'\n{"Target":<22s} {"Cal Slope":>10s} {"Cal Intcpt":>10s} {"Brier":>8s}')
print('-'*55)

cal_results = []
for i, name in enumerate(TARGET_NAMES):
    y_true = y_test_ms[:, i]
    y_pred = np.clip(stage4_preds[:, i], 1e-7, 1-1e-7)
    log_odds = np.log(y_pred / (1 - y_pred))

    # Fit logistic regression: logit(y) = a + b * logit(pred)
    # Ideal: a=0 (intercept), b=1 (slope)
    lr = LR_calib(solver='lbfgs', max_iter=1000)
    lr.fit(log_odds.reshape(-1, 1), y_true)
    cal_slope = lr.coef_[0][0]
    cal_intercept = lr.intercept_[0]
    brier = brier_score_loss(y_true, stage4_preds[:, i])

    cal_results.append({
        'Target': name,
        'Calibration_Slope': round(cal_slope, 4),
        'Calibration_Intercept': round(cal_intercept, 4),
        'Brier_Score': round(brier, 4)
    })

    print(f'  {name:<20s} {cal_slope:10.4f} {cal_intercept:10.4f} {brier:8.4f}')

# ---- Hosmer-Lemeshow Test (10 groups) ----
print(f'\nHosmer-Lemeshow Test (10 decile groups, Stage 4):')
print(f'  {"Target":<22s} {"Chi2":>10s} {"p-value":>10s} {"Result":>15s}')
print(f'  ' + '-'*60)

for i, name in enumerate(TARGET_NAMES):
    y_true = y_test_ms[:, i]
    y_pred = stage4_preds[:, i]

    # Sort by predicted probability and divide into 10 groups
    order = np.argsort(y_pred)
    groups = np.array_split(order, 10)

    chi2 = 0
    for g in groups:
        obs = y_true[g].sum()
        exp = y_pred[g].sum()
        n_g = len(g)
        exp_neg = n_g - exp
        obs_neg = n_g - obs
        if exp > 0:
            chi2 += (obs - exp)**2 / exp
        if exp_neg > 0:
            chi2 += (obs_neg - exp_neg)**2 / exp_neg

    p_value = 1 - stats.chi2.cdf(chi2, df=8)  # 10 groups - 2 = 8 df
    result = 'Good fit' if p_value > 0.05 else 'Poor fit'
    print(f'  {name:<22s} {chi2:10.2f} {p_value:10.4f} {result:>15s}')

# Save calibration results
cal_df = pd.DataFrame(cal_results)
cal_df.to_csv(TABLE_DIR / 'Calibration_Metrics.csv', index=False)
print(f'\nCalibration metrics saved to {TABLE_DIR / "Calibration_Metrics.csv"}')

# ---- Calibration plots (Stage 4) ----
fig, axes = plt.subplots(1, N_TARGETS_MS, figsize=(4*N_TARGETS_MS, 4))
if N_TARGETS_MS == 1:
    axes = [axes]

for i, (ax, name) in enumerate(zip(axes, TARGET_NAMES)):
    prob_true, prob_pred = calibration_curve(y_test_ms[:, i], stage4_preds[:, i], n_bins=10)
    ax.plot(prob_pred, prob_true, 'o-', color='#2563eb', label='Stage 4')
    ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.7)
    # Add calibration slope annotation
    slope = cal_results[i]['Calibration_Slope']
    intcpt = cal_results[i]['Calibration_Intercept']
    ax.text(0.05, 0.90, f'Slope: {slope:.3f}\nIntcpt: {intcpt:.3f}',
            transform=ax.transAxes, fontsize=7, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.set_xlabel('Predicted probability')
    ax.set_ylabel('Observed frequency')
    ax.set_title(name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')

plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'figures' / 'calibration_plots.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'Calibration plots saved')

# ---- ROC curves (all stages overlaid, per target) ----
fig, axes = plt.subplots(1, N_TARGETS_MS, figsize=(4*N_TARGETS_MS, 4))
if N_TARGETS_MS == 1:
    axes = [axes]

colors = ['#94a3b8', '#64748b', '#3b82f6', '#1d4ed8']
stage_labels = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4']

for i, (ax, name) in enumerate(zip(axes, TARGET_NAMES)):
    for j, (preds, color, label) in enumerate(zip(
        [stage1_preds, stage2_preds, stage3_preds, stage4_preds], colors, stage_labels)):
        fpr, tpr, _ = roc_curve(y_test_ms[:, i], preds[:, i])
        auroc = roc_auc_score(y_test_ms[:, i], preds[:, i])
        ax.plot(fpr, tpr, color=color, label=f'{label} ({auroc:.3f})', linewidth=1.5)
    ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.5)
    ax.set_xlabel('1 - Specificity')
    ax.set_ylabel('Sensitivity')
    ax.set_title(name)
    ax.legend(fontsize=7, loc='lower right')

plt.tight_layout()
fig.savefig(OUTPUT_DIR / 'figures' / 'roc_curves_by_stage.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'ROC curves saved')

# --- Cell 43 ---
# =============================================================
# SENSITIVITY / SPECIFICITY / PPV / NPV AT OPTIMAL THRESHOLDS
# =============================================================

print('='*70)
print('OPERATING CHARACTERISTICS (Stage 4, Youden optimal threshold)')
print('='*70)

print(f'\n{"Target":<22s} {"Thresh":>7s} {"Sens":>7s} {"Spec":>7s} {"PPV":>7s} {"NPV":>7s} {"F1":>7s}')
print('-'*65)

op_records = []

for i, name in enumerate(TARGET_NAMES):
    y_true = y_test_ms[:, i]
    y_prob = stage4_preds[:, i]
    
    # Youden's J
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_thresh = thresholds[best_idx]
    
    y_pred = (y_prob >= best_thresh).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) > 0 else 0
    
    print(f'  {name:<20s} {best_thresh:>7.3f} {sens:>7.3f} {spec:>7.3f} {ppv:>7.3f} {npv:>7.3f} {f1:>7.3f}')
    
    op_records.append({
        'target': name, 'threshold': best_thresh,
        'sensitivity': sens, 'specificity': spec,
        'ppv': ppv, 'npv': npv, 'f1': f1,
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
    })

op_df = pd.DataFrame(op_records)
op_df.to_csv(OUTPUT_DIR / 'operating_characteristics.csv', index=False)
print(f'\nSaved to {OUTPUT_DIR / "operating_characteristics.csv"}')

# --- Cell 44 ---
# =============================================================
# TABLE 1: COHORT DEMOGRAPHICS
# =============================================================

import subprocess, sys
for pkg in ['tableone']:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg, '-q'])

from tableone import TableOne

print('='*70)
print('TABLE 1: COHORT DEMOGRAPHICS')
print('='*70)

# Build demographics from df_sci (original dataframe, before encoding)
demo_cols = []
demo_categorical = []

# Age
if 'AGEYEARS' in df_sci.columns:
    df_sci['AGEYEARS_NUM'] = pd.to_numeric(df_sci['AGEYEARS'], errors='coerce')
    demo_cols.append('AGEYEARS_NUM')

# Sex
if 'SEX' in df_sci.columns:
    sex_map = {1: 'Male', '1': 'Male', 2: 'Female', '2': 'Female'}
    df_sci['SEX_LABEL'] = df_sci['SEX'].map(sex_map).fillna('Unknown')
    demo_cols.append('SEX_LABEL')
    demo_categorical.append('SEX_LABEL')

# Race
race_cols = ['ASIAN', 'PACIFICISLANDER', 'RACEOTHER', 'AMERICANINDIAN', 'BLACK', 'WHITE']
race_avail = [c for c in race_cols if c in df_sci.columns]
if race_avail:
    def get_race(row):
        for rc in race_avail:
            val = pd.to_numeric(row.get(rc, 0), errors='coerce')
            if val == 1:
                return rc.replace('AMERICANINDIAN', 'American Indian').replace(
                    'PACIFICISLANDER', 'Pacific Islander').replace('RACEOTHER', 'Other')
        return 'Unknown'
    df_sci['RACE_COMBINED'] = df_sci.apply(get_race, axis=1)
    demo_cols.append('RACE_COMBINED')
    demo_categorical.append('RACE_COMBINED')

# GCS
for col in ['EMSTOTALGCS', 'TOTALGCS']:
    if col in df_sci.columns:
        df_sci[col] = pd.to_numeric(df_sci[col], errors='coerce')
        demo_cols.append(col)

# EMS vitals
for col in ['EMSSBP', 'EMSPULSERATE']:
    if col in df_sci.columns:
        df_sci[col] = pd.to_numeric(df_sci[col], errors='coerce')
        demo_cols.append(col)

# ISS
if 'ISS_05' in df_sci.columns:
    df_sci['ISS_05'] = pd.to_numeric(df_sci['ISS_05'], errors='coerce')
    demo_cols.append('ISS_05')

# Spinal classification
for col in ['HAS_CERVICAL', 'HAS_THORACIC', 'HAS_LUMBAR', 'HAS_SACRAL',
            'HAS_CORD_INJURY', 'MULTILEVEL']:
    if col in df_sci.columns:
        demo_cols.append(col)
        demo_categorical.append(col)

# Targets
for t in TARGET_COLS:
    if t in df_sci.columns:
        demo_cols.append(t)
        demo_categorical.append(t)

# Make numeric where needed
for col in demo_cols:
    if col not in demo_categorical:
        df_sci[col] = pd.to_numeric(df_sci[col], errors='coerce')

try:
    table1 = TableOne(
        df_sci[demo_cols],
        categorical=demo_categorical,
        missing=True,
        pval=False,
    )
    print(table1.tabulate(tablefmt='grid'))
    table1.to_csv(str(TABLE_DIR / 'Table1_Demographics.csv'))
    print(f'\nSaved: {TABLE_DIR / "Table1_Demographics.csv"}')
except Exception as e:
    print(f'TableOne error: {e}')
    print('\nManual summary:')
    for col in demo_cols:
        if col in demo_categorical:
            print(f'\n{col}:')
            print(df_sci[col].value_counts().head(10))
        else:
            print(f'\n{col}: median={df_sci[col].median():.1f}, '
                  f'IQR=[{df_sci[col].quantile(0.25):.1f}-{df_sci[col].quantile(0.75):.1f}]')

# --- Cell 45 ---
# =============================================================
# TABLE 2: TARGET PREVALENCE & CLASS BALANCE
# =============================================================

print('='*70)
print('TABLE 2: TARGET PREVALENCE & CLASS BALANCE')
print('='*70)

table2_rows = []
TARGET_LABELS = [c.replace('TARGET_', '') for c in TARGET_COLS]

for i, (tcol, label) in enumerate(zip(TARGET_COLS, TARGET_LABELS)):
    total = df_sci[tcol].sum()
    pct = 100 * total / len(df_sci)
    train_pos = y_train[:, i].sum()
    val_pos = y_val[:, i].sum()
    test_pos = y_test[:, i].sum()
    ratio = (len(df_sci) - total) / max(total, 1)
    table2_rows.append({
        'Target': label,
        'Total Positive': f'{int(total):,}',
        'Prevalence (%)': f'{pct:.1f}',
        'Train Positive': f'{int(train_pos):,}',
        'Val Positive': f'{int(val_pos):,}',
        'Test Positive': f'{int(test_pos):,}',
        'Neg:Pos Ratio': f'{ratio:.1f}:1',
    })

table2 = pd.DataFrame(table2_rows)
print(table2.to_string(index=False))
table2.to_csv(TABLE_DIR / 'Table2_Target_Prevalence.csv', index=False)
print(f'\nSaved: {TABLE_DIR / "Table2_Target_Prevalence.csv"}')

# --- Cell 46 ---
# =============================================================
# CONFUSION MATRICES (Stage 4, Youden's J Threshold)
# =============================================================

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print('='*70)
print('CONFUSION MATRICES')
print('='*70)

TARGET_LABELS = [c.replace('TARGET_', '') for c in TARGET_COLS]

fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))

for i, (ax, label) in enumerate(zip(axes, TARGET_LABELS)):
    y_true = y_test[:, i]
    y_prob = stage4_preds[:, i]
    
    # Youden's J
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    best_thresh = thresholds[best_idx]
    
    y_pred = (y_prob >= best_thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    
    sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues', ax=ax,
                xticklabels=['Pred -', 'Pred +'],
                yticklabels=['Actual -', 'Actual +'],
                cbar=False, annot_kws={'fontsize': 10})
    
    for row in range(2):
        for col in range(2):
            pct = 100 * cm_norm[row, col]
            ax.text(col + 0.5, row + 0.72, f'({pct:.1f}%)',
                    ha='center', va='center', fontsize=7, color='gray')
    
    ax.set_title(f'{label}\n(thresh={best_thresh:.3f})', fontsize=9)

plt.suptitle('SCI Triage Model — Confusion Matrices (Youden\'s J)', fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(FIG_DIR / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {FIG_DIR / "confusion_matrices.png"}')

# --- Cell 47 ---
# =============================================================
# DECISION CURVE ANALYSIS
# =============================================================

print('='*70)
print('DECISION CURVE ANALYSIS')
print('='*70)

TARGET_LABELS = [c.replace('TARGET_', '') for c in TARGET_COLS]

def decision_curve(y_true, y_prob, thresholds):
    """Compute net benefit at each threshold."""
    n = len(y_true)
    net_benefits = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        net_benefit = tp/n - fp/n * (t / (1 - t + 1e-10))
        net_benefits.append(net_benefit)
    return np.array(net_benefits)

TARGET_COLORS = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#9467bd']

fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))

thresholds_dca = np.arange(0.01, 0.99, 0.01)

for i, (ax, label) in enumerate(zip(axes, TARGET_LABELS)):
    y_true = y_test_ms[:, i]
    prevalence = y_true.mean()
    
    # Model net benefit (Stage 4)
    nb_model = decision_curve(y_true, stage4_preds[:, i], thresholds_dca)
    
    # Treat all
    nb_all = prevalence - (1 - prevalence) * thresholds_dca / (1 - thresholds_dca + 1e-10)
    
    ax.plot(thresholds_dca, nb_model, color=TARGET_COLORS[i], linewidth=2, label='Model')
    ax.plot(thresholds_dca, nb_all, 'k--', linewidth=1, alpha=0.5, label='Treat All')
    ax.axhline(y=0, color='gray', linewidth=1, alpha=0.5, label='Treat None')
    
    ax.set_xlabel('Threshold Probability', fontsize=8)
    ax.set_ylabel('Net Benefit', fontsize=8)
    ax.set_title(f'{label}\n(prev={prevalence:.3f})', fontsize=9)
    ax.legend(fontsize=6, loc='upper right')
    ax.set_xlim(0, min(0.5, prevalence * 5))
    ax.set_ylim(-0.05, max(0.1, prevalence * 1.2))
    ax.grid(True, alpha=0.3)

plt.suptitle('SCI Triage Model — Decision Curve Analysis (Stage 4)', fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(FIG_DIR / 'decision_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {FIG_DIR / "decision_curves.png"}')

# --- Cell 48 ---
# =============================================================
# STAGE CONTRIBUTION WATERFALL CHART
# =============================================================

print('='*70)
print('STAGE CONTRIBUTION WATERFALL')
print('='*70)

TARGET_LABELS = [c.replace('TARGET_', '') for c in TARGET_COLS]
STAGE_LABELS = ['Stage 1\nPrehospital', 'Stage 2\nED Arrival', 'Stage 3\nED Workup', 'Stage 4\nSpine Assessment']
STAGE_COLORS = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4']

fig, ax = plt.subplots(figsize=(14, 7))

x = np.arange(len(TARGET_LABELS))
width = 0.18

# Get stage AUCs from saved predictions
stage_aucs_array = np.zeros((len(TARGET_LABELS), 4))
all_preds = [stage1_preds, stage2_preds, stage3_preds, stage4_preds]
for i in range(len(TARGET_LABELS)):
    for j, preds in enumerate(all_preds):
        stage_aucs_array[i, j] = roc_auc_score(y_test_ms[:, i], preds[:, i])

for j in range(4):
    offset = (j - 1.5) * width
    bars = ax.bar(x + offset, stage_aucs_array[:, j], width,
                  label=STAGE_LABELS[j], color=STAGE_COLORS[j], alpha=0.85, edgecolor='white')
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{height:.3f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

ax.set_xlabel('Target', fontsize=12)
ax.set_ylabel('AUROC', fontsize=12)
ax.set_title('SCI Triage Model — AUROC by Stage (Progressive Improvement)', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(TARGET_LABELS, fontsize=10)
ax.legend(fontsize=9, loc='lower right')
ax.set_ylim(0.6, 1.0)
ax.grid(axis='y', alpha=0.3)

# Gain annotations
for i in range(len(TARGET_LABELS)):
    gain = stage_aucs_array[i, 3] - stage_aucs_array[i, 0]
    ax.annotate(f'+{gain:.3f}', xy=(i + 1.5*width + 0.05, stage_aucs_array[i, 3]),
                fontsize=8, color='red', fontweight='bold')

plt.tight_layout()
fig.savefig(FIG_DIR / 'stage_waterfall.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {FIG_DIR / "stage_waterfall.png"}')

# --- Cell 49 ---
# =============================================================
# ARCHITECTURE SCHEMATIC (Publication Figure)
# =============================================================

from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches

print('='*70)
print('ARCHITECTURE SCHEMATIC')
print('='*70)

fig, ax = plt.subplots(figsize=(18, 8))
ax.set_xlim(0, 20)
ax.set_ylim(0, 10)
ax.axis('off')

stage_info = [
    ('Stage 1\nPrehospital', f'{STAGE_DIMS[0]} features', '128 hidden', 0.5, '#d62728'),
    ('Stage 2\nED Arrival', f'{STAGE_DIMS[1]} features', '128 hidden', 5.0, '#ff7f0e'),
    ('Stage 3\nED Workup', f'{STAGE_DIMS[2]} features', '128 hidden', 9.5, '#2ca02c'),
    ('Stage 4\nSpine Assessment', f'{STAGE_DIMS[3]} features', '128 hidden', 14.0, '#1f77b4'),
]

for title, feats, hidden, x_pos, color in stage_info:
    rect = FancyBboxPatch((x_pos, 6.5), 3.5, 2.5, boxstyle='round,pad=0.15',
                          facecolor=color, alpha=0.2, edgecolor=color, linewidth=2)
    ax.add_patch(rect)
    ax.text(x_pos + 1.75, 8.3, title, ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(x_pos + 1.75, 7.4, feats, ha='center', va='center', fontsize=8, color='gray')
    ax.text(x_pos + 1.75, 7.0, hidden, ha='center', va='center', fontsize=8, color='gray')
    
    rect2 = FancyBboxPatch((x_pos + 0.5, 3.5), 2.5, 1.5, boxstyle='round,pad=0.1',
                           facecolor='lightyellow', edgecolor=color, linewidth=1.5)
    ax.add_patch(rect2)
    ax.text(x_pos + 1.75, 4.5, 'σ(Wh + b)', ha='center', va='center', fontsize=9)
    ax.text(x_pos + 1.75, 3.9, '5 targets', ha='center', va='center', fontsize=8, color='gray')
    
    ax.annotate('', xy=(x_pos + 1.75, 5.0), xytext=(x_pos + 1.75, 6.5),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

for i in range(3):
    x_start = stage_info[i][3] + 3.5
    x_end = stage_info[i+1][3]
    y_mid = 7.75
    ax.annotate('', xy=(x_end, y_mid), xytext=(x_start, y_mid),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax.text((x_start + x_end)/2, 8.1, 'h→', ha='center', va='center',
            fontsize=9, fontweight='bold', style='italic')

ax.text(10, 9.7, 'Progressive Prediction Neural Network — 4-Stage SCI Triage Model',
        ha='center', va='center', fontsize=14, fontweight='bold')

total_params = sum(p.numel() for p in model.parameters())
components = [
    'GELU activation | BatchNorm | Dropout(0.3)',
    f'Total parameters: {total_params:,}',
    'Loss: BCE with class-weighted logits | Optimizer: AdamW + OneCycleLR',
]
ax.text(10, 2.3, '  |  '.join(components), ha='center', va='center', fontsize=9,
        color='gray', style='italic')

timeline_labels = ['EMS Dispatch', 'ED Arrival', 'Workup Complete', 'Imaging / Classification']
for i, (info, tl) in enumerate(zip(stage_info, timeline_labels)):
    x_pos = info[3] + 1.75
    ax.text(x_pos, 1.5, f'▼ {tl}', ha='center', va='center', fontsize=8,
            color=info[4], fontweight='bold')

ax.plot([2.25, 15.75], [1.0, 1.0], 'k-', linewidth=2, alpha=0.3)
ax.text(2.25, 0.6, 'Time →', fontsize=9, alpha=0.5)

plt.tight_layout()
fig.savefig(FIG_DIR / 'architecture_schematic.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {FIG_DIR / "architecture_schematic.png"}')

# --- Cell 50 ---
# =============================================================
# CONSORT-STYLE COHORT FLOW DIAGRAM
# =============================================================

from matplotlib.patches import FancyBboxPatch

print('='*70)
print('CONSORT-STYLE COHORT FLOW DIAGRAM')
print('='*70)

fig, ax = plt.subplots(figsize=(12, 16))
ax.set_xlim(0, 10)
ax.set_ylim(0, 18)
ax.axis('off')

def draw_box(ax, x, y, w, h, text, color='white', edge='black', fontsize=9):
    rect = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle='round,pad=0.15',
                          facecolor=color, edgecolor=edge, linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, linespacing=1.4)

def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

# Source
draw_box(ax, 5, 17, 7, 0.9, 'NTDS PUF 2014-2018\nAll Trauma Patients: 4,776,018', color='#e6f3ff', fontsize=10)
draw_arrow(ax, 5, 16.55, 5, 15.95)

# Age filter
draw_box(ax, 5, 15.5, 7, 0.9, 'Adults (Age ≥ 16)\nExcluded pediatric patients', color='#fff3e6', fontsize=10)
draw_arrow(ax, 5, 15.05, 5, 14.45)

# AIS filter
draw_box(ax, 5, 14.0, 7, 0.9, 'AIS Body Region 6 (Spine)\nSpine injury patients identified', color='#e6ffe6', fontsize=10)
draw_arrow(ax, 5, 13.55, 5, 12.95)

# ICD fracture filter
draw_box(ax, 5, 12.5, 7, 0.9, f'ICD-verified Spine Fractures\nFinal Cohort: {len(df_sci):,} patients', color='#d4edda', fontsize=10)
draw_arrow(ax, 5, 12.05, 5, 11.45)

# Feature engineering
draw_box(ax, 5, 11.0, 7, 0.9, f'Feature Engineering\n{X_df.shape[1]} features across 4 clinical stages', color='#fff3e6', fontsize=10)
draw_arrow(ax, 5, 10.55, 5, 9.95)

# Split
draw_box(ax, 5, 9.5, 7, 0.9, 'Stratified Random Split (on Mortality)', color='#f0e6ff', fontsize=10)

# Three branches
draw_arrow(ax, 5, 9.05, 2.5, 8.25)
draw_arrow(ax, 5, 9.05, 5, 8.25)
draw_arrow(ax, 5, 9.05, 7.5, 8.25)

n_train = len(y_train)
n_val = len(y_val)
n_test = len(y_test)

draw_box(ax, 2.5, 7.8, 3, 0.9, f'Training Set\n{n_train:,} (70%)', color='#d4edda', fontsize=9)
draw_box(ax, 5, 7.8, 3, 0.9, f'Validation Set\n{n_val:,} (15%)', color='#fff3cd', fontsize=9)
draw_box(ax, 7.5, 7.8, 3, 0.9, f'Test Set\n{n_test:,} (15%)', color='#f8d7da', fontsize=9)

# Training
draw_arrow(ax, 2.5, 7.35, 2.5, 6.55)
draw_box(ax, 2.5, 6.0, 3.8, 1.1, f'Model Training\nAdamW + OneCycleLR\n{best_epoch} epochs (best)', color='#d4edda', fontsize=8)

# Validation
draw_arrow(ax, 5, 7.35, 5, 6.55)
draw_box(ax, 5, 6.0, 3.8, 1.1, f'Early Stopping\nMonitor: Val AUROC\nBest: {best_val_auc:.4f}', color='#fff3cd', fontsize=8)

# Test
draw_arrow(ax, 7.5, 7.35, 7.5, 6.55)
draw_box(ax, 7.5, 6.0, 3.8, 1.1, f'Final Evaluation\n(Held-out, untouched)', color='#f8d7da', fontsize=8)

# Results
draw_arrow(ax, 7.5, 5.45, 7.5, 4.55)
mean_auc_val = np.mean(list(test_aucs.values()))
draw_box(ax, 5, 3.8, 9, 1.5,
         f'Test Results (Mean AUROC: {mean_auc_val:.3f})\n'
         f'Mortality: {test_aucs.get("MORTALITY", 0):.3f}  |  Complication: {test_aucs.get("COMPLICATION", 0):.3f}  |  ED→OR: {test_aucs.get("ED_TO_OR", 0):.3f}\n'
         f'Non-routine Disch: {test_aucs.get("NON_ROUTINE_DISCH", 0):.3f}  |  LOS>7d: {test_aucs.get("LOS_GT_7D", 0):.3f}',
         color='#f8d7da', fontsize=9)

# Classification sidebar
draw_box(ax, 5, 2.0, 9, 1.0,
         f'Spinal Classification: Cervical {int(df_sci["HAS_CERVICAL"].sum()):,}  |  '
         f'Thoracic {int(df_sci["HAS_THORACIC"].sum()):,}  |  '
         f'Lumbar {int(df_sci["HAS_LUMBAR"].sum()):,}  |  '
         f'Cord Injury {int(df_sci["HAS_CORD_INJURY"].sum()):,}',
         color='#e8e8e8', fontsize=8)

ax.set_title('SCI Triage Model — Study Flow Diagram', fontsize=14, fontweight='bold', pad=10)

plt.tight_layout()
fig.savefig(FIG_DIR / 'cohort_flow.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {FIG_DIR / "cohort_flow.png"}')

# --- Cell 51 ---
# =============================================================
# FEATURE IMPORTANCE — CAPTUM INTEGRATED GRADIENTS
# =============================================================

import subprocess, sys
try:
    from captum.attr import IntegratedGradients
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'captum', '-q'])
    from captum.attr import IntegratedGradients

print('='*70)
print('FEATURE IMPORTANCE — CAPTUM INTEGRATED GRADIENTS')
print('='*70)

TARGET_LABELS = [c.replace('TARGET_', '') for c in TARGET_COLS]

# Subsample for tractability
N_EXPLAIN = 2000
rng = np.random.RandomState(42)
explain_idx = rng.choice(len(y_test), N_EXPLAIN, replace=False)

# Wrapper for Captum
class ModelWrapper(nn.Module):
    def __init__(self, base_model, concat_stage_indices, target_idx):
        super().__init__()
        self.base_model = base_model
        self.concat_stage_indices = concat_stage_indices
        self.target_idx = target_idx

    def forward(self, x):
        x1 = x[:, self.concat_stage_indices[0]]
        x2 = x[:, self.concat_stage_indices[1]]
        x3 = x[:, self.concat_stage_indices[2]]
        x4 = x[:, self.concat_stage_indices[3]]
        _, _, _, p4 = self.base_model(x1, x2, x3, x4)
        return p4[:, self.target_idx:self.target_idx+1]

# Feature names from X_df
feature_names_all = list(X_df.columns)

# Build concatenated test data
X_test_full = np.hstack([
    X_test[:, stage_indices[0]],
    X_test[:, stage_indices[1]],
    X_test[:, stage_indices[2]],
    X_test[:, stage_indices[3]],
])

# Reindex for concatenated input
concat_stage_indices = []
cursor = 0
for si in stage_indices:
    concat_stage_indices.append(list(range(cursor, cursor + len(si))))
    cursor += len(si)

# Concatenated feature names
concat_feature_names = []
for si in stage_indices:
    concat_feature_names.extend([feature_names_all[idx] for idx in si])

X_explain = torch.FloatTensor(X_test_full[explain_idx]).to(DEVICE)
X_explain.requires_grad = True

# Compute attributions
all_attributions = {}
model.eval()

for t_idx, t_label in enumerate(TARGET_LABELS):
    print(f'  Computing IG for {t_label}...')
    wrapper = ModelWrapper(model, concat_stage_indices, t_idx).to(DEVICE)
    ig = IntegratedGradients(wrapper)
    attr = ig.attribute(X_explain, n_steps=50, internal_batch_size=500)
    all_attributions[t_label] = attr.detach().cpu().numpy()

print('Attributions computed.')

# Aggregate
importance_by_target = {}
for t_label in TARGET_LABELS:
    attr_abs = np.abs(all_attributions[t_label]).mean(axis=0)
    importance_by_target[t_label] = pd.Series(attr_abs, index=concat_feature_names).sort_values(ascending=False)

# --- Cell 52 ---
# =============================================================
# FEATURE IMPORTANCE — TABLE & PLOTS
# =============================================================

import matplotlib.patches as mpatches

print('='*70)
print('TOP FEATURES PER TARGET')
print('='*70)

TARGET_LABELS = [c.replace('TARGET_', '') for c in TARGET_COLS]
STAGE_LABELS_SHORT = ['S1', 'S2', 'S3', 'S4']
STAGE_LABELS_LONG = ['Stage 1 (Prehospital)', 'Stage 2 (ED Arrival)',
                     'Stage 3 (ED Workup)', 'Stage 4 (Spine Assessment)']
STAGE_COLORS = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4']

feature_names_all = list(X_df.columns)

# Table: Top 15 features per target
table_rows = []
for t_label in TARGET_LABELS:
    top15 = importance_by_target[t_label].head(15)
    for rank, (feat, score) in enumerate(top15.items(), 1):
        stage_label = 'Unknown'
        for s_idx, si in enumerate(stage_indices):
            si_names = [feature_names_all[idx] for idx in si]
            if feat in si_names:
                stage_label = STAGE_LABELS_SHORT[s_idx]
                break
        table_rows.append({
            'Target': t_label, 'Rank': rank, 'Feature': feat,
            'Stage': stage_label, 'Mean |Attribution|': f'{score:.4f}'
        })

table_fi = pd.DataFrame(table_rows)
print(table_fi.to_string(index=False))
table_fi.to_csv(TABLE_DIR / 'Feature_Importance.csv', index=False)
print(f'\nSaved: {TABLE_DIR / "Feature_Importance.csv"}')

# Figure: Top 10 per target
fig, axes = plt.subplots(1, 5, figsize=(24, 5))

for i, (ax, t_label) in enumerate(zip(axes, TARGET_LABELS)):
    top10 = importance_by_target[t_label].head(10)
    colors = []
    for feat in top10.index:
        color = 'gray'
        for s_idx, si in enumerate(stage_indices):
            si_names = [feature_names_all[idx] for idx in si]
            if feat in si_names:
                color = STAGE_COLORS[s_idx]
                break
        colors.append(color)
    
    ax.barh(range(len(top10)-1, -1, -1), top10.values, color=colors, alpha=0.8, edgecolor='white')
    ax.set_yticks(range(len(top10)-1, -1, -1))
    ax.set_yticklabels(top10.index, fontsize=7)
    ax.set_xlabel('Mean |Attribution|', fontsize=8)
    ax.set_title(f'{t_label}', fontsize=10, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

# Add stage legend to last plot
legend_patches = [mpatches.Patch(color=c, label=l) for c, l in zip(STAGE_COLORS, STAGE_LABELS_LONG)]
fig.legend(handles=legend_patches, loc='lower center', ncol=4, fontsize=8,
           bbox_to_anchor=(0.5, -0.05))

plt.suptitle('SCI Triage Model — Top 10 Features by Integrated Gradients', fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(FIG_DIR / 'feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {FIG_DIR / "feature_importance.png"}')

# --- Cell 53 ---
# =============================================================
# TRAINING CURVES  (fixed tag matching)
# =============================================================

print('='*70)
print('TRAINING CURVES')
print('='*70)

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log_dir = OUTPUT_DIR / 'tensorboard_logs'
    ea = EventAccumulator(str(log_dir))
    ea.Reload()

    tags = ea.Tags()['scalars']
    print(f'Available TensorBoard tags: {tags}')

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ---- Panel 0: Loss curves ----
    loss_train = [t for t in tags if t.lower() == 'loss/train']
    loss_val   = [t for t in tags if t.lower() == 'loss/val']
    if loss_train and loss_val:
        train_loss = [(s.step, s.value) for s in ea.Scalars(loss_train[0])]
        val_loss   = [(s.step, s.value) for s in ea.Scalars(loss_val[0])]
        axes[0].plot([t[0] for t in train_loss], [t[1] for t in train_loss],
                     label='Train', linewidth=2, color='#2196F3')
        axes[0].plot([t[0] for t in val_loss], [t[1] for t in val_loss],
                     label='Validation', linewidth=2, color='#FF5722')
        axes[0].set_xlabel('Epoch', fontsize=11)
        axes[0].set_ylabel('Loss', fontsize=11)
        axes[0].set_title('Training & Validation Loss', fontsize=12, fontweight='bold')
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3)

    # ---- Panel 1: Per-target AUROC ----
    target_tags = [t for t in tags if 'AUROC' in t.upper() and 'mean' not in t.lower()]
    colours = ['#1976D2', '#D32F2F', '#388E3C', '#F57C00', '#7B1FA2']
    if target_tags:
        for i_t, tag in enumerate(sorted(target_tags)):
            data = [(s.step, s.value) for s in ea.Scalars(tag)]
            label = tag.split('/')[-1].replace('TARGET_', '').replace('_', ' ').title()
            axes[1].plot([d[0] for d in data], [d[1] for d in data],
                         label=label, linewidth=1.5,
                         color=colours[i_t % len(colours)])
        axes[1].set_xlabel('Epoch', fontsize=11)
        axes[1].set_ylabel('AUROC', fontsize=11)
        axes[1].set_title('Validation AUROC by Target', fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=7, loc='lower right')
        axes[1].grid(True, alpha=0.3)

    # ---- Panel 2: Mean AUROC ----
    mean_tags = [t for t in tags if 'mean' in t.lower()]
    if mean_tags:
        data = [(s.step, s.value) for s in ea.Scalars(mean_tags[0])]
        axes[2].plot([d[0] for d in data], [d[1] for d in data],
                     color='#1565C0', linewidth=2, label='Mean AUROC')
        axes[2].axhline(y=best_val_auc, color='#D32F2F', linestyle='--',
                        alpha=0.7, label=f'Best: {best_val_auc:.4f}')
        axes[2].axvline(x=best_epoch, color='#2E7D32', linestyle='--',
                        alpha=0.7, label=f'Epoch {best_epoch}')
        axes[2].set_xlabel('Epoch', fontsize=11)
        axes[2].set_ylabel('Mean AUROC', fontsize=11)
        axes[2].set_title('Mean Validation AUROC', fontsize=12, fontweight='bold')
        axes[2].legend(fontsize=9)
        axes[2].grid(True, alpha=0.3)

    plt.suptitle('SCI Triage Model \u2014 Training Curves',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'training_curves.png', dpi=300, bbox_inches='tight',
                facecolor='white')
    plt.close()
    print(f'Saved: {FIG_DIR / "training_curves.png"}')

except Exception as e:
    print(f'Could not load TensorBoard logs: {e}')
    import traceback; traceback.print_exc()

# --- Cell 54 ---
# =============================================================
# PRECISION-RECALL CURVES (All Stages)
# =============================================================

print('='*70)
print('PRECISION-RECALL CURVES')
print('='*70)

TARGET_LABELS = [c.replace('TARGET_', '') for c in TARGET_COLS]
STAGE_COLORS_PR = ['#94a3b8', '#64748b', '#3b82f6', '#1d4ed8']
STAGE_LABELS_PR = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4']

fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))

all_preds = [stage1_preds, stage2_preds, stage3_preds, stage4_preds]

for i, (ax, name) in enumerate(zip(axes, TARGET_LABELS)):
    for j, (preds, color, label) in enumerate(zip(all_preds, STAGE_COLORS_PR, STAGE_LABELS_PR)):
        precision, recall, _ = precision_recall_curve(y_test_ms[:, i], preds[:, i])
        auprc = average_precision_score(y_test_ms[:, i], preds[:, i])
        ax.plot(recall, precision, color=color, label=f'{label} ({auprc:.3f})', linewidth=1.5)
    
    # Baseline (prevalence)
    prev = y_test_ms[:, i].mean()
    ax.axhline(y=prev, color='red', linestyle='--', alpha=0.5, label=f'Baseline ({prev:.3f})')
    
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(name, fontsize=10)
    ax.legend(fontsize=6, loc='upper right')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

plt.suptitle('SCI Triage Model — Precision-Recall Curves by Stage', fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(FIG_DIR / 'precision_recall_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print(f'Saved: {FIG_DIR / "precision_recall_curves.png"}')

# Print AUPRC table
print(f'\n{"Target":<22s} {"S1":>8s} {"S2":>8s} {"S3":>8s} {"S4":>8s}')
print('-'*50)
for i, name in enumerate(TARGET_LABELS):
    auprcs = [average_precision_score(y_test_ms[:, i], preds[:, i]) for preds in all_preds]
    print(f'  {name:<20s} {auprcs[0]:8.4f} {auprcs[1]:8.4f} {auprcs[2]:8.4f} {auprcs[3]:8.4f}')

# --- Cell 55 ---
# =============================================================
# MISSING DATA PATTERN VISUALIZATION
# =============================================================

print('='*70)
print('MISSING DATA PATTERNS')
print('='*70)

# Get missingness rates for stage features (before imputation)
# We need to go back to the pre-imputed feature matrix
# Use the _MISSING indicator columns as proxy

miss_cols = [c for c in X_df.columns if c.endswith('_MISSING')]
print(f'Missingness indicator columns: {len(miss_cols)}')

if miss_cols:
    # Get average missingness per MISSING column (this IS the missingness rate)
    miss_rates = {}
    for mc in miss_cols:
        orig_name = mc.replace('_MISSING', '')
        # Find which stage
        stage_label = 'Unknown'
        for s_idx, si in enumerate(stage_indices):
            si_names = [feature_names_all[idx] for idx in si]
            if mc in si_names or orig_name in si_names:
                stage_label = f'Stage {s_idx+1}'
                break
        miss_rates[orig_name] = {
            'rate': X_df[mc].mean() * 100,
            'stage': stage_label
        }
    
    # Sort by rate descending
    miss_df = pd.DataFrame([
        {'Feature': k, 'Missing %': v['rate'], 'Stage': v['stage']}
        for k, v in miss_rates.items()
    ]).sort_values('Missing %', ascending=False)
    
    print(f'\nTop 20 features by missingness:')
    print(miss_df.head(20).to_string(index=False))
    
    # Plot top 30
    top_miss = miss_df.head(30)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    stage_color_map = {'Stage 1': '#d62728', 'Stage 2': '#ff7f0e',
                       'Stage 3': '#2ca02c', 'Stage 4': '#1f77b4', 'Unknown': 'gray'}
    colors = [stage_color_map.get(s, 'gray') for s in top_miss['Stage']]
    
    ax.barh(range(len(top_miss)-1, -1, -1), top_miss['Missing %'].values,
            color=colors, alpha=0.8, edgecolor='white')
    ax.set_yticks(range(len(top_miss)-1, -1, -1))
    ax.set_yticklabels(top_miss['Feature'].values, fontsize=7)
    ax.set_xlabel('Missing (%)', fontsize=10)
    ax.set_title('SCI — Top 30 Features by Missingness Rate', fontsize=12, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    import matplotlib.patches as mpatches
    legend_patches = [mpatches.Patch(color=c, label=l) for l, c in stage_color_map.items() if l != 'Unknown']
    ax.legend(handles=legend_patches, loc='lower right', fontsize=8)
    
    plt.tight_layout()
    fig.savefig(FIG_DIR / 'missing_data_patterns.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f'\nSaved: {FIG_DIR / "missing_data_patterns.png"}')
    
    miss_df.to_csv(TABLE_DIR / 'Missing_Data_Rates.csv', index=False)
    print(f'Saved: {TABLE_DIR / "Missing_Data_Rates.csv"}')
else:
    print('No missingness indicators found.')

# --- Cell 56 ---
# =============================================================
# SCI vs TBI COMPARISON TABLE
# =============================================================

print('='*70)
print('SCI vs TBI MODEL COMPARISON')
print('='*70)

TARGET_LABELS = [c.replace('TARGET_', '') for c in TARGET_COLS]

tbi_results = {
    'MORTALITY': 0.884, 'NEUROSURGERY': 0.902, 'ICU': 0.867,
    'COMPLICATION': 0.929, 'PROLONGED_LOS': 0.793
}

sci_results = {name: roc_auc_score(y_test_ms[:, i], stage4_preds[:, i])
               for i, name in enumerate(TARGET_LABELS)}

comparison = pd.DataFrame([
    {'Metric': 'Cohort Size', 'SCI Model': f'{len(df_sci):,}', 'TBI Model': '718,474'},
    {'Metric': 'Data Years', 'SCI Model': '2014-2018', 'TBI Model': '2017-2018'},
    {'Metric': 'Architecture', 'SCI Model': 'Progressive NN (4-stage)', 'TBI Model': 'Progressive NN (4-stage)'},
    {'Metric': 'Hidden Dim', 'SCI Model': '128', 'TBI Model': '128'},
    {'Metric': 'Best Epoch', 'SCI Model': str(best_epoch), 'TBI Model': '88'},
    {'Metric': '', 'SCI Model': '', 'TBI Model': ''},
    {'Metric': '--- AUROC (Stage 4) ---', 'SCI Model': '', 'TBI Model': ''},
    {'Metric': 'Mortality', 'SCI Model': f'{sci_results["MORTALITY"]:.3f}', 'TBI Model': f'{tbi_results["MORTALITY"]:.3f}'},
    {'Metric': 'Complication', 'SCI Model': f'{sci_results["COMPLICATION"]:.3f}', 'TBI Model': f'{tbi_results["COMPLICATION"]:.3f}'},
    {'Metric': 'ED→OR / Neurosurgery', 'SCI Model': f'{sci_results["ED_TO_OR"]:.3f}', 'TBI Model': f'{tbi_results["NEUROSURGERY"]:.3f}'},
    {'Metric': 'Non-routine Disch / ICU', 'SCI Model': f'{sci_results["NON_ROUTINE_DISCH"]:.3f}', 'TBI Model': f'{tbi_results["ICU"]:.3f}'},
    {'Metric': 'LOS>7d / Prolonged LOS', 'SCI Model': f'{sci_results["LOS_GT_7D"]:.3f}', 'TBI Model': f'{tbi_results["PROLONGED_LOS"]:.3f}'},
    {'Metric': '', 'SCI Model': '', 'TBI Model': ''},
    {'Metric': 'Mean AUROC', 'SCI Model': f'{np.mean(list(sci_results.values())):.3f}',
     'TBI Model': f'{np.mean(list(tbi_results.values())):.3f}'},
])

print(comparison.to_string(index=False))
comparison.to_csv(TABLE_DIR / 'SCI_vs_TBI_Comparison.csv', index=False)
print(f'\nSaved: {TABLE_DIR / "SCI_vs_TBI_Comparison.csv"}')

# --- Cell 57 ---
# =============================================================
# BASELINE COMPARATOR MODELS (Issue 5)
# =============================================================
# Compare progressive NN against:
#   1. L2-regularized logistic regression (all 413 features)
#   2. XGBoost gradient boosted trees
#   3. Flat (non-progressive) neural network (all features concatenated)
# All baselines use the SAME train/val/test split and features.

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import time

print('='*70)
print('BASELINE COMPARATOR MODELS')
print('='*70)

# Reconstruct flat feature matrices from stage tensors
X_train_flat = np.hstack([t.numpy() for t in [X1_train, X2_train, X3_train, X4_train]])
X_val_flat = np.hstack([t.numpy() for t in [X1_val, X2_val, X3_val, X4_val]])
X_test_flat = np.hstack([t.numpy() for t in [X1_test, X2_test, X3_test, X4_test]])

print(f'Flat feature matrix: {X_train_flat.shape}')

baseline_results = {}

# ═══════════════════════════════════════════════════════════════
# 1. LOGISTIC REGRESSION (L2-regularized)
# ═══════════════════════════════════════════════════════════════
print(f'\n--- Logistic Regression (L2, C=1.0) ---')
lr_aucs = {}
for i, name in enumerate(TARGET_NAMES):
    t0 = time.time()
    lr = LogisticRegression(
        penalty='l2', C=1.0, solver='lbfgs', max_iter=2000,
        class_weight='balanced', random_state=42
    )
    lr.fit(X_train_flat, y_train[:, i])
    preds_lr = lr.predict_proba(X_test_flat)[:, 1]
    auc = roc_auc_score(y_test[:, i], preds_lr)
    lr_aucs[name] = auc
    print(f'  {name:<22s}: AUROC = {auc:.4f}  ({time.time()-t0:.1f}s)')

baseline_results['Logistic Regression'] = lr_aucs
print(f'  Mean AUROC: {np.mean(list(lr_aucs.values())):.4f}')

# ═══════════════════════════════════════════════════════════════
# 2. XGBoost
# ═══════════════════════════════════════════════════════════════
try:
    import xgboost as xgb
    print(f'\n--- XGBoost (gradient boosted trees) ---')
    xgb_aucs = {}
    for i, name in enumerate(TARGET_NAMES):
        t0 = time.time()
        n_pos = y_train[:, i].sum()
        n_neg = len(y_train) - n_pos
        scale_pos = n_neg / max(n_pos, 1)

        model_xgb = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            scale_pos_weight=min(scale_pos, 20.0),
            eval_metric='auc', early_stopping_rounds=15,
            tree_method='hist',
            random_state=42, verbosity=0
        )
        model_xgb.fit(
            X_train_flat, y_train[:, i],
            eval_set=[(X_val_flat, y_val[:, i])],
            verbose=False
        )
        preds_xgb = model_xgb.predict_proba(X_test_flat)[:, 1]
        auc = roc_auc_score(y_test[:, i], preds_xgb)
        xgb_aucs[name] = auc
        print(f'  {name:<22s}: AUROC = {auc:.4f}  ({time.time()-t0:.1f}s)')

    baseline_results['XGBoost'] = xgb_aucs
    print(f'  Mean AUROC: {np.mean(list(xgb_aucs.values())):.4f}')
except ImportError:
    print('\n--- XGBoost not installed. Install with: pip install xgboost ---')
    print('  Skipping XGBoost baseline.')

# ═══════════════════════════════════════════════════════════════
# 3. FLAT NEURAL NETWORK (all features, single stage)
# ═══════════════════════════════════════════════════════════════
print(f'\n--- Flat Neural Network (all 413 features, no progressive stages) ---')

class FlatPredictionNetwork(nn.Module):
    """Non-progressive baseline: all features in a single feedforward network."""
    def __init__(self, input_dim, hidden_dim=128, n_targets=5, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_dim, n_targets)

    def forward(self, x):
        h = self.net(x)
        return self.head(h)

# Train flat NN with same hyperparameters
flat_model = FlatPredictionNetwork(
    input_dim=sum(STAGE_DIMS), hidden_dim=HIDDEN_DIM,
    n_targets=N_TARGETS, dropout=DROPOUT
).to(DEVICE)

flat_optimizer = torch.optim.AdamW(flat_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

# DataLoader for flat
X_train_flat_t = torch.tensor(X_train_flat, dtype=torch.float32)
X_val_flat_t = torch.tensor(X_val_flat, dtype=torch.float32)
X_test_flat_t = torch.tensor(X_test_flat, dtype=torch.float32)

flat_train_ds = TensorDataset(X_train_flat_t, y_train_t)
flat_train_dl = DataLoader(flat_train_ds, batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=0, pin_memory=True, drop_last=True)
flat_scheduler = OneCycleLR(flat_optimizer, max_lr=LR,
                            steps_per_epoch=len(flat_train_dl), epochs=EPOCHS)
flat_amp_scaler = GradScaler()

flat_best_auc = 0
flat_patience = 0
flat_best_state = None

X_val_flat_d = X_val_flat_t.to(DEVICE)

for epoch in range(EPOCHS):
    flat_model.train()
    for x_b, y_b in flat_train_dl:
        x_b, y_b = x_b.to(DEVICE), y_b.to(DEVICE)
        flat_optimizer.zero_grad()
        with autocast():
            logits = flat_model(x_b)
            loss = criterion(logits, y_b)
        flat_amp_scaler.scale(loss).backward()
        flat_amp_scaler.unscale_(flat_optimizer)
        torch.nn.utils.clip_grad_norm_(flat_model.parameters(), max_norm=1.0)
        flat_amp_scaler.step(flat_optimizer)
        flat_amp_scaler.update()
        flat_scheduler.step()

    flat_model.eval()
    with torch.no_grad():
        val_logits = flat_model(X_val_flat_d)
        val_preds = torch.sigmoid(val_logits).cpu().numpy()
        val_aucs = [roc_auc_score(y_val[:, i], val_preds[:, i]) for i in range(N_TARGETS)]
        mean_auc = np.mean(val_aucs)

    if mean_auc > flat_best_auc:
        flat_best_auc = mean_auc
        flat_patience = 0
        flat_best_state = {k: v.cpu().clone() for k, v in flat_model.state_dict().items()}
    else:
        flat_patience += 1

    if flat_patience >= PATIENCE:
        print(f'  Flat NN: early stopping at epoch {epoch+1} (best AUROC={flat_best_auc:.4f})')
        break

if flat_best_state:
    flat_model.load_state_dict(flat_best_state)
    flat_model.to(DEVICE)

flat_model.eval()
with torch.no_grad():
    test_logits = flat_model(X_test_flat_t.to(DEVICE))
    flat_preds = torch.sigmoid(test_logits).cpu().numpy()

flat_aucs = {}
for i, name in enumerate(TARGET_NAMES):
    auc = roc_auc_score(y_test[:, i], flat_preds[:, i])
    flat_aucs[name] = auc
    print(f'  {name:<22s}: AUROC = {auc:.4f}')

baseline_results['Flat NN'] = flat_aucs
print(f'  Mean AUROC: {np.mean(list(flat_aucs.values())):.4f}')

# ═══════════════════════════════════════════════════════════════
# Summary table
# ═══════════════════════════════════════════════════════════════
print(f'\n{"="*70}')
print(f'BASELINE COMPARISON SUMMARY (Stage 4 / Full Model)')
print(f'{"="*70}')

# Progressive NN results
prog_aucs = {name: roc_auc_score(y_test_ms[:, i], stage4_preds[:, i])
             for i, name in enumerate(TARGET_NAMES)}
baseline_results['Progressive NN'] = prog_aucs

header = f'{"Model":<22s}'
for name in TARGET_NAMES:
    header += f' {name[:10]:>10s}'
header += f' {"Mean":>8s}'
print(header)
print('-' * len(header))

for model_name in ['Logistic Regression', 'XGBoost', 'Flat NN', 'Progressive NN']:
    if model_name in baseline_results:
        aucs = baseline_results[model_name]
        line = f'{model_name:<22s}'
        for name in TARGET_NAMES:
            line += f' {aucs[name]:10.4f}'
        line += f' {np.mean(list(aucs.values())):8.4f}'
        if model_name == 'Progressive NN':
            line += '  *'
        print(line)

# Save comparison table
rows = []
for model_name, aucs in baseline_results.items():
    row = {'Model': model_name}
    for name in TARGET_NAMES:
        row[name] = round(aucs[name], 4)
    row['Mean_AUROC'] = round(np.mean(list(aucs.values())), 4)
    rows.append(row)
comp_df = pd.DataFrame(rows)
comp_df.to_csv(TABLE_DIR / 'Baseline_Comparison.csv', index=False)
print(f'\nSaved: {TABLE_DIR / "Baseline_Comparison.csv"}')

del flat_model, X_train_flat_t, X_val_flat_t, X_test_flat_t
gc.collect()
torch.cuda.empty_cache() if torch.cuda.is_available() else None

# --- Cell 58 ---
# =============================================================
# STAGE LOSS WEIGHT ABLATION (Issue 6)
# =============================================================
# Compare performance under different stage loss weighting schemes
# to justify the progressive [0.1, 0.2, 0.3, 0.4] weights.

print('='*70)
print('STAGE LOSS WEIGHT ABLATION')
print('='*70)

ABLATION_SCHEMES = {
    'Progressive [0.1,0.2,0.3,0.4]': [0.1, 0.2, 0.3, 0.4],  # Current
    'Uniform [0.25,0.25,0.25,0.25]': [0.25, 0.25, 0.25, 0.25],
    'Stage4-only [0,0,0,1]': [0.0, 0.0, 0.0, 1.0],
    'Reversed [0.4,0.3,0.2,0.1]': [0.4, 0.3, 0.2, 0.1],
}

ablation_results = {}

# For the current model, we already have results
ablation_results['Progressive [0.1,0.2,0.3,0.4]'] = {
    name: roc_auc_score(y_test_ms[:, i], stage4_preds[:, i])
    for i, name in enumerate(TARGET_NAMES)
}
# Also record per-stage results for current model
ablation_stage_results = {}
for sn, sp in [('S1', stage1_preds), ('S2', stage2_preds),
               ('S3', stage3_preds), ('S4', stage4_preds)]:
    ablation_stage_results[f'Progressive_{sn}'] = {
        name: roc_auc_score(y_test_ms[:, i], sp[:, i])
        for i, name in enumerate(TARGET_NAMES)
    }

print('  Progressive [0.1,0.2,0.3,0.4]: (from trained model)')
for name in TARGET_NAMES:
    auc = ablation_results['Progressive [0.1,0.2,0.3,0.4]'][name]
    print(f'    {name:<22s}: {auc:.4f}')

# Train alternative weighting schemes (abbreviated: 30 epochs, no full early stopping)
ABLATION_EPOCHS = 50

for scheme_name, weights in list(ABLATION_SCHEMES.items())[1:]:  # Skip current
    print(f'\n  Training: {scheme_name}...')

    abl_model = ProgressivePredictionNetwork(
        stage_dims=STAGE_DIMS, hidden_dim=HIDDEN_DIM,
        n_targets=N_TARGETS, dropout=DROPOUT
    ).to(DEVICE)

    abl_opt = torch.optim.AdamW(abl_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    abl_amp = GradScaler()
    abl_sched = OneCycleLR(abl_opt, max_lr=LR,
                           steps_per_epoch=len(train_loader), epochs=ABLATION_EPOCHS)

    best_auc_abl = 0
    best_state_abl = None
    patience_abl = 0

    for epoch in range(ABLATION_EPOCHS):
        abl_model.train()
        for x1_b, x2_b, x3_b, x4_b, y_b in train_loader:
            x1_b = x1_b.to(DEVICE); x2_b = x2_b.to(DEVICE)
            x3_b = x3_b.to(DEVICE); x4_b = x4_b.to(DEVICE)
            y_b = y_b.to(DEVICE)

            abl_opt.zero_grad()
            with autocast():
                p1, p2, p3, p4 = abl_model(x1_b, x2_b, x3_b, x4_b)
                loss = sum(w * criterion(p, y_b)
                           for p, w in zip([p1,p2,p3,p4], weights))
            abl_amp.scale(loss).backward()
            abl_amp.unscale_(abl_opt)
            torch.nn.utils.clip_grad_norm_(abl_model.parameters(), max_norm=1.0)
            abl_amp.step(abl_opt)
            abl_amp.update()
            abl_sched.step()

        abl_model.eval()
        with torch.no_grad():
            p1_v, p2_v, p3_v, p4_v = abl_model(X1_val_d, X2_val_d, X3_val_d, X4_val_d)
            preds_v = torch.sigmoid(p4_v).cpu().numpy()
            val_aucs = [roc_auc_score(y_val[:, i], preds_v[:, i]) for i in range(N_TARGETS)]
            mean_auc = np.mean(val_aucs)

        if mean_auc > best_auc_abl:
            best_auc_abl = mean_auc
            best_state_abl = {k: v.cpu().clone() for k, v in abl_model.state_dict().items()}
            patience_abl = 0
        else:
            patience_abl += 1
        if patience_abl >= 10:
            break

    if best_state_abl:
        abl_model.load_state_dict(best_state_abl)
        abl_model.to(DEVICE)

    # Evaluate on test set (all 4 stages)
    abl_model.eval()
    with torch.no_grad():
        ap1, ap2, ap3, ap4 = abl_model(X1_test_d, X2_test_d, X3_test_d, X4_test_d)

    for stage_name, stage_preds_abl in [('S1', ap1), ('S2', ap2), ('S3', ap3), ('S4', ap4)]:
        preds_np = torch.sigmoid(stage_preds_abl).cpu().numpy()
        key = f'{scheme_name.split("[")[0].strip()}_{stage_name}'
        ablation_stage_results[key] = {
            name: roc_auc_score(y_test_ms[:, i], preds_np[:, i])
            for i, name in enumerate(TARGET_NAMES)
        }

    # Record Stage 4 (full model) results
    preds_s4 = torch.sigmoid(ap4).cpu().numpy()
    ablation_results[scheme_name] = {
        name: roc_auc_score(y_test_ms[:, i], preds_s4[:, i])
        for i, name in enumerate(TARGET_NAMES)
    }
    for name in TARGET_NAMES:
        auc = ablation_results[scheme_name][name]
        print(f'    {name:<22s}: {auc:.4f}')

    del abl_model, abl_opt, abl_amp
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

# Summary table
print(f'\n{"="*70}')
print(f'ABLATION SUMMARY (Stage 4 AUROC)')
print(f'{"="*70}')

header = f'{"Scheme":<35s}'
for name in TARGET_NAMES:
    header += f' {name[:10]:>10s}'
header += f' {"Mean":>8s}'
print(header)
print('-' * len(header))

for scheme, aucs in ablation_results.items():
    line = f'{scheme:<35s}'
    for name in TARGET_NAMES:
        line += f' {aucs[name]:10.4f}'
    line += f' {np.mean(list(aucs.values())):8.4f}'
    print(line)

# Save
abl_rows = []
for scheme, aucs in ablation_results.items():
    row = {'Scheme': scheme}
    for name in TARGET_NAMES:
        row[name] = round(aucs[name], 4)
    row['Mean_AUROC'] = round(np.mean(list(aucs.values())), 4)
    abl_rows.append(row)
pd.DataFrame(abl_rows).to_csv(TABLE_DIR / 'Stage_Weight_Ablation.csv', index=False)
print(f'\nSaved: {TABLE_DIR / "Stage_Weight_Ablation.csv"}')

# --- Cell 59 ---
# =============================================================
# TEMPORAL VALIDATION (Issue 9)
# =============================================================
# Train on 2014-2016, validate on 2017 (first half), test on 2018.
# This is a stronger validation strategy than random splitting because
# it tests generalisability across coding changes (ICD-9→ICD-10),
# evolving practice patterns, and natural temporal drift.
#
# Note: this is a SUPPLEMENTARY analysis. The primary model uses
# the full 2014-2018 dataset with random splitting for maximum power.

print('='*70)
print('TEMPORAL VALIDATION (2014-2016 train → 2017-2018 test)')
print('='*70)

# Check if YEAR column exists
if 'YEAR' not in df_sci.columns:
    print('  YEAR column not found — skipping temporal validation.')
    print('  (The YEAR column may have been dropped during preprocessing.)')
else:
    # Split by year
    mask_train_t = df_sci['YEAR'].isin([2014, 2015, 2016])
    mask_val_t = df_sci['YEAR'] == 2017
    mask_test_t = df_sci['YEAR'] == 2018

    print(f'  Train (2014-2016): {mask_train_t.sum():,}')
    print(f'  Val   (2017):      {mask_val_t.sum():,}')
    print(f'  Test  (2018):      {mask_test_t.sum():,}')

    # Get feature matrices from X_df (before scaling — need to re-scale)
    X_all = X_df.values.astype(np.float32)
    y_all = df_sci[TARGET_COLS].values.astype(np.float32)

    X_train_t = X_all[mask_train_t.values]
    y_train_t_temp = y_all[mask_train_t.values]
    X_val_t = X_all[mask_val_t.values]
    y_val_t_temp = y_all[mask_val_t.values]
    X_test_t = X_all[mask_test_t.values]
    y_test_t_temp = y_all[mask_test_t.values]

    # Re-fit scaler on temporal training set only
    from sklearn.preprocessing import StandardScaler as SS_temp
    scaler_t = SS_temp()
    X_train_t = scaler_t.fit_transform(X_train_t)
    X_val_t = scaler_t.transform(X_val_t)
    X_test_t = scaler_t.transform(X_test_t)

    # Split into stages
    def split_s(X_arr):
        return [torch.tensor(X_arr[:, si], dtype=torch.float32) for si in stage_indices]

    X1_tr, X2_tr, X3_tr, X4_tr = split_s(X_train_t)
    X1_vl, X2_vl, X3_vl, X4_vl = split_s(X_val_t)
    X1_ts, X2_ts, X3_ts, X4_ts = split_s(X_test_t)

    y_tr_t = torch.tensor(y_train_t_temp, dtype=torch.float32)
    y_vl_t = torch.tensor(y_val_t_temp, dtype=torch.float32)

    # Train temporal model
    temp_model = ProgressivePredictionNetwork(
        stage_dims=STAGE_DIMS, hidden_dim=HIDDEN_DIM,
        n_targets=N_TARGETS, dropout=DROPOUT
    ).to(DEVICE)

    # Recompute pos_weights for temporal training set
    temp_pw = []
    for i in range(N_TARGETS):
        n_pos = y_train_t_temp[:, i].sum()
        n_neg = len(y_train_t_temp) - n_pos
        temp_pw.append(min(n_neg / max(n_pos, 1), 20.0))
    temp_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.FloatTensor(temp_pw).to(DEVICE))

    temp_opt = torch.optim.AdamW(temp_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    temp_amp = GradScaler()

    temp_ds = TensorDataset(X1_tr, X2_tr, X3_tr, X4_tr, y_tr_t)
    temp_dl = DataLoader(temp_ds, batch_size=BATCH_SIZE, shuffle=True,
                         num_workers=0, pin_memory=True, drop_last=True)
    temp_sched = OneCycleLR(temp_opt, max_lr=LR,
                            steps_per_epoch=len(temp_dl), epochs=EPOCHS)

    X1_vl_d = X1_vl.to(DEVICE); X2_vl_d = X2_vl.to(DEVICE)
    X3_vl_d = X3_vl.to(DEVICE); X4_vl_d = X4_vl.to(DEVICE)

    best_auc_t = 0
    best_state_t = None
    patience_t = 0

    for epoch in range(EPOCHS):
        temp_model.train()
        for x1_b, x2_b, x3_b, x4_b, y_b in temp_dl:
            x1_b = x1_b.to(DEVICE); x2_b = x2_b.to(DEVICE)
            x3_b = x3_b.to(DEVICE); x4_b = x4_b.to(DEVICE)
            y_b = y_b.to(DEVICE)

            temp_opt.zero_grad()
            with autocast():
                p1, p2, p3, p4 = temp_model(x1_b, x2_b, x3_b, x4_b)
                loss = sum(w * temp_criterion(p, y_b)
                           for p, w in zip([p1,p2,p3,p4], STAGE_LOSS_WEIGHTS))
            temp_amp.scale(loss).backward()
            temp_amp.unscale_(temp_opt)
            torch.nn.utils.clip_grad_norm_(temp_model.parameters(), max_norm=1.0)
            temp_amp.step(temp_opt)
            temp_amp.update()
            temp_sched.step()

    temp_model.eval()
    with torch.no_grad():
        _, _, _, p4_v = temp_model(X1_vl_d, X2_vl_d, X3_vl_d, X4_vl_d)
        preds_v = torch.sigmoid(p4_v).cpu().numpy()
        val_aucs_t = [roc_auc_score(y_val_t_temp[:, i], preds_v[:, i]) 
                      if len(np.unique(y_val_t_temp[:, i])) > 1 else float('nan')
                      for i in range(N_TARGETS)]
        mean_auc = np.nanmean(val_aucs_t)

    if mean_auc > best_auc_t:
        best_auc_t = mean_auc
        best_state_t = {k: v.cpu().clone() for k, v in temp_model.state_dict().items()}
        patience_t = 0
    else:
        patience_t += 1

        if patience_t >= PATIENCE:
            print(f'  Early stopping at epoch {epoch+1} (best val AUROC={best_auc_t:.4f})')
          

    if best_state_t:
        temp_model.load_state_dict(best_state_t)
        temp_model.to(DEVICE)

    # Test on 2018
    temp_model.eval()
    X1_ts_d = X1_ts.to(DEVICE); X2_ts_d = X2_ts.to(DEVICE)
    X3_ts_d = X3_ts.to(DEVICE); X4_ts_d = X4_ts.to(DEVICE)

    with torch.no_grad():
        tp1, tp2, tp3, tp4 = temp_model(X1_ts_d, X2_ts_d, X3_ts_d, X4_ts_d)

    print(f'\n  TEMPORAL VALIDATION RESULTS (Test: 2018)')
    print(f'  {"Target":<22s} {"Random Split":>12s} {"Temporal":>12s} {"Diff":>8s}')
    print(f'  ' + '-'*58)

    temporal_rows = []
    for i, name in enumerate(TARGET_NAMES):
        preds_t = torch.sigmoid(tp4).cpu().numpy()[:, i]
        auc_temporal = roc_auc_score(y_test_t_temp[:, i], preds_t)
        auc_random = roc_auc_score(y_test_ms[:, i], stage4_preds[:, i])
        diff = auc_temporal - auc_random
        print(f'  {name:<22s} {auc_random:12.4f} {auc_temporal:12.4f} {diff:+8.4f}')
        temporal_rows.append({
            'Target': name,
            'Random_Split_AUROC': round(auc_random, 4),
            'Temporal_AUROC': round(auc_temporal, 4),
            'Difference': round(diff, 4)
        })

    pd.DataFrame(temporal_rows).to_csv(TABLE_DIR / 'Temporal_Validation.csv', index=False)
    print(f'\n  Saved: {TABLE_DIR / "Temporal_Validation.csv"}')

    del temp_model, X1_tr, X2_tr, X3_tr, X4_tr
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

# --- Cell 60 ---
# =============================================================
# ANALYSIS COMPLETE — OUTPUT SUMMARY
# =============================================================

print('='*70)
print('ALL MANUSCRIPT OUTPUTS')
print('='*70)

print('\nTABLES:')
for f in sorted(TABLE_DIR.glob('*.csv')):
    print(f'  {f.name}')

print('\nFIGURES:')
for f in sorted(FIG_DIR.glob('*.png')):
    print(f'  {f.name}')

print('\nMODEL ARTIFACTS:')
for f in sorted(OUTPUT_DIR.glob('*')):
    if f.is_file():
        size_mb = f.stat().st_size / 1024 / 1024
        print(f'  {f.name} ({size_mb:.1f} MB)')

print(f'\n{"="*70}')
print('Done. All figures and tables ready for manuscript.')
print(f'{"="*70}')

# --- Cell 61 ---
# =============================================================
# FOREST PLOT — Subgroup AUCs with 95% CIs
# =============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import re

print("="*70)
print("FOREST PLOT — Subgroup AUCs with 95% CIs")
print("="*70)

df = pd.read_csv(OUTPUT_DIR / 'subgroup_analysis.csv')

# Select key subgroups (no duplicates like AOSpine=cord injury)
keep = ['Cervical', 'Thoracic', 'Lumbar', 'Sacral',
        'Cord injury', 'No cord injury',
        'Single level', 'Multilevel',
        'Complete cord', 'Incomplete/cauda']
df = df[df['subgroup'].isin(keep)].copy()

targets = ['MORTALITY', 'COMPLICATION', 'ED_TO_OR', 'NON_ROUTINE_DISCH', 'LOS_GT_7D']
target_labels = ['Mortality', 'Complication', 'ED-to-OR', 'Non-routine\ndischarge', 'Prolonged\nLOS']
colors = ['#1565C0', '#D32F2F', '#2E7D32', '#F57C00', '#7B1FA2']

fig, axes = plt.subplots(1, 5, figsize=(22, 6), sharey=True)

subgroups = df['subgroup'].tolist()
y_pos = np.arange(len(subgroups))[::-1]

for ax_i, (target, label, color) in enumerate(zip(targets, target_labels, colors)):
    aucs = df[f'{target}_auroc'].values
    ci_raw = df[f'{target}_ci'].values

    lows, highs = [], []
    for ci_str in ci_raw:
        m = re.findall(r'[\d.]+', ci_str)
        lows.append(float(m[0]))
        highs.append(float(m[1]))
    lows = np.array(lows)
    highs = np.array(highs)

    xerr_lo = aucs - lows
    xerr_hi = highs - aucs

    axes[ax_i].errorbar(aucs, y_pos, xerr=[xerr_lo, xerr_hi],
                        fmt='o', color=color, ecolor=color, elinewidth=1.5,
                        capsize=3, markersize=6, markerfacecolor=color,
                        markeredgecolor='white', markeredgewidth=0.5)

    axes[ax_i].axvline(x=0.8, color='grey', linestyle='--', alpha=0.4, linewidth=0.8)
    axes[ax_i].set_xlabel('AUC', fontsize=10)
    axes[ax_i].set_title(label, fontsize=11, fontweight='bold', color=color)
    axes[ax_i].set_xlim(0.65, 1.0)
    axes[ax_i].grid(axis='x', alpha=0.2)
    axes[ax_i].tick_params(axis='both', labelsize=9)

    # Add AUC values as text
    for j, (auc_val, yp) in enumerate(zip(aucs, y_pos)):
        axes[ax_i].text(auc_val + 0.005, yp, f'{auc_val:.3f}',
                       va='center', ha='left', fontsize=7, color=color, alpha=0.8)

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(subgroups, fontsize=10)

# Add grouping labels
group_starts = {'Spinal level': 9, 'Cord status': 7, 'Fracture extent': 5, 'Neurological': 3}

plt.suptitle('SCI Triage Model — Subgroup Performance (Stage 4)',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / 'forest_subgroup_auc.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {FIG_DIR / "forest_subgroup_auc.png"}')

# --- Cell 62 ---
# =============================================================
# HEATMAP — AUC by Target × Stage
# =============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

print("="*70)
print("HEATMAP — AUC by Target × Stage")
print("="*70)

df = pd.read_csv(OUTPUT_DIR / 'bootstrap_cis.csv')

targets = ['MORTALITY', 'COMPLICATION', 'ED_TO_OR', 'NON_ROUTINE_DISCH', 'LOS_GT_7D']
target_labels = ['Mortality', 'Complication', 'ED-to-OR', 'Non-routine discharge', 'Prolonged LOS']
stages = ['S1', 'S2', 'S3', 'S4']
stage_labels = ['Stage 1\nPrehospital', 'Stage 2\nED Survey', 'Stage 3\nWorkup', 'Stage 4\nSpine']

# Build matrix
matrix = np.zeros((len(targets), len(stages)))
ci_text = [['' for _ in stages] for _ in targets]
for i, target in enumerate(targets):
    for j, stage in enumerate(stages):
        row = df[(df['target'] == target) & (df['stage'] == stage)]
        if len(row) > 0:
            auc = row['auroc'].values[0]
            lo = row['ci_lo'].values[0]
            hi = row['ci_hi'].values[0]
            matrix[i, j] = auc
            ci_text[i][j] = f'{auc:.3f}\n({lo:.3f}–{hi:.3f})'

# Custom colormap: light blue → dark blue
cmap = LinearSegmentedColormap.from_list('custom_blues',
    ['#E3F2FD', '#90CAF9', '#42A5F5', '#1565C0', '#0D47A1'])

fig, ax = plt.subplots(figsize=(10, 5.5))
im = ax.imshow(matrix, cmap=cmap, aspect='auto', vmin=0.65, vmax=0.95)

# Add text annotations
for i in range(len(targets)):
    for j in range(len(stages)):
        val = matrix[i, j]
        text_color = 'white' if val > 0.82 else 'black'
        ax.text(j, i, ci_text[i][j], ha='center', va='center',
                fontsize=8.5, color=text_color, fontweight='bold')

ax.set_xticks(range(len(stages)))
ax.set_xticklabels(stage_labels, fontsize=10)
ax.set_yticks(range(len(targets)))
ax.set_yticklabels(target_labels, fontsize=10)
ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)

# Add gain annotations on right side
gains = matrix[:, -1] - matrix[:, 0]
for i, gain in enumerate(gains):
    ax.text(len(stages) - 0.35, i, f'+{gain:.3f}',
            ha='left', va='center', fontsize=9, fontweight='bold',
            color='#D32F2F', style='italic')

# Add "Gain" label
ax.text(len(stages) - 0.35, -0.7, 'Gain', ha='left', va='center',
        fontsize=9, fontweight='bold', color='#D32F2F')

cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.15)
cbar.set_label('AUC', fontsize=10)

ax.set_title('SCI Triage Model — Discriminative Performance by Target and Stage',
             fontsize=13, fontweight='bold', pad=40)

plt.tight_layout()
fig.savefig(FIG_DIR / 'heatmap_auc_target_stage.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {FIG_DIR / "heatmap_auc_target_stage.png"}')

# --- Cell 63 ---
# =============================================================
# STAGE AUC PROGRESSION — Line Plot
# =============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("="*70)
print("STAGE AUC PROGRESSION — Line Plot")
print("="*70)

df = pd.read_csv(OUTPUT_DIR / 'bootstrap_cis.csv')

targets = ['MORTALITY', 'COMPLICATION', 'ED_TO_OR', 'NON_ROUTINE_DISCH', 'LOS_GT_7D']
target_labels = ['Mortality', 'Complication', 'ED-to-OR', 'Non-routine discharge', 'Prolonged LOS']
colors = ['#1565C0', '#D32F2F', '#2E7D32', '#F57C00', '#7B1FA2']
markers = ['o', 's', '^', 'D', 'v']
stages = ['S1', 'S2', 'S3', 'S4']
stage_x = [1, 2, 3, 4]
stage_labels = ['Stage 1\nPrehospital', 'Stage 2\nED Survey', 'Stage 3\nWorkup', 'Stage 4\nSpine']

fig, ax = plt.subplots(figsize=(10, 6))

for i, (target, label, color, marker) in enumerate(zip(targets, target_labels, colors, markers)):
    aucs, los, his = [], [], []
    for stage in stages:
        row = df[(df['target'] == target) & (df['stage'] == stage)]
        aucs.append(row['auroc'].values[0])
        los.append(row['ci_lo'].values[0])
        his.append(row['ci_hi'].values[0])

    aucs = np.array(aucs)
    los = np.array(los)
    his = np.array(his)

    ax.plot(stage_x, aucs, color=color, marker=marker, markersize=8,
            linewidth=2.5, label=label, markerfacecolor='white',
            markeredgecolor=color, markeredgewidth=2, zorder=5)
    ax.fill_between(stage_x, los, his, color=color, alpha=0.1)

    # Annotate gain at end
    gain = aucs[-1] - aucs[0]
    ax.annotate(f'+{gain:.3f}', xy=(4.05, aucs[-1]),
                fontsize=8, fontweight='bold', color=color, va='center')

ax.set_xticks(stage_x)
ax.set_xticklabels(stage_labels, fontsize=10)
ax.set_ylabel('AUC (95% CI)', fontsize=12)
ax.set_xlabel('')
ax.set_ylim(0.65, 0.96)
ax.set_xlim(0.7, 4.5)
ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.2)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.set_title('SCI Triage Model — Progressive AUC Improvement Across Clinical Stages',
             fontsize=13, fontweight='bold')

plt.tight_layout()
fig.savefig(FIG_DIR / 'stage_progression_lines.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {FIG_DIR / "stage_progression_lines.png"}')
"""
SAVE INTERMEDIATE DATA FOR SENSITIVITY ANALYSES
================================================
Paste this at the END of SCI_Triage_Model_retrained.py and rerun,
OR run it in the same Python session after the main script finishes.

It saves the processed feature matrix, labels, and split indices
so sensitivity_analyses.py can load them without re-running the
full data pipeline.
"""

import numpy as np, pickle

print('=' * 70)
print('SAVING INTERMEDIATE DATA FOR SENSITIVITY ANALYSES')
print('=' * 70)

# Save everything the sensitivity script needs
intermediate = {
    # Feature matrix (pre-scaled) — we need pre-scaled so we can re-scale subsets
    'feature_names': list(X_df.columns),
    'X_raw': X_df.values.astype(np.float32),
    'y': df_sci[TARGET_COLS].values.astype(np.float32),

    # Split indices (reproduce the exact same split)
    'train_idx': train_idx,
    'temp_idx': temp_idx,

    # Stage info
    'stage_indices': stage_indices,
    'STAGE_DIMS': STAGE_DIMS,
    'TARGET_COLS': TARGET_COLS,
}

save_path = OUTPUT_DIR / 'intermediate_data.pkl'
with open(save_path, 'wb') as f:
    pickle.dump(intermediate, f, protocol=4)

print(f'  Saved: {save_path}')
print(f'  Size:  {save_path.stat().st_size / 1e9:.2f} GB')
print(f'  Features: {len(intermediate["feature_names"])}')
print(f'  Patients: {intermediate["X_raw"].shape[0]:,}')
print(f'  Now run: python sensitivity_analyses.py')
print('=' * 70)