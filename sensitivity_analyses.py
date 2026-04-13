"""
SENSITIVITY ANALYSES — ISS-Excluded & Sparse 10-Feature Models
==============================================================
Run AFTER save_intermediate_data.py has been appended to the main script.

Outputs (saved to SCI_output/tables/):
  - ISS_Excluded_Sensitivity.csv
  - Sparse_Model_Results.csv
"""

import numpy as np, pandas as pd, pickle, sys, gc, time
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import OneCycleLR

# ── Config ──────────────────────────────────────────────────────
BASE_PATH = Path(r'C:/Users/akmak/Desktop/PUF')
OUTPUT_DIR = BASE_PATH / 'SCI' / 'SCI_output'
TABLE_DIR = OUTPUT_DIR / 'tables'
TABLE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Training hyperparams (same as main script)
BATCH_SIZE = 2048
EPOCHS = 100
LR = 1e-3
WEIGHT_DECAY = 0.01
PATIENCE = 15
HIDDEN_DIM = 128
DROPOUT = 0.3
STAGE_LOSS_WEIGHTS = [0.1, 0.2, 0.3, 0.4]

# ── Load saved data ────────────────────────────────────────────
print('=' * 70)
print('LOADING INTERMEDIATE DATA')
print('=' * 70)

pkl_path = OUTPUT_DIR / 'intermediate_data.pkl'
if not pkl_path.exists():
    print(f'ERROR: {pkl_path} not found.')
    print('Run save_intermediate_data.py first (append to main script).')
    sys.exit(1)

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

feature_names = data['feature_names']
X_raw = data['X_raw']
y = data['y']
train_idx = data['train_idx']
temp_idx = data['temp_idx']
stage_indices_orig = data['stage_indices']
TARGET_COLS = data['TARGET_COLS']
N_TARGETS = len(TARGET_COLS)

print(f'  Features: {len(feature_names)}')
print(f'  Patients: {X_raw.shape[0]:,}')
print(f'  Device:   {DEVICE}')

# Reproduce exact train/val/test split
X_train_raw, X_temp_raw = X_raw[train_idx], X_raw[temp_idx]
y_train, y_temp = y[train_idx], y[temp_idx]
X_val_raw, X_test_raw, y_val, y_test = train_test_split(
    X_temp_raw, y_temp, test_size=0.50, random_state=SEED)

print(f'  Train: {X_train_raw.shape[0]:,}  Val: {X_val_raw.shape[0]:,}  Test: {X_test_raw.shape[0]:,}')

del X_raw, X_temp_raw, y_temp
gc.collect()


# ── Model class (same as main script) ──────────────────────────
class ProgressivePredictionNetwork(nn.Module):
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


# ── Training helper ─────────────────────────────────────────────
def train_progressive_model(X_train_s, X_val_s, X_test_s, y_tr, y_va, y_te,
                            stage_idx, label=''):
    """Train a progressive NN and return stage 4 AUROCs on test set."""
    dims = [len(si) for si in stage_idx]

    # Scale
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train_s)
    Xva = scaler.transform(X_val_s)
    Xte = scaler.transform(X_test_s)

    def split(X, idx):
        return [torch.tensor(X[:, si], dtype=torch.float32) for si in idx]

    s_tr = split(Xtr, stage_idx)
    s_va = split(Xva, stage_idx)
    s_te = split(Xte, stage_idx)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)

    # Model
    model = ProgressivePredictionNetwork(dims, HIDDEN_DIM, N_TARGETS, DROPOUT).to(DEVICE)

    # Class weights
    pw = []
    for i in range(N_TARGETS):
        n_pos = y_tr[:, i].sum()
        n_neg = len(y_tr) - n_pos
        pw.append(min(n_neg / max(n_pos, 1), 20.0))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.FloatTensor(pw).to(DEVICE))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    dataset = TensorDataset(*s_tr, y_tr_t)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0, pin_memory=True, drop_last=True)
    scheduler = OneCycleLR(optimizer, max_lr=LR,
                           steps_per_epoch=len(loader), epochs=EPOCHS)
    amp_scaler = GradScaler()

    # Val on GPU
    s_va_d = [t.to(DEVICE) for t in s_va]

    best_auc, best_state, patience_ctr, best_ep = 0, None, 0, 0

    for epoch in range(EPOCHS):
        model.train()
        for batch in loader:
            *xb, yb = [b.to(DEVICE) for b in batch]
            optimizer.zero_grad()
            with autocast():
                preds = model(*xb)
                loss = sum(w * criterion(p, yb)
                           for w, p in zip(STAGE_LOSS_WEIGHTS, preds))
            amp_scaler.scale(loss).backward()
            amp_scaler.step(optimizer)
            amp_scaler.update()
            scheduler.step()

        # Validate
        model.eval()
        with torch.no_grad():
            vp = model(*s_va_d)
            vp4 = torch.sigmoid(vp[3]).cpu().numpy()
            aucs = [roc_auc_score(y_va[:, i], vp4[:, i]) for i in range(N_TARGETS)]
            mean_auc = np.mean(aucs)

        if mean_auc > best_auc:
            best_auc = mean_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_ep = epoch + 1
            patience_ctr = 0
        else:
            patience_ctr += 1
        if patience_ctr >= PATIENCE:
            break

        if (epoch + 1) % 10 == 0:
            auc_str = '  '.join(f'{a:.3f}' for a in aucs)
            print(f'    Epoch {epoch+1:3d} | Val AUROC: {mean_auc:.4f} | {auc_str}')

    model.load_state_dict(best_state)
    model.eval()

    # Test
    s_te_d = [t.to(DEVICE) for t in s_te]
    with torch.no_grad():
        tp = model(*s_te_d)
        # Collect all stages
        results = {}
        for stage_i, preds in enumerate(tp):
            probs = torch.sigmoid(preds).cpu().numpy()
            for i, name in enumerate(TARGET_COLS):
                tgt = name.replace('TARGET_', '')
                results[(tgt, f'S{stage_i+1}')] = roc_auc_score(y_te[:, i], probs[:, i])

    print(f'  {label}: best epoch {best_ep}, val AUROC {best_auc:.4f}')
    return results


# ================================================================
# ANALYSIS 1: ISS-EXCLUDED SENSITIVITY
# ================================================================
print()
print('=' * 70)
print('SENSITIVITY ANALYSIS 1: ISS-EXCLUDED MODEL')
print('=' * 70)

# Identify ISS columns
iss_cols = [i for i, name in enumerate(feature_names)
            if 'ISS' in name.upper() and ('ISS_05' in name or 'ISS98' in name)]
iss_names = [feature_names[i] for i in iss_cols]
print(f'  Dropping {len(iss_cols)} ISS-related features: {iss_names}')

# Remove ISS from stage indices
# ISS features are in Stage 3
iss_set = set(iss_cols)
stage_idx_no_iss = []
for si in stage_indices_orig:
    stage_idx_no_iss.append([idx for idx in si if idx not in iss_set])

dims_no_iss = [len(si) for si in stage_idx_no_iss]
print(f'  Stage dims: {[len(si) for si in stage_indices_orig]} -> {dims_no_iss}')

# Train
t0 = time.time()
results_no_iss = train_progressive_model(
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test,
    stage_idx_no_iss, label='No-ISS')
elapsed = time.time() - t0
print(f'  Training time: {elapsed/60:.1f} min')

# Load original results for comparison
orig_results = pd.read_csv(TABLE_DIR / 'Baseline_Comparison.csv')
orig_row = orig_results[orig_results['Model'] == 'Progressive NN'].iloc[0]

# Build comparison table
targets = ['MORTALITY', 'COMPLICATION', 'ED_TO_OR', 'NON_ROUTINE_DISCH', 'LOS_GT_7D']
rows = []
for tgt in targets:
    full_s3 = None  # we need original S3 AUCs
    full_s4 = orig_row[tgt]
    noiss_s3 = results_no_iss.get((tgt, 'S3'), np.nan)
    noiss_s4 = results_no_iss.get((tgt, 'S4'), np.nan)
    rows.append({
        'Target': tgt,
        'Full_Model_S4': full_s4,
        'No_ISS_S3': round(noiss_s3, 4),
        'No_ISS_S4': round(noiss_s4, 4),
        'Delta_S4': round(noiss_s4 - full_s4, 4),
    })

# Also get original S3 from test_results.csv
orig_stages = pd.read_csv(OUTPUT_DIR / 'test_results.csv')
for row in rows:
    tgt = row['Target']
    orig_s3 = orig_stages.loc[orig_stages['target'] == tgt, 'stage3_auroc'].values[0]
    row['Full_Model_S3'] = round(orig_s3, 4)
    row['Delta_S3'] = round(row['No_ISS_S3'] - orig_s3, 4)

df_iss = pd.DataFrame(rows)
df_iss = df_iss[['Target', 'Full_Model_S3', 'No_ISS_S3', 'Delta_S3',
                  'Full_Model_S4', 'No_ISS_S4', 'Delta_S4']]

# Add mean row
mean_row = {col: df_iss[col].mean() if col != 'Target' else 'Mean'
            for col in df_iss.columns}
df_iss = pd.concat([df_iss, pd.DataFrame([mean_row])], ignore_index=True)

print('\n  ISS-EXCLUDED SENSITIVITY RESULTS')
print('  ' + '-' * 78)
print(f'  {"Target":<22} {"Full S3":>8} {"No-ISS S3":>10} {"ΔS3":>7}  '
      f'{"Full S4":>8} {"No-ISS S4":>10} {"ΔS4":>7}')
print('  ' + '-' * 78)
for _, r in df_iss.iterrows():
    print(f'  {r["Target"]:<22} {r["Full_Model_S3"]:>8.4f} {r["No_ISS_S3"]:>10.4f} '
          f'{r["Delta_S3"]:>+7.4f}  {r["Full_Model_S4"]:>8.4f} {r["No_ISS_S4"]:>10.4f} '
          f'{r["Delta_S4"]:>+7.4f}')

save_path = TABLE_DIR / 'ISS_Excluded_Sensitivity.csv'
df_iss.to_csv(save_path, index=False)
print(f'\n  Saved: {save_path}')


# ================================================================
# ANALYSIS 2: SPARSE 10-FEATURE MODEL
# ================================================================
print()
print('=' * 70)
print('SENSITIVITY ANALYSIS 2: SPARSE 10-FEATURE MODEL')
print('=' * 70)

# Load feature importance to get top 10 across all targets
fi = pd.read_csv(TABLE_DIR / 'Feature_Importance.csv')

# Get unique top features across all targets (union of top-5 per target
# to get ~10 unique features, then take exactly 10 by mean rank)
fi_summary = fi.groupby('Feature').agg(
    mean_attr=('Mean |Attribution|', 'mean'),
    n_targets=('Target', 'nunique'),
    best_rank=('Rank', 'min'),
).sort_values('mean_attr', ascending=False)

top10_features = list(fi_summary.head(10).index)
print(f'  Top 10 features (by mean |attribution| across targets):')
for i, feat in enumerate(top10_features):
    row = fi_summary.loc[feat]
    print(f'    {i+1:2d}. {feat:<40s} mean|attr|={row["mean_attr"]:.4f}  '
          f'appears in {row["n_targets"]}/5 targets')

# Find column indices for these features (including one-hot expansions)
sparse_col_idx = []
for feat in top10_features:
    for j, name in enumerate(feature_names):
        if name == feat or name.startswith(feat + '_'):
            sparse_col_idx.append(j)
            break
    else:
        # Try partial match for one-hot encoded features
        for j, name in enumerate(feature_names):
            if feat in name:
                sparse_col_idx.append(j)
                break

sparse_col_idx = sorted(set(sparse_col_idx))
sparse_names = [feature_names[i] for i in sparse_col_idx]
print(f'\n  Mapped to {len(sparse_col_idx)} columns: {sparse_names}')

# For sparse model: use a simple flat NN (stages don't make sense with 10 features)
class FlatNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, n_targets=5, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_dim, n_targets)

    def forward(self, x):
        return self.head(self.net(x))


def train_flat_model(X_tr, X_va, X_te, y_tr, y_va, y_te, label=''):
    """Train a flat NN and return test AUROCs."""
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xva = scaler.transform(X_va)
    Xte = scaler.transform(X_te)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32).to(DEVICE)
    Xte_t = torch.tensor(Xte, dtype=torch.float32).to(DEVICE)
    ytr_t = torch.tensor(y_tr, dtype=torch.float32)

    model = FlatNN(Xtr.shape[1], HIDDEN_DIM, N_TARGETS, DROPOUT).to(DEVICE)

    pw = []
    for i in range(N_TARGETS):
        n_pos = y_tr[:, i].sum()
        n_neg = len(y_tr) - n_pos
        pw.append(min(n_neg / max(n_pos, 1), 20.0))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.FloatTensor(pw).to(DEVICE))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    dataset = TensorDataset(Xtr_t, ytr_t)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0, pin_memory=True, drop_last=True)
    sched = OneCycleLR(optimizer, max_lr=LR,
                       steps_per_epoch=len(loader), epochs=EPOCHS)
    amp_sc = GradScaler()

    best_auc, best_state, patience_ctr, best_ep = 0, None, 0, 0

    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            with autocast():
                loss = criterion(model(xb), yb)
            amp_sc.scale(loss).backward()
            amp_sc.step(optimizer)
            amp_sc.update()
            sched.step()

        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(Xva_t)).cpu().numpy()
            aucs = [roc_auc_score(y_va[:, i], vp[:, i]) for i in range(N_TARGETS)]
            mean_auc = np.mean(aucs)

        if mean_auc > best_auc:
            best_auc = mean_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_ep = epoch + 1
            patience_ctr = 0
        else:
            patience_ctr += 1
        if patience_ctr >= PATIENCE:
            break

        if (epoch + 1) % 10 == 0:
            auc_str = '  '.join(f'{a:.3f}' for a in aucs)
            print(f'    Epoch {epoch+1:3d} | Val AUROC: {mean_auc:.4f} | {auc_str}')

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tp = torch.sigmoid(model(Xte_t)).cpu().numpy()
        results = {}
        for i, name in enumerate(TARGET_COLS):
            tgt = name.replace('TARGET_', '')
            results[tgt] = roc_auc_score(y_te[:, i], tp[:, i])

    print(f'  {label}: best epoch {best_ep}, val AUROC {best_auc:.4f}')
    return results


# Subset data
X_train_sparse = X_train_raw[:, sparse_col_idx]
X_val_sparse = X_val_raw[:, sparse_col_idx]
X_test_sparse = X_test_raw[:, sparse_col_idx]

t0 = time.time()
results_sparse = train_flat_model(
    X_train_sparse, X_val_sparse, X_test_sparse, y_train, y_val, y_test,
    label='Sparse-10')
elapsed = time.time() - t0
print(f'  Training time: {elapsed/60:.1f} min')

# Build comparison table
rows_sp = []
for tgt in targets:
    full = orig_row[tgt]
    sparse = results_sparse.get(tgt, np.nan)
    rows_sp.append({
        'Target': tgt,
        'Full_Model_S4': full,
        'Sparse_10_AUROC': round(sparse, 4),
        'Delta': round(sparse - full, 4),
    })

df_sparse = pd.DataFrame(rows_sp)
mean_sp = {col: df_sparse[col].mean() if col != 'Target' else 'Mean'
           for col in df_sparse.columns}
df_sparse = pd.concat([df_sparse, pd.DataFrame([mean_sp])], ignore_index=True)

print('\n  SPARSE 10-FEATURE MODEL RESULTS')
print('  ' + '-' * 55)
print(f'  {"Target":<22} {"Full (413 feat)":>14} {"Sparse (10)":>12} {"Delta":>7}')
print('  ' + '-' * 55)
for _, r in df_sparse.iterrows():
    print(f'  {r["Target"]:<22} {r["Full_Model_S4"]:>14.4f} '
          f'{r["Sparse_10_AUROC"]:>12.4f} {r["Delta"]:>+7.4f}')

save_path = TABLE_DIR / 'Sparse_Model_Results.csv'
df_sparse.to_csv(save_path, index=False)
print(f'\n  Saved: {save_path}')

# Also save which features were used
feat_path = TABLE_DIR / 'Sparse_Model_Features.csv'
pd.DataFrame({
    'Rank': range(1, len(top10_features) + 1),
    'Feature': top10_features,
    'Mean_Attribution': [fi_summary.loc[f, 'mean_attr'] for f in top10_features],
    'N_Targets_Top15': [fi_summary.loc[f, 'n_targets'] for f in top10_features],
}).to_csv(feat_path, index=False)
print(f'  Saved: {feat_path}')


print()
print('=' * 70)
print('ALL SENSITIVITY ANALYSES COMPLETE')
print('=' * 70)
print(f'  ISS_Excluded_Sensitivity.csv — for manuscript limitations/sensitivity section')
print(f'  Sparse_Model_Results.csv     — for clinical deployability argument')
print(f'  Sparse_Model_Features.csv    — which 10 features were used')
print('=' * 70)
