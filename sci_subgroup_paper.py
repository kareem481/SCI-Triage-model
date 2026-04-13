"""
OPTION A: SCI SUBGROUP ANALYSIS — Separate Paper
=================================================
"Progressive prediction of emergent surgical intervention in acute
spinal cord injury: a staged neural network trained on 38,144 patients"

Target: JNS:Spine / Journal of Neurotrauma

Requires: intermediate_data.pkl (from rebuild_data_only.py)
          + classification data from df_sci

Usage:
  python sci_subgroup_paper.py
"""

import numpy as np, pandas as pd, pickle, sys, gc, time, warnings
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, roc_curve, precision_recall_curve,
                             confusion_matrix)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.amp import GradScaler, autocast

warnings.filterwarnings('ignore')

# ── Config ──────────────────────────────────────────────────────
BASE_PATH = Path(r'C:/Users/akmak/Desktop/PUF')
OUTPUT_DIR = BASE_PATH / 'SCI' / 'SCI_subgroup_output'
TABLE_DIR = OUTPUT_DIR / 'tables'
FIG_DIR = OUTPUT_DIR / 'figures'
for d in [OUTPUT_DIR, TABLE_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Training hyperparams
BATCH_SIZE = 512  # smaller batch for smaller cohort
EPOCHS = 150
LR = 5e-4
WEIGHT_DECAY = 0.01
PATIENCE = 20
HIDDEN_DIM = 128
DROPOUT = 0.3
STAGE_LOSS_WEIGHTS = [0.1, 0.2, 0.3, 0.4]

TARGET_COLS = ['TARGET_MORTALITY', 'TARGET_COMPLICATION', 'TARGET_ED_TO_OR',
               'TARGET_NON_ROUTINE_DISCH', 'TARGET_LOS_GT_7D']
TARGET_NAMES = ['MORTALITY', 'COMPLICATION', 'ED_TO_OR',
                'NON_ROUTINE_DISCH', 'LOS_GT_7D']
N_TARGETS = len(TARGET_COLS)

print('=' * 70)
print('SCI SUBGROUP ANALYSIS — Paper 2')
print('Emergent Surgical Intervention in Acute Spinal Cord Injury')
print('=' * 70)
print(f'  Device: {DEVICE}')
print(f'  Output: {OUTPUT_DIR}')

# ── Load data ───────────────────────────────────────────────────
print('\n' + '=' * 70)
print('LOADING DATA')
print('=' * 70)

pkl_path = BASE_PATH / 'SCI' / 'SCI_output' / 'intermediate_data.pkl'
if not pkl_path.exists():
    print(f'ERROR: {pkl_path} not found.')
    sys.exit(1)

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

feature_names = data['feature_names']
X_all = data['X_raw']
y_all = data['y']
stage_indices = data['stage_indices']
print(f'  Full cohort: {X_all.shape[0]:,} patients, {X_all.shape[1]} features')

# ── Identify SCI patients ──────────────────────────────────────
# Find HAS_CORD_INJURY column in feature matrix
cord_col_idx = feature_names.index('HAS_CORD_INJURY')
sci_mask = X_all[:, cord_col_idx] == 1.0

X_sci = X_all[sci_mask]
y_sci = y_all[sci_mask]
n_sci = X_sci.shape[0]

print(f'  SCI patients: {n_sci:,} ({100*n_sci/X_all.shape[0]:.1f}%)')
print(f'  Target prevalences (SCI cohort):')
for i, name in enumerate(TARGET_NAMES):
    prev = y_sci[:, i].mean()
    n_pos = int(y_sci[:, i].sum())
    print(f'    {name:<25s}: {n_pos:>6,} ({100*prev:.1f}%)')

del X_all, y_all
gc.collect()

# ── Find classification features for subgroup analysis ──────────
# These features are in the feature matrix
subgroup_cols = {}
for col_name in ['HAS_CERVICAL', 'HAS_THORACIC', 'HAS_LUMBAR', 'HAS_SACRAL',
                 'HAS_CORD_INJURY', 'MULTILEVEL']:
    if col_name in feature_names:
        subgroup_cols[col_name] = feature_names.index(col_name)

# Also get N_LEVELS_FRACTURED if available
for col_name in ['N_LEVELS_FRACTURED', 'TBIHIGHESTTOTALGCS']:
    if col_name in feature_names:
        subgroup_cols[col_name] = feature_names.index(col_name)

print(f'\n  Subgroup columns found: {list(subgroup_cols.keys())}')

# ── Train/Val/Test split (SCI-only, 70/15/15) ──────────────────
print('\n' + '=' * 70)
print('SCI COHORT SPLIT')
print('=' * 70)

# Stratify on ED-to-OR (primary outcome)
ed_to_or_idx = TARGET_NAMES.index('ED_TO_OR')
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
for train_idx, temp_idx in splitter.split(X_sci, y_sci[:, ed_to_or_idx].astype(int)):
    X_train_raw = X_sci[train_idx]
    X_temp_raw = X_sci[temp_idx]
    y_train = y_sci[train_idx]
    y_temp = y_sci[temp_idx]

X_val_raw, X_test_raw, y_val, y_test = train_test_split(
    X_temp_raw, y_temp, test_size=0.50, random_state=SEED)

print(f'  Train: {X_train_raw.shape[0]:,} ({100*X_train_raw.shape[0]/n_sci:.1f}%)')
print(f'  Val:   {X_val_raw.shape[0]:,}  ({100*X_val_raw.shape[0]/n_sci:.1f}%)')
print(f'  Test:  {X_test_raw.shape[0]:,}  ({100*X_test_raw.shape[0]/n_sci:.1f}%)')

for i, name in enumerate(TARGET_NAMES):
    print(f'  {name}: train={y_train[:,i].sum():.0f}  '
          f'val={y_val[:,i].sum():.0f}  test={y_test[:,i].sum():.0f}')

# Save test set classification features for subgroup analysis later
test_subgroups = {}
X_test_sci_full = X_sci[temp_idx]  # before val/test split
# We need the test subset specifically
# temp_idx patients were split into val and test
# Replicate the exact split to get test indices
_, test_from_temp, _, _ = train_test_split(
    np.arange(len(X_temp_raw)), y_temp[:, 0], test_size=0.50, random_state=SEED)

for col_name, col_idx in subgroup_cols.items():
    test_subgroups[col_name] = X_test_raw[:, col_idx]

# ── Scale and split stages ──────────────────────────────────────
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_val = scaler.transform(X_val_raw)
X_test = scaler.transform(X_test_raw)

def split_stages(X_arr, indices):
    return [torch.tensor(X_arr[:, si], dtype=torch.float32) for si in indices]

s_train = split_stages(X_train, stage_indices)
s_val = split_stages(X_val, stage_indices)
s_test = split_stages(X_test, stage_indices)

y_train_t = torch.tensor(y_train, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32)

STAGE_DIMS = [len(si) for si in stage_indices]
print(f'\n  Stage dims: {STAGE_DIMS}')

del X_train_raw, X_val_raw, X_temp_raw, X_sci, y_sci
gc.collect()

# ── Model ───────────────────────────────────────────────────────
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


# ── Training ────────────────────────────────────────────────────
print('\n' + '=' * 70)
print(f'TRAINING — SCI-specific progressive NN')
print(f'  {n_sci:,} SCI patients | {EPOCHS} epochs | lr={LR} | batch={BATCH_SIZE}')
print('=' * 70)

model = ProgressivePredictionNetwork(
    STAGE_DIMS, HIDDEN_DIM, N_TARGETS, DROPOUT).to(DEVICE)
print(f'  Parameters: {sum(p.numel() for p in model.parameters()):,}')

# Class weights for SCI cohort
pos_weights = []
for i in range(N_TARGETS):
    n_pos = y_train[:, i].sum()
    n_neg = len(y_train) - n_pos
    pw = min(n_neg / max(n_pos, 1), 20.0)
    pos_weights.append(pw)
    print(f'  {TARGET_NAMES[i]}: pos_weight={pw:.2f} '
          f'(prev={100*n_pos/len(y_train):.1f}%)')

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.FloatTensor(pos_weights).to(DEVICE))
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

dataset = TensorDataset(*s_train, y_train_t)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                    num_workers=0, pin_memory=True, drop_last=True)

from torch.optim.lr_scheduler import OneCycleLR
scheduler = OneCycleLR(optimizer, max_lr=LR,
                       steps_per_epoch=len(loader), epochs=EPOCHS)
amp_scaler = GradScaler('cuda')

s_val_d = [t.to(DEVICE) for t in s_val]

best_val_auc = 0
best_state = None
patience_ctr = 0
best_epoch = 0
t0 = time.time()

for epoch in range(EPOCHS):
    model.train()
    for batch in loader:
        *xb, yb = [b.to(DEVICE) for b in batch]
        optimizer.zero_grad()
        with autocast('cuda'):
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
        vp = model(*s_val_d)
        vp4 = torch.sigmoid(vp[3]).cpu().numpy()
        aucs = [roc_auc_score(y_val[:, i], vp4[:, i]) for i in range(N_TARGETS)]
        mean_auc = np.mean(aucs)

    if mean_auc > best_val_auc:
        best_val_auc = mean_auc
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = epoch + 1
        patience_ctr = 0
    else:
        patience_ctr += 1

    if (epoch + 1) % 10 == 0:
        auc_str = '  '.join(f'{a:.3f}' for a in aucs)
        print(f'  Epoch {epoch+1:3d} | Val AUROC: {mean_auc:.4f} | {auc_str}')

    if patience_ctr >= PATIENCE:
        print(f'\n  Early stopping at epoch {epoch+1} (best={best_epoch})')
        break

model.load_state_dict(best_state)
model.eval()
elapsed = time.time() - t0
print(f'  Training time: {elapsed/60:.1f} min')
print(f'  Best epoch: {best_epoch}, Val AUROC: {best_val_auc:.4f}')

# Save model
torch.save({
    'model_state_dict': model.state_dict(),
    'stage_dims': STAGE_DIMS,
    'target_cols': TARGET_COLS,
    'best_epoch': best_epoch,
    'best_val_auc': best_val_auc,
    'cohort': 'SCI_only',
    'n_patients': n_sci,
}, str(OUTPUT_DIR / 'sci_progressive_model.pt'))

# ── Test evaluation ─────────────────────────────────────────────
print('\n' + '=' * 70)
print('TEST SET EVALUATION')
print('=' * 70)

s_test_d = [t.to(DEVICE) for t in s_test]
with torch.no_grad():
    tp1, tp2, tp3, tp4 = model(*s_test_d)

stage_preds = {
    'S1': torch.sigmoid(tp1).cpu().numpy(),
    'S2': torch.sigmoid(tp2).cpu().numpy(),
    'S3': torch.sigmoid(tp3).cpu().numpy(),
    'S4': torch.sigmoid(tp4).cpu().numpy(),
}

print(f'\n  Test AUROC by Target (SCI cohort, n={len(y_test):,}):')
print(f'  {"Target":<25s} {"S1":>8s} {"S2":>8s} {"S3":>8s} {"S4":>8s} {"Gain":>8s}')
print('  ' + '-' * 60)
results_rows = []
for i, name in enumerate(TARGET_NAMES):
    aucs = {}
    for stage, preds in stage_preds.items():
        aucs[stage] = roc_auc_score(y_test[:, i], preds[:, i])
    gain = aucs['S4'] - aucs['S1']
    print(f'  {name:<25s} {aucs["S1"]:>8.3f} {aucs["S2"]:>8.3f} '
          f'{aucs["S3"]:>8.3f} {aucs["S4"]:>8.3f} {gain:>+8.3f}')
    results_rows.append({
        'target': name,
        'stage1_auroc': aucs['S1'], 'stage2_auroc': aucs['S2'],
        'stage3_auroc': aucs['S3'], 'stage4_auroc': aucs['S4'],
        'gain': gain,
    })

df_results = pd.DataFrame(results_rows)
mean_s4 = df_results['stage4_auroc'].mean()
mean_s1 = df_results['stage1_auroc'].mean()
print(f'  {"Mean":<25s} {mean_s1:>8.3f} {"":>8s} {"":>8s} {mean_s4:>8.3f} {mean_s4-mean_s1:>+8.3f}')
df_results.to_csv(TABLE_DIR / 'SCI_Test_Results.csv', index=False)

# ── AUPRC ───────────────────────────────────────────────────────
print(f'\n  AUPRC (Stage 4):')
for i, name in enumerate(TARGET_NAMES):
    auprc = average_precision_score(y_test[:, i], stage_preds['S4'][:, i])
    prev = y_test[:, i].mean()
    print(f'    {name:<25s}: {auprc:.4f}  (prevalence {100*prev:.1f}%)')

# ── Bootstrap CIs ──────────────────────────────────────────────
print('\n' + '=' * 70)
print('BOOTSTRAP 95% CIs (2000 iterations)')
print('=' * 70)

n_boot = 2000
boot_rows = []
for i, name in enumerate(TARGET_NAMES):
    for stage_name, preds in stage_preds.items():
        boot_aucs = []
        for _ in range(n_boot):
            idx = np.random.choice(len(y_test), len(y_test), replace=True)
            try:
                boot_aucs.append(roc_auc_score(y_test[idx, i], preds[idx, i]))
            except ValueError:
                continue
        ci_lo, ci_hi = np.percentile(boot_aucs, [2.5, 97.5])
        auc = roc_auc_score(y_test[:, i], preds[:, i])
        boot_rows.append({
            'target': name, 'stage': stage_name,
            'auroc': round(auc, 4),
            'ci_lo': round(ci_lo, 4), 'ci_hi': round(ci_hi, 4),
        })
        if stage_name == 'S4':
            print(f'  {name:<25s} {auc:.3f} ({ci_lo:.3f}\u2013{ci_hi:.3f})')

pd.DataFrame(boot_rows).to_csv(TABLE_DIR / 'SCI_Bootstrap_CIs.csv', index=False)

# ── Operating characteristics ───────────────────────────────────
print('\n' + '=' * 70)
print('OPERATING CHARACTERISTICS (Youden optimal, Stage 4)')
print('=' * 70)

oc_rows = []
print(f'  {"Target":<22s} {"Thresh":>7s} {"Sens":>6s} {"Spec":>6s} '
      f'{"PPV":>6s} {"NPV":>6s} {"F1":>6s} {"Events":>7s}')
print('  ' + '-' * 65)

for i, name in enumerate(TARGET_NAMES):
    preds = stage_preds['S4'][:, i]
    fpr, tpr, thresholds = roc_curve(y_test[:, i], preds)
    j_scores = tpr - fpr
    best_j = np.argmax(j_scores)
    thresh = thresholds[best_j]

    pred_labels = (preds >= thresh).astype(int)
    tp = ((pred_labels == 1) & (y_test[:, i] == 1)).sum()
    fp = ((pred_labels == 1) & (y_test[:, i] == 0)).sum()
    fn = ((pred_labels == 0) & (y_test[:, i] == 1)).sum()
    tn = ((pred_labels == 0) & (y_test[:, i] == 0)).sum()

    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = 2 * ppv * sens / max(ppv + sens, 1e-8)
    events = int(tp + fn)

    print(f'  {name:<22s} {thresh:>7.3f} {sens:>6.3f} {spec:>6.3f} '
          f'{ppv:>6.3f} {npv:>6.3f} {f1:>6.3f} {events:>7,}')

    oc_rows.append({
        'target': name, 'threshold': round(thresh, 4),
        'sensitivity': round(sens, 4), 'specificity': round(spec, 4),
        'ppv': round(ppv, 4), 'npv': round(npv, 4), 'f1': round(f1, 4),
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
    })

pd.DataFrame(oc_rows).to_csv(TABLE_DIR / 'SCI_Operating_Characteristics.csv', index=False)

# ── Calibration ─────────────────────────────────────────────────
print('\n' + '=' * 70)
print('CALIBRATION (Stage 4)')
print('=' * 70)

cal_rows = []
for i, name in enumerate(TARGET_NAMES):
    preds = stage_preds['S4'][:, i]
    brier = brier_score_loss(y_test[:, i], preds)
    # Calibration slope and intercept via logistic regression
    from sklearn.linear_model import LogisticRegression as LR_cal
    logit_preds = np.log(np.clip(preds, 1e-7, 1-1e-7) /
                         (1 - np.clip(preds, 1e-7, 1-1e-7)))
    lr = LR_cal(max_iter=1000).fit(logit_preds.reshape(-1, 1), y_test[:, i])
    cal_slope = lr.coef_[0][0]
    cal_intercept = lr.intercept_[0]
    print(f'  {name:<25s} slope={cal_slope:.3f}  intercept={cal_intercept:.3f}  '
          f'Brier={brier:.4f}')
    cal_rows.append({
        'Target': name, 'Calibration_Slope': round(cal_slope, 4),
        'Calibration_Intercept': round(cal_intercept, 4),
        'Brier_Score': round(brier, 4),
    })

pd.DataFrame(cal_rows).to_csv(TABLE_DIR / 'SCI_Calibration_Metrics.csv', index=False)

# ── Feature importance ──────────────────────────────────────────
print('\n' + '=' * 70)
print('FEATURE IMPORTANCE (Integrated Gradients)')
print('=' * 70)

try:
    from captum.attr import IntegratedGradients

    # Create a wrapper for IG that takes concatenated input
    class ModelWrapper(nn.Module):
        def __init__(self, model, stage_indices, target_idx):
            super().__init__()
            self.model = model
            self.si = stage_indices
            self.target_idx = target_idx

        def forward(self, x):
            x1 = x[:, self.si[0]]
            x2 = x[:, self.si[1]]
            x3 = x[:, self.si[2]]
            x4 = x[:, self.si[3]]
            _, _, _, p4 = self.model(x1, x2, x3, x4)
            return p4[:, self.target_idx:self.target_idx+1]

    # Subsample for efficiency
    n_ig = min(2000, len(X_test))
    ig_idx = np.random.choice(len(X_test), n_ig, replace=False)
    X_ig = torch.tensor(X_test[ig_idx], dtype=torch.float32).to(DEVICE)

    fi_rows = []
    for t_idx, t_name in enumerate(TARGET_NAMES):
        wrapper = ModelWrapper(model, stage_indices, t_idx).to(DEVICE)
        wrapper.eval()
        ig = IntegratedGradients(wrapper)
        attrs = ig.attribute(X_ig, n_steps=50).cpu().numpy()
        mean_attrs = np.abs(attrs).mean(axis=0)

        # Map to feature names and stages
        feature_attrs = []
        for j, attr_val in enumerate(mean_attrs):
            # Determine stage
            stage = 'Unknown'
            for s_idx, si in enumerate(stage_indices):
                if j in si:
                    stage = f'S{s_idx+1}'
                    break
            feature_attrs.append((feature_names[j], stage, attr_val))

        feature_attrs.sort(key=lambda x: x[2], reverse=True)
        for rank, (fname, fstage, fattr) in enumerate(feature_attrs[:15], 1):
            fi_rows.append({
                'Target': t_name, 'Rank': rank,
                'Feature': fname, 'Stage': fstage,
                'Mean |Attribution|': round(fattr, 4),
            })

        top3 = ', '.join(f'{fa[0]}({fa[2]:.3f})' for fa in feature_attrs[:3])
        print(f'  {t_name}: {top3}')

    pd.DataFrame(fi_rows).to_csv(TABLE_DIR / 'SCI_Feature_Importance.csv', index=False)
    print('  Saved.')

except ImportError:
    print('  Captum not available, skipping IG.')

# ── Subgroup analysis ───────────────────────────────────────────
print('\n' + '=' * 70)
print('SUBGROUP ANALYSIS')
print('=' * 70)

sg_rows = []
for sg_name, sg_vals in test_subgroups.items():
    if sg_name == 'HAS_CORD_INJURY':
        continue  # all are 1 in this cohort

    unique_vals = sorted(np.unique(sg_vals[~np.isnan(sg_vals)]))
    if len(unique_vals) > 5:
        continue  # skip continuous

    for val in unique_vals:
        mask = sg_vals == val
        n_sub = mask.sum()
        if n_sub < 50:
            continue

        label = f'{sg_name}={int(val)}'
        row = {'subgroup': label, 'n': int(n_sub)}

        for i, name in enumerate(TARGET_NAMES):
            try:
                auc = roc_auc_score(y_test[mask, i], stage_preds['S4'][mask, i])
                n_events = int(y_test[mask, i].sum())
                row[f'{name}_auroc'] = round(auc, 4)
                row[f'{name}_events'] = n_events
            except ValueError:
                row[f'{name}_auroc'] = np.nan
                row[f'{name}_events'] = 0

        sg_rows.append(row)
        aurocs = [row.get(f'{n}_auroc', 0) for n in TARGET_NAMES]
        auroc_str = '  '.join(f'{a:.3f}' if not np.isnan(a) else '  N/A' for a in aurocs)
        print(f'  {label:<30s} n={n_sub:>5,}  {auroc_str}')

pd.DataFrame(sg_rows).to_csv(TABLE_DIR / 'SCI_Subgroup_Analysis.csv', index=False)

# ── Baseline comparisons ───────────────────────────────────────
print('\n' + '=' * 70)
print('BASELINE COMPARISONS')
print('=' * 70)

# Logistic regression
print('  Training Logistic Regression...')
lr_aucs = {}
for i, name in enumerate(TARGET_NAMES):
    lr = LogisticRegression(max_iter=1000, C=1.0, penalty='l2', random_state=SEED)
    lr.fit(X_train, y_train[:, i])
    lr_pred = lr.predict_proba(X_test)[:, 1]
    lr_aucs[name] = roc_auc_score(y_test[:, i], lr_pred)
lr_mean = np.mean(list(lr_aucs.values()))
print(f'    Mean AUROC: {lr_mean:.4f}')

# XGBoost
try:
    import xgboost as xgb
    print('  Training XGBoost...')
    xgb_aucs = {}
    for i, name in enumerate(TARGET_NAMES):
        clf = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            use_label_encoder=False, eval_metric='logloss',
            tree_method='hist', device='cuda', random_state=SEED)
        clf.fit(X_train, y_train[:, i])
        xgb_pred = clf.predict_proba(X_test)[:, 1]
        xgb_aucs[name] = roc_auc_score(y_test[:, i], xgb_pred)
    xgb_mean = np.mean(list(xgb_aucs.values()))
    print(f'    Mean AUROC: {xgb_mean:.4f}')
except ImportError:
    xgb_aucs = {n: np.nan for n in TARGET_NAMES}
    xgb_mean = np.nan
    print('    XGBoost not available.')

# Progressive NN (already have results)
pnn_aucs = {name: roc_auc_score(y_test[:, i], stage_preds['S4'][:, i])
             for i, name in enumerate(TARGET_NAMES)}
pnn_mean = np.mean(list(pnn_aucs.values()))

# Print comparison
print(f'\n  {"Model":<25s}', end='')
for n in TARGET_NAMES:
    print(f' {n[:10]:>10s}', end='')
print(f' {"Mean":>8s}')
print('  ' + '-' * 80)

for model_name, model_aucs, model_mean in [
    ('Logistic Regression', lr_aucs, lr_mean),
    ('XGBoost', xgb_aucs, xgb_mean),
    ('Progressive NN', pnn_aucs, pnn_mean),
]:
    print(f'  {model_name:<25s}', end='')
    for n in TARGET_NAMES:
        print(f' {model_aucs[n]:>10.4f}', end='')
    print(f' {model_mean:>8.4f}')

# Save
baseline_df = pd.DataFrame([
    {'Model': 'Logistic Regression', **lr_aucs, 'Mean_AUROC': lr_mean},
    {'Model': 'XGBoost', **xgb_aucs, 'Mean_AUROC': xgb_mean},
    {'Model': 'Progressive NN', **pnn_aucs, 'Mean_AUROC': pnn_mean},
])
baseline_df.to_csv(TABLE_DIR / 'SCI_Baseline_Comparison.csv', index=False)

# ── Comparison with full-cohort model on SCI subset ─────────────
print('\n' + '=' * 70)
print('COMPARISON: SCI-TRAINED vs FULL-COHORT MODEL (on SCI patients)')
print('=' * 70)
print('  Note: Full-cohort model results from main analysis subgroup table.')
print('  The SCI-specific model may perform differently because it was')
print('  trained exclusively on cord-injured patients.')

# ── Figures ─────────────────────────────────────────────────────
print('\n' + '=' * 70)
print('GENERATING FIGURES')
print('=' * 70)

# Figure: ROC curves by stage for ED-to-OR (primary outcome)
fig, axes = plt.subplots(1, 5, figsize=(25, 5))
colors = ['#bbb', '#888', '#444', '#0066cc']
for i, name in enumerate(TARGET_NAMES):
    ax = axes[i]
    for j, (stage, preds) in enumerate(stage_preds.items()):
        fpr, tpr, _ = roc_curve(y_test[:, i], preds[:, i])
        auc = roc_auc_score(y_test[:, i], preds[:, i])
        ax.plot(fpr, tpr, color=colors[j], label=f'{stage} ({auc:.3f})',
                linewidth=2 if j == 3 else 1)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_xlabel('1 - Specificity')
    if i == 0:
        ax.set_ylabel('Sensitivity')
    ax.legend(fontsize=8, loc='lower right')

plt.suptitle('SCI Subgroup \u2014 ROC Curves by Stage', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / 'sci_roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print('  Saved: sci_roc_curves.png')

# Figure: Stage progression line plot
fig, ax = plt.subplots(figsize=(10, 6))
markers = ['o', 's', '^', 'D', 'v']
stage_labels = ['Stage 1\nPrehospital', 'Stage 2\nED Survey',
                'Stage 3\nWorkup', 'Stage 4\nSpine']
for i, name in enumerate(TARGET_NAMES):
    stage_aucs = [roc_auc_score(y_test[:, i], stage_preds[s][:, i])
                  for s in ['S1', 'S2', 'S3', 'S4']]
    ax.plot(range(4), stage_aucs, marker=markers[i], label=name,
            linewidth=2, markersize=8)
ax.set_xticks(range(4))
ax.set_xticklabels(stage_labels)
ax.set_ylabel('AUC (95% CI)')
ax.legend(loc='lower right')
ax.set_title('SCI Subgroup \u2014 Progressive AUC Improvement', fontweight='bold')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / 'sci_stage_progression.png', dpi=300, bbox_inches='tight')
plt.close()
print('  Saved: sci_stage_progression.png')

# Figure: Calibration plots
fig, axes = plt.subplots(1, 5, figsize=(25, 5))
for i, name in enumerate(TARGET_NAMES):
    ax = axes[i]
    prob_true, prob_pred = calibration_curve(
        y_test[:, i], stage_preds['S4'][:, i], n_bins=10, strategy='uniform')
    ax.plot(prob_pred, prob_true, 'b-o', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_xlabel('Predicted probability')
    if i == 0:
        ax.set_ylabel('Observed frequency')

plt.suptitle('SCI Subgroup \u2014 Calibration (Stage 4)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / 'sci_calibration.png', dpi=300, bbox_inches='tight')
plt.close()
print('  Saved: sci_calibration.png')

# ── Summary ─────────────────────────────────────────────────────
print('\n' + '=' * 70)
print('ALL SCI SUBGROUP ANALYSES COMPLETE')
print('=' * 70)
print(f'\n  Output directory: {OUTPUT_DIR}')
print(f'\n  Tables:')
for f in sorted(TABLE_DIR.glob('*.csv')):
    print(f'    {f.name}')
print(f'\n  Figures:')
for f in sorted(FIG_DIR.glob('*.png')):
    print(f'    {f.name}')
print(f'\n  Model: sci_progressive_model.pt')
print('\n  Key results:')
print(f'    SCI cohort: {n_sci:,} patients')
print(f'    Test set: {len(y_test):,} patients')
print(f'    ED-to-OR (primary): S1={df_results.iloc[2]["stage1_auroc"]:.3f} '
      f'\u2192 S4={df_results.iloc[2]["stage4_auroc"]:.3f}')
print(f'    Mean AUROC (S4): {mean_s4:.3f}')
print(f'    Progressive NN vs XGBoost: {pnn_mean:.3f} vs {xgb_mean:.3f}')
print('=' * 70)
