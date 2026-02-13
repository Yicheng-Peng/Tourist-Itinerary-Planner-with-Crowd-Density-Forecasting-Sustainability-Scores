"""
Step 5.2: TCN (Temporal Convolutional Network) 模型训练
建议5: 引入TCN替代部分Ridge，作为与LSTM的对比实验

架构设计:
  将6个lag特征重组为 (3_channels × 2_timesteps) 张量:
    Ch0: [crowd_index_lag_7,                crowd_index_lag_1]
    Ch1: [global_crowd_median_lag_7,        global_crowd_median_lag_1]
    Ch2: [local_minus_global_median_lag_7,  local_minus_global_median_lag_1]
  TCN通过因果膨胀卷积捕获 lag_7 → lag_1 的时间过渡模式

Inputs:
  result_data/local_features_train_obs.csv

Outputs:
  models/tcn_model.pth
  models/tcn_results.pkl
  models/tcn_scaler.pkl
  figures/fig_tcn_training.png

Usage:
  python step5_2_tcn_model.py
  python step5_2_tcn_model.py --use_exog
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==================== 配置 ====================
DATA_DIR = Path('result_data')
MODEL_DIR = Path('models')
FIG_DIR = Path('figures')
MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# 超参数
NUM_CHANNELS = [32, 32]        # 两个temporal block, 各32 hidden channels
KERNEL_SIZE = 2                # 刚好覆盖 lag_7→lag_1
DROPOUT = 0.2
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 1e-5
EARLY_STOP_PATIENCE = 15
N_FOLDS = 5

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ==================== TCN 架构 ====================

class CausalConv1d(nn.Module):
    """因果卷积: 仅使用当前和过去的时间步"""
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              padding=self.padding, dilation=dilation)

    def forward(self, x):
        out = self.conv(x)
        # 去掉右侧填充，保持因果性
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out


class TemporalBlock(nn.Module):
    """TCN残差块: 两层因果卷积 + 残差连接"""
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout):
        super().__init__()
        self.conv1 = CausalConv1d(in_ch, out_ch, kernel_size, dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        # 残差连接（通道数不同时需要1x1卷积对齐）
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.dropout(out)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNModel(nn.Module):
    """
    Temporal Convolutional Network for crowd density prediction.

    Input:  (batch, in_channels=3, seq_len=2)
    Output: (batch,) — predicted crowd index
    """
    def __init__(self, input_channels=3, num_channels=None, kernel_size=2, dropout=0.2):
        super().__init__()
        if num_channels is None:
            num_channels = [32, 32]

        layers = []
        for i, out_ch in enumerate(num_channels):
            in_ch = input_channels if i == 0 else num_channels[i - 1]
            dilation = 2 ** i
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout))
        self.tcn = nn.Sequential(*layers)

        # 输出头: 取最后时间步 → 全连接
        self.fc1 = nn.Linear(num_channels[-1], 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.drop2 = nn.Dropout(dropout)

        self.fc3 = nn.Linear(32, 1)

    def forward(self, x):
        # x: (batch, channels, seq_len)
        out = self.tcn(x)           # (batch, hidden_ch, seq_len)
        out = out[:, :, -1]         # 取最后时间步 → (batch, hidden_ch)

        out = self.fc1(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.drop1(out)

        out = self.fc2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.drop2(out)

        out = self.fc3(out)
        return out.squeeze()


# ==================== TCN 扩展版（支持 exog） ====================

class TCNModelExog(nn.Module):
    """
    TCN + exogenous features 版本
    TCN处理3×2 lag特征, exog特征通过MLP旁路注入, 拼接后输出
    """
    def __init__(self, input_channels=3, num_channels=None, kernel_size=2,
                 n_exog=0, dropout=0.2):
        super().__init__()
        if num_channels is None:
            num_channels = [32, 32]
        self.n_exog = n_exog

        # TCN主干 (处理lag特征)
        layers = []
        for i, out_ch in enumerate(num_channels):
            in_ch = input_channels if i == 0 else num_channels[i - 1]
            dilation = 2 ** i
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout))
        self.tcn = nn.Sequential(*layers)

        # Exog旁路
        if n_exog > 0:
            self.exog_fc = nn.Sequential(
                nn.Linear(n_exog, 16),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            merge_dim = num_channels[-1] + 16
        else:
            self.exog_fc = None
            merge_dim = num_channels[-1]

        # 输出头
        self.fc1 = nn.Linear(merge_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.drop2 = nn.Dropout(dropout)
        self.fc3 = nn.Linear(32, 1)

    def forward(self, x_lag, x_exog=None):
        out = self.tcn(x_lag)
        out = out[:, :, -1]

        if self.exog_fc is not None and x_exog is not None:
            exog_out = self.exog_fc(x_exog)
            out = torch.cat([out, exog_out], dim=1)

        out = self.fc1(out)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.drop1(out)
        out = self.fc2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.drop2(out)
        out = self.fc3(out)
        return out.squeeze()


# ==================== 训练/评估 ====================

def train_epoch(model, loader, criterion, optimizer, device, use_exog=False):
    model.train()
    total_loss = 0
    for batch in loader:
        if use_exog:
            X_lag, X_exog, y = batch
            X_lag = X_lag.to(device)
            X_exog = X_exog.to(device)
            y = y.to(device)
            pred = model(X_lag, X_exog)
        else:
            X, y = batch
            X = X.to(device)
            y = y.to(device)
            pred = model(X)

        loss = criterion(pred, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, criterion, device, use_exog=False):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            if use_exog:
                X_lag, X_exog, y = batch
                X_lag = X_lag.to(device)
                X_exog = X_exog.to(device)
                y = y.to(device)
                pred = model(X_lag, X_exog)
            else:
                X, y = batch
                X = X.to(device)
                y = y.to(device)
                pred = model(X)

            loss = criterion(pred, y)
            total_loss += loss.item()
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    preds = np.array(all_preds)
    targets = np.array(all_targets)
    metrics = {
        'loss': total_loss / max(len(loader), 1),
        'MAE': float(mean_absolute_error(targets, preds)),
        'RMSE': float(np.sqrt(mean_squared_error(targets, preds))),
        'R2': float(r2_score(targets, preds)),
    }
    return metrics, preds


# ==================== 特征准备 ====================

CORE_LAG_FEATURES = [
    'crowd_index_lag_1', 'crowd_index_lag_7',
    'global_crowd_median_lag_1', 'global_crowd_median_lag_7',
    'local_minus_global_median_lag_1', 'local_minus_global_median_lag_7',
]

EXOG_FEATURES = [
    'is_weekend', 'is_holiday', 'is_holiday_window', 'is_adjusted_workday',
    'dow_sin', 'dow_cos', 'month_sin', 'month_cos',
    'temp_mean', 'precip_sum', 'wind_max',
]


def prepare_tcn_input(X_flat, n_lag=6):
    """
    将 flat 特征重组为 TCN 输入 (batch, 3_channels, 2_timesteps)
    列顺序: [crowd_lag_1, crowd_lag_7, global_lag_1, global_lag_7, diff_lag_1, diff_lag_7]
    → 重排为: [[crowd_lag_7, crowd_lag_1], [global_lag_7, global_lag_1], [diff_lag_7, diff_lag_1]]
    """
    N = X_flat.shape[0]
    # 列索引: 0=crowd_lag_1, 1=crowd_lag_7, 2=global_lag_1, 3=global_lag_7, 4=diff_lag_1, 5=diff_lag_7
    ch0 = np.stack([X_flat[:, 1], X_flat[:, 0]], axis=1)  # [lag7, lag1]
    ch1 = np.stack([X_flat[:, 3], X_flat[:, 2]], axis=1)
    ch2 = np.stack([X_flat[:, 5], X_flat[:, 4]], axis=1)
    return np.stack([ch0, ch1, ch2], axis=1).astype(np.float32)  # (N, 3, 2)


# ==================== K-Fold 训练 ====================

def kfold_train(X_lag_flat, y, exog_flat=None, n_folds=5, max_epochs=EPOCHS):
    use_exog = exog_flat is not None
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X_lag_flat), 1):
        print(f"\n{'='*60}")
        print(f"Fold {fold}/{n_folds}")
        print(f"{'='*60}")

        X_tr_flat, X_val_flat = X_lag_flat[train_idx], X_lag_flat[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # 标准化 lag 特征 (在 flat 空间)
        scaler_lag = StandardScaler()
        X_tr_scaled = scaler_lag.fit_transform(X_tr_flat)
        X_val_scaled = scaler_lag.transform(X_val_flat)

        # 转为 TCN 输入 (N, 3, 2)
        X_tr_tcn = prepare_tcn_input(X_tr_scaled)
        X_val_tcn = prepare_tcn_input(X_val_scaled)

        X_tr_t = torch.FloatTensor(X_tr_tcn)
        X_val_t = torch.FloatTensor(X_val_tcn)
        y_tr_t = torch.FloatTensor(y_tr)
        y_val_t = torch.FloatTensor(y_val)

        if use_exog:
            exog_tr, exog_val = exog_flat[train_idx], exog_flat[val_idx]
            scaler_exog = StandardScaler()
            exog_tr_s = scaler_exog.fit_transform(exog_tr)
            exog_val_s = scaler_exog.transform(exog_val)
            exog_tr_t = torch.FloatTensor(exog_tr_s)
            exog_val_t = torch.FloatTensor(exog_val_s)
            train_ds = TensorDataset(X_tr_t, exog_tr_t, y_tr_t)
            val_ds = TensorDataset(X_val_t, exog_val_t, y_val_t)
            n_exog = exog_flat.shape[1]
        else:
            scaler_exog = None
            train_ds = TensorDataset(X_tr_t, y_tr_t)
            val_ds = TensorDataset(X_val_t, y_val_t)
            n_exog = 0

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        # 创建模型
        if use_exog:
            model = TCNModelExog(
                input_channels=3, num_channels=NUM_CHANNELS,
                kernel_size=KERNEL_SIZE, n_exog=n_exog, dropout=DROPOUT
            ).to(DEVICE)
        else:
            model = TCNModel(
                input_channels=3, num_channels=NUM_CHANNELS,
                kernel_size=KERNEL_SIZE, dropout=DROPOUT
            ).to(DEVICE)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None

        for epoch in range(max_epochs):
            tr_loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE, use_exog)
            val_m, _ = evaluate(model, val_loader, criterion, DEVICE, use_exog)
            scheduler.step(val_m['loss'])

            if val_m['loss'] < best_val_loss:
                best_val_loss = val_m['loss']
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= EARLY_STOP_PATIENCE:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:3d} | Train: {tr_loss:.4f} | "
                      f"Val Loss: {val_m['loss']:.4f} | Val R²: {val_m['R2']:.4f}")

        if best_state:
            model.load_state_dict(best_state)

        tr_m, _ = evaluate(model, train_loader, criterion, DEVICE, use_exog)
        val_m, _ = evaluate(model, val_loader, criterion, DEVICE, use_exog)

        fold_results.append({
            'fold': fold,
            'train_r2': tr_m['R2'], 'train_rmse': tr_m['RMSE'], 'train_mae': tr_m['MAE'],
            'val_r2': val_m['R2'], 'val_rmse': val_m['RMSE'], 'val_mae': val_m['MAE'],
            'model_state': best_state,
            'scaler_lag': scaler_lag,
            'scaler_exog': scaler_exog,
        })
        print(f"\n  Fold {fold} Results:")
        print(f"    Train R²: {tr_m['R2']:.4f} | RMSE: {tr_m['RMSE']:.4f}")
        print(f"    Val R²:   {val_m['R2']:.4f} | RMSE: {val_m['RMSE']:.4f}")

    return fold_results


# ==================== 训练曲线绘图 ====================

def plot_kfold_summary(fold_results, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    folds = [r['fold'] for r in fold_results]
    tr_r2 = [r['train_r2'] for r in fold_results]
    val_r2 = [r['val_r2'] for r in fold_results]
    tr_rmse = [r['train_rmse'] for r in fold_results]
    val_rmse = [r['val_rmse'] for r in fold_results]

    x = np.arange(len(folds))
    w = 0.35

    # R² bar chart
    ax = axes[0]
    ax.bar(x - w/2, tr_r2, w, label='Train R²', color='#8B4876', alpha=0.8)
    ax.bar(x + w/2, val_r2, w, label='Val R²', color='#C490B0', alpha=0.8)
    ax.set_xlabel('Fold')
    ax.set_ylabel('R²')
    ax.set_title('TCN: R² by Fold')
    ax.set_xticks(x)
    ax.set_xticklabels(folds)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    # RMSE bar chart
    ax = axes[1]
    ax.bar(x - w/2, tr_rmse, w, label='Train RMSE', color='#5E2F50', alpha=0.8)
    ax.bar(x + w/2, val_rmse, w, label='Val RMSE', color='#D4A5C7', alpha=0.8)
    ax.set_xlabel('Fold')
    ax.set_ylabel('RMSE')
    ax.set_title('TCN: RMSE by Fold')
    ax.set_xticks(x)
    ax.set_xticklabels(folds)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# ==================== 主流程 ====================

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--use_exog', action='store_true', help='Include exogenous features via MLP bypass')
    ap.add_argument('--n_folds', type=int, default=N_FOLDS)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    args = ap.parse_args()

    n_epochs = args.epochs
    n_folds = args.n_folds

    print("=" * 60)
    print("Step 5.2: TCN Model Training")
    print("=" * 60)
    print(f"Architecture:")
    print(f"  TCN Channels:    {NUM_CHANNELS}")
    print(f"  Kernel Size:     {KERNEL_SIZE}")
    print(f"  Dropout:         {DROPOUT}")
    print(f"  Weight Decay:    {WEIGHT_DECAY}")
    print(f"  Learning Rate:   {LEARNING_RATE}")
    print(f"  Early Stopping:  {EARLY_STOP_PATIENCE}")
    print(f"  K-Fold CV:       {n_folds} folds")
    print(f"  Use Exog:        {args.use_exog}")

    # 1. 加载数据
    print("\n[1/5] Loading training data...")
    train_path = DATA_DIR / 'local_features_train_obs.csv'
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Run Step 2 first.")
    train_df = pd.read_csv(train_path)
    print(f"  ✓ Loaded {len(train_df):,} training samples")

    # 2. 准备特征
    print("\n[2/5] Preparing features...")
    available_lag = [f for f in CORE_LAG_FEATURES if f in train_df.columns]
    if len(available_lag) != 6:
        raise ValueError(f"Expected 6 core lag features, found {len(available_lag)}: {available_lag}")

    y_col = 'y_true' if 'y_true' in train_df.columns else 'crowd_index'
    train_df[y_col] = pd.to_numeric(train_df[y_col], errors='coerce')

    # 处理 exog
    exog_cols = []
    if args.use_exog:
        exog_cols = [c for c in EXOG_FEATURES if c in train_df.columns]
        print(f"  Exog features ({len(exog_cols)}): {exog_cols}")

    all_cols = available_lag + exog_cols + [y_col]
    valid = train_df[all_cols].dropna()
    print(f"  Valid samples: {len(valid):,}")

    X_lag = valid[available_lag].values.astype(np.float32)
    y = valid[y_col].values.astype(np.float32)
    exog = valid[exog_cols].values.astype(np.float32) if exog_cols else None

    print(f"  ✓ Lag input shape: {X_lag.shape}")
    print(f"  ✓ TCN reshape: ({X_lag.shape[0]}, 3_channels, 2_timesteps)")
    if exog is not None:
        print(f"  ✓ Exog shape: {exog.shape}")

    # 3. K-Fold 训练
    print(f"\n[3/5] K-Fold Cross-Validation ({n_folds} folds)...")
    fold_results = kfold_train(X_lag, y, exog_flat=exog, n_folds=n_folds, max_epochs=n_epochs)

    # 汇总
    print("\n" + "=" * 60)
    print("K-Fold Results Summary:")
    print("=" * 60)

    tr_r2 = [r['train_r2'] for r in fold_results]
    val_r2 = [r['val_r2'] for r in fold_results]
    tr_rmse = [r['train_rmse'] for r in fold_results]
    val_rmse = [r['val_rmse'] for r in fold_results]

    print(f"Train R²:   {np.mean(tr_r2):.4f} ± {np.std(tr_r2):.4f}")
    print(f"Val R²:     {np.mean(val_r2):.4f} ± {np.std(val_r2):.4f}")
    print(f"Train RMSE: {np.mean(tr_rmse):.4f} ± {np.std(tr_rmse):.4f}")
    print(f"Val RMSE:   {np.mean(val_rmse):.4f} ± {np.std(val_rmse):.4f}")

    best_idx = int(np.argmax(val_r2))
    best = fold_results[best_idx]
    print(f"\nBest Fold: #{best['fold']}")
    print(f"  Train R²: {best['train_r2']:.4f}  |  Val R²: {best['val_r2']:.4f}")

    # 4. 保存
    print("\n[4/5] Saving model...")

    # 重建最佳模型
    if exog is not None:
        model = TCNModelExog(
            input_channels=3, num_channels=NUM_CHANNELS,
            kernel_size=KERNEL_SIZE, n_exog=exog.shape[1], dropout=DROPOUT
        ).to(DEVICE)
    else:
        model = TCNModel(
            input_channels=3, num_channels=NUM_CHANNELS,
            kernel_size=KERNEL_SIZE, dropout=DROPOUT
        ).to(DEVICE)
    model.load_state_dict(best['model_state'])

    torch.save(model.state_dict(), MODEL_DIR / 'tcn_model.pth')

    with open(MODEL_DIR / 'tcn_scaler.pkl', 'wb') as f:
        pickle.dump({'scaler_lag': best['scaler_lag'],
                     'scaler_exog': best.get('scaler_exog')}, f)

    results = {
        'feature_cols_lag': available_lag,
        'feature_cols_exog': exog_cols,
        'use_exog': args.use_exog,
        'metrics': {
            'train_r2': best['train_r2'],
            'train_rmse': best['train_rmse'],
            'val_r2': best['val_r2'],
            'val_rmse': best['val_rmse'],
            'cv_train_mean': float(np.mean(tr_r2)),
            'cv_train_std': float(np.std(tr_r2)),
            'cv_val_mean': float(np.mean(val_r2)),
            'cv_val_std': float(np.std(val_r2)),
            'cv_val_rmse_mean': float(np.mean(val_rmse)),
            'cv_val_rmse_std': float(np.std(val_rmse)),
        },
        'kfold_results': [{k: v for k, v in r.items() if k != 'model_state'}
                          for r in fold_results],
        'hyperparameters': {
            'num_channels': NUM_CHANNELS,
            'kernel_size': KERNEL_SIZE,
            'dropout': DROPOUT,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
        },
    }
    with open(MODEL_DIR / 'tcn_results.pkl', 'wb') as f:
        pickle.dump(results, f)

    print(f"  ✓ Model:   {MODEL_DIR / 'tcn_model.pth'}")
    print(f"  ✓ Results: {MODEL_DIR / 'tcn_results.pkl'}")
    print(f"  ✓ Scaler:  {MODEL_DIR / 'tcn_scaler.pkl'}")

    # 5. 绘图
    print("\n[5/5] Generating figures...")
    plot_kfold_summary(fold_results, FIG_DIR / 'fig_tcn_kfold_summary.png')

    # 与 Ridge / LSTM 对比
    print("\n" + "=" * 60)
    print("Model Comparison (quick)")
    print("=" * 60)

    tcn_val = results['metrics']['cv_val_mean']
    print(f"  TCN CV Val R²:    {tcn_val:.4f} ± {results['metrics']['cv_val_std']:.4f}")

    try:
        ridge_m = pd.read_csv(DATA_DIR / 'step5_metrics.csv')
        pooled = ridge_m[ridge_m['group'].str.contains('ALL_POIS', na=False)].iloc[0]
        ridge_r2 = pooled['R2_test']
        print(f"  Ridge Test R²:    {ridge_r2:.4f}")
    except Exception:
        ridge_r2 = None
        print("  Ridge: not available")

    try:
        with open(MODEL_DIR / 'lstm_results_optimized.pkl', 'rb') as f:
            lstm_res = pickle.load(f)
        lstm_val = lstm_res['metrics']['cv_val_mean']
        print(f"  LSTM CV Val R²:   {lstm_val:.4f} ± {lstm_res['metrics']['cv_val_std']:.4f}")
    except Exception:
        lstm_val = None
        print("  LSTM: not available")

    print("=" * 60)

    if ridge_r2 is not None and lstm_val is not None:
        models = ['Ridge', 'LSTM', 'TCN']
        r2s = [ridge_r2, lstm_val, tcn_val]
        best_name = models[int(np.argmax(r2s))]
        print(f"\n  Best model: {best_name} (R²={max(r2s):.4f})")
        print(f"  → Run step5_3_model_comparison.py for detailed comparison figures.")

    print("\n✅ TCN Training Complete!")
    return model, results


if __name__ == '__main__':
    main()
