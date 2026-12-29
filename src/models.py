# -*- coding: utf-8 -*-
"""模型模块：传统模型管线组装 + SimpleCNN 定义、训练与权重管理。

与 Notebook 对应关系：
- 逻辑回归（默认 / 调参）  ←→ cell[22]、cell[24]
- 随机森林                 ←→ cell[25]
- CNN（SimpleCNN + Adam）  ←→ cell[26]

注意：SimpleCNN 的结构与 Notebook 中**逐层一致**，权重文件 cnn_best.pt 的键名是
net.0 / net.3 / net.7，只有在结构完全相同时才能 load_state_dict 成功。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .features import make_feature_pipeline


# ---------------------------------------------------------------- 传统模型
def build_lr_pipeline(C: float = 0.01, use_scaler: bool = True,
                      use_pca: bool = True, seed: int = None):
    """逻辑回归管线（默认超参与调参最优值 C=0.01 一致）。"""
    seed = config.SEED if seed is None else seed
    clf = LogisticRegression(C=C, max_iter=1000, random_state=seed)
    return make_feature_pipeline(use_scaler=use_scaler, use_pca=use_pca, clf=clf, seed=seed)


def build_rf_pipeline(n_estimators: int = 150, max_depth: int = 20,
                      use_scaler: bool = True, use_pca: bool = True,
                      seed: int = None):
    """随机森林管线（默认超参与精搜最优值一致）。"""
    seed = config.SEED if seed is None else seed
    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                 random_state=seed)
    return make_feature_pipeline(use_scaler=use_scaler, use_pca=use_pca, clf=clf, seed=seed)


# ---------------------------------------------------------------- CNN
class SimpleCNN(nn.Module):
    """与 Notebook cell[26] 完全相同的结构：Conv-ReLU-Pool-Conv-ReLU-Pool-Flatten-Linear。"""

    def __init__(self, n_classes: int = config.N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_cnn_weights(model: SimpleCNN, path: Path = None,
                     device: str = "cpu") -> SimpleCNN:
    """加载 cnn_best.pt 的最优权重（先建同结构模型，再 load_state_dict）。"""
    path = Path(path or config.CNN_WEIGHTS)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def train_cnn(x_tr, y_tr, x_val, y_val, lr: float = 1e-3,
              max_epochs: int = 30, batch_size: int = 128,
              seed: int = None, save_path: Path = None,
              device: Optional[str] = None) -> Dict:
    """按 Notebook 的循环训练 SimpleCNN，返回每轮指标并保存最优权重。

    输入 x 需为 (N, 3, 32, 32) 的 float32 数组（即未展平的预处理结果）。
    """
    seed = config.SEED if seed is None else seed
    device = device or get_device()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    ds_tr = TensorDataset(torch.from_numpy(np.asarray(x_tr)), torch.from_numpy(np.asarray(y_tr)).long())
    ds_val = TensorDataset(torch.from_numpy(np.asarray(x_val)), torch.from_numpy(np.asarray(y_val)).long())
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=256, shuffle=False)

    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc, best_epoch = 0.0, 0
    hist = {"train_acc": [], "val_acc": []}
    save_path = Path(save_path or config.CNN_WEIGHTS)

    for epoch in range(1, max_epochs + 1):
        model.train()
        correct, total = 0, 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            pred = torch.argmax(logits, dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
        tr_acc = correct / total

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in dl_val:
                xb, yb = xb.to(device), yb.to(device)
                pred = torch.argmax(model(xb), dim=1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)
        va_acc = correct / total

        hist["train_acc"].append(float(tr_acc))
        hist["val_acc"].append(float(va_acc))
        print(f"Epoch {epoch:2d} | train_acc: {tr_acc:.4f} | val_acc: {va_acc:.4f}")

        if va_acc > best_val_acc:
            best_val_acc, best_epoch = va_acc, epoch
            torch.save(model.state_dict(), save_path)

    hist.update({"best_epoch": best_epoch, "best_val_acc": float(best_val_acc),
                 "epochs": max_epochs, "lr": lr, "device": device})
    return hist


# ---------------------------------------------------------------- 汇总产物
def save_model_summary(out_dir: Path = None) -> Dict[str, str]:
    """把模型阶段的成果按模块落盘：

    - model_registry.json  : 三个模型的身份信息（类型 / 超参 / 来源文件 / 体积）
    - cnn_architecture.txt : CNN 网络结构（层名、输出形状、参数量）
    - cnn_weight_tensors.csv : cnn_best.pt 里每个张量的形状与参数量
    """
    out_dir = Path(out_dir or config.ARTIFACT_MODELS)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    registry = {"seed": config.SEED, "models": []}

    # 1) LR / RF：从 GridSearchCV 产物里取最优超参与分数
    for name, pkl, human in (("logistic_regression", config.GS_LR_PKL, "逻辑回归"),
                             ("random_forest", config.GS_RF_PKL, "随机森林")):
        if not pkl.exists():
            continue
        import joblib
        gs = joblib.load(pkl)
        registry["models"].append({
            "name": name,
            "display_name": human,
            "source_file": pkl.name,
            "source_size_mb": round(pkl.stat().st_size / 1024 / 1024, 1),
            "estimator_chain": " → ".join(type(s).__name__ for _, s in gs.best_estimator_.steps),
            "best_params": {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                            for k, v in gs.best_params_.items()},
            "cv_folds": int(gs.cv.get_n_splits()) if hasattr(gs.cv, "get_n_splits") else None,
            "best_cv_score": float(gs.best_score_),
            "n_candidates": int(len(gs.cv_results_["params"])),
        })

    # 2) 交付模型
    if config.FINAL_MODEL.exists():
        import joblib
        m = joblib.load(config.FINAL_MODEL)
        registry["models"].append({
            "name": "final_model",
            "display_name": "最终交付模型",
            "source_file": config.FINAL_MODEL.name,
            "source_size_mb": round(config.FINAL_MODEL.stat().st_size / 1024 / 1024, 1),
            "estimator_chain": " → ".join(type(s).__name__ for _, s in m.steps),
        })

    # 3) CNN
    if config.CNN_WEIGHTS.exists():
        state = torch.load(config.CNN_WEIGHTS, map_location="cpu")
        model = SimpleCNN()
        try:
            model.load_state_dict(state)
            loadable = True
        except Exception as e:  # noqa: BLE001
            loadable = False
            registry.setdefault("warnings", []).append(f"cnn 权重与结构不匹配: {e}")

        rows = []
        total_params = 0
        for k, v in state.items():
            n = int(np.prod(v.shape))
            total_params += n
            rows.append((k, "x".join(str(s) for s in v.shape), n))
        with open(out_dir / "cnn_weight_tensors.csv", "w", newline="", encoding="utf-8-sig") as f:
            f.write("tensor,shape,num_params\n")
            for k, shp, n in rows:
                f.write(f"{k},{shp},{n}\n")
        written["cnn_weight_tensors.csv"] = str(out_dir / "cnn_weight_tensors.csv")

        arch = ["SimpleCNN (= Notebook cell[26])", ""]
        arch.append(f"{'index':<7}{'layer':<38}{'output shape':<20}{'params'}")
        dummy = torch.zeros(1, 3, 32, 32)
        x = dummy
        for i, layer in enumerate(model.net):
            x = layer(x)
            n_params = sum(p.numel() for p in layer.parameters())
            arch.append(f"{i:<7}{str(layer):<38}{str(tuple(x.shape)):<20}{n_params}")
        arch.append("")
        arch.append(f"总参数量: {total_params:,}")
        (out_dir / "cnn_architecture.txt").write_text("\n".join(arch), encoding="utf-8")
        written["cnn_architecture.txt"] = str(out_dir / "cnn_architecture.txt")

        registry["models"].append({
            "name": "simple_cnn",
            "display_name": "SimpleCNN (PyTorch)",
            "source_file": config.CNN_WEIGHTS.name,
            "source_size_mb": round(config.CNN_WEIGHTS.stat().st_size / 1024 / 1024, 2),
            "total_params": total_params,
            "structure_matches_weight": loadable,
        })

    p = out_dir / "model_registry.json"
    p.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    written["model_registry.json"] = str(p)
    return written
