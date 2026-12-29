# -*- coding: utf-8 -*-
"""全局配置：随机种子、路径、类别名。

所有模块统一从这里取路径，避免硬编码。
Notebook 中原有的 SEED / 逻辑保持不变，本文件只是把同一套常量集中管理。
"""

from pathlib import Path

# ---------------- 随机种子（与 Notebook 中一致：本人学号） ----------------
SEED = 24101426

# ---------------- 目录 ----------------
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"                 # 数据说明目录
RAW_DIR = PROJECT_ROOT / "cifar-10-batches-py"   # 官方 CIFAR-10 pickle 原始数据
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

# 产物输出目录（按模块分子目录）
ARTIFACT_DIR = SRC_DIR / "artifacts"
ARTIFACT_DATA = ARTIFACT_DIR / "data"
ARTIFACT_FEATURES = ARTIFACT_DIR / "features"
ARTIFACT_MODELS = ARTIFACT_DIR / "models"
ARTIFACT_METRICS = ARTIFACT_DIR / "metrics"

# ---------------- 现有产物文件（Notebook 跑出来的结果） ----------------
SPLIT_NPZ = PROJECT_ROOT / "data_split.npz"      # 数据划分存档
GS_LR_PKL = PROJECT_ROOT / "gs_lr_full.pkl"      # LR 网格搜索对象
GS_RF_PKL = PROJECT_ROOT / "gs_rf_full.pkl"      # RF 网格搜索对象
FINAL_MODEL = PROJECT_ROOT / "final_model.joblib"  # 最终交付模型
CNN_WEIGHTS = PROJECT_ROOT / "cnn_best.pt"       # CNN 最优权重
EXPERIMENT_LOG = EXPERIMENTS_DIR / "experiment_log.csv"

# ---------------- 数据常量 ----------------
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
N_CLASSES = 10
IMG_SHAPE = (3, 32, 32)   # CHW
FLAT_DIM = 3 * 32 * 32    # 3072

# 划分参数（与 Notebook cell[17] 完全一致）
TEST_SIZE = 0.2
CV_FOLDS = 5


def ensure_artifact_dirs() -> None:
    """创建所有产物子目录（幂等）。"""
    for d in (ARTIFACT_DATA, ARTIFACT_FEATURES, ARTIFACT_MODELS, ARTIFACT_METRICS):
        d.mkdir(parents=True, exist_ok=True)
