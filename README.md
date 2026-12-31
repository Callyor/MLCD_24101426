# MLCD_24101426 — CIFAR-10 图像分类课程设计

## 1. 项目简介

本项目为机器学习课程设计，任务是在 **CIFAR-10** 数据集上完成端到端的图像分类实验。重点不是单纯把准确率刷高，而是走完一套**规范、可复现、公平比较**的建模流程：数据校验与 EDA → 预处理与数据划分 → 基线模型 → 传统模型与 CNN 对比 → 交叉验证与调参 → 消融实验 → 统一评估与实验记录。

- **数据集**：CIFAR-10，60,000 张 32×32 三通道彩色图像，共 10 个类别（airplane / automobile / bird / cat / deer / dog / frog / horse / ship / truck），官方划分为 50,000 训练 + 10,000 测试，各类样本均衡。
- **任务类型**：10 类多分类。
- **评价指标**：主指标为准确率（accuracy），辅以 macro-F1、混淆矩阵、分类报告等做误差分析。
- **实验主线**：读取与校验 → EDA（类别分布 / 亮度统计 / 类间可分性）→ 预处理流水线 → 训练/验证/测试划分 → 基线与模型对比 → 5 折分层交叉验证与网格调参 → 消融实验 → 测试集一次性评估。

## 2. 已完成的实验内容

| 阶段 | 内容 |
|---|---|
| 数据读取与校验 | 按 pickle 格式读取 `data_batch_1~5`、`test_batch`、`batches.meta`；校验样本数、标签范围、图像形状（CHW 3×32×32）、像素取值范围与缺失情况 |
| EDA-1 | 类别分布统计与各类样例可视化：10 类样本量均衡，不存在类别不平衡，准确率不会被多数类虚高 |
| EDA-2 | 各类图像平均亮度统计，对比色调相近、容易混淆的类别 |
| EDA-3 | 类间可分性线索与 train/test 分布一致性检查：各类样本存在重叠，训练集与测试集整体亮度基本一致 |
| 预处理 | 通用预处理：`float32` + 归一化到 `[0,1]`；标准化流水线（StandardScaler）；标准化 + PCA 降维流水线（保留 95% 方差） |
| 数据划分 | 从原始训练集分层切出训练集 / 验证集，官方测试集全程封存、不参与训练与调参；划分结果固化保存，所有模型复用同一份划分 |
| 基线 | 分层随机 / 多数类 `DummyClassifier` 基线；逻辑回归基线 |
| 模型对比 | 逻辑回归（LogisticRegression）、随机森林（RandomForestClassifier）、CNN（PyTorch SimpleCNN）在同一划分、同一评估函数下比较 |
| 交叉验证与调参 | 统一 5 折分层交叉验证（StratifiedKFold）；逻辑回归、随机森林用 `GridSearchCV` 网格搜索，记录最优参数与 5 折均值±标准差 |
| 消融实验 | A1：LR 是否需要标准化（固定无 PCA）；A2：LR 是否需要 PCA（固定带标准化） |
| 测试集评估 | 最终模型在封存测试集上仅评估一次，输出准确率、混淆矩阵、分类报告与错误样本分析 |
| 实验记录 | 各模型 CV 指标、验证集指标、超参数与结论追加记录到 `experiments/experiment_log.csv` |

## 3. 环境与依赖

- **操作系统**：Windows 10/11（64 位）
- **Python**：3.14.11（Anaconda），conda 环境名 `mlcourse`
- **关键依赖**：见 `requirements.txt`

| 依赖包 | 版本 | 用途 |
|---|---|---|
| numpy | 2.5.4 | 数组与数值计算 |
| pandas | 3.1.0 | 数据整理与统计 |
| matplotlib | 3.11.2 | 曲线、样例图、混淆矩阵等可视化 |
| scikit-learn | 1.9.1 | 传统模型、交叉验证、网格搜索、预处理流水线 |
| joblib | 1.6.0 | 模型与流水线对象序列化 |
| torch | 2.14.1 | CNN 模型定义、训练与推理 |

> 说明：Notebook 中使用了 `from IPython.display import display, HTML`，`IPython` 通常随 Jupyter/ipykernel 一起安装，运行 Notebook 的环境中一般已具备；`requirements.txt` 未单列。代码未使用 Pillow、torchvision、seaborn、tqdm 等其他第三方包。

创建并激活环境：

```bash
conda create -n mlcourse python=3.14 -y
conda activate mlcourse
pip install -r requirements.txt
```

> PyTorch 如需 GPU 版本，按官方命令安装对应 CUDA 版本；无 GPU 时安装 CPU 版本同样可以跑通全部实验，仅 CNN 训练会慢一些。

## 4. 运行步骤

1. 获取数据集：按 `data/README.md` 中的链接下载 CIFAR-10 Python 版压缩包并解压。解压后数据集目录为仓库根目录下的 `cifar-10-batches-py/`，与 `src/config.py` 中 `RAW_DIR` 保持一致；数据集与压缩包均已在 `.gitignore` 中排除，不提交到仓库。

2. 安装依赖（见上一节）。

3. 在仓库根目录启动 Jupyter，再打开 Notebook：

   ```bash
   jupyter lab            # 或 jupyter notebook
   ```

   打开 `notebooks/Untitled.ipynb`，**从上到下顺序执行**。第 1 个单元格负责把工作目录切回仓库根目录，后续路径均为相对根目录的写法（`cifar-10-batches-py/...`、`experiments/experiment_log.csv`、`cnn_best.pt`），因此不要跳过该单元格，否则在 `notebooks/` 目录下运行会找不到文件。

4. 实验记录会追加写入 `experiments/experiment_log.csv`；CNN 最优权重保存为 `cnn_best.pt`，最终权重保存为 `cnn_final.pth`。

5. 如需把各阶段结果按模块汇总到 `src/artifacts/`，在仓库根目录执行：

   ```bash
   python -m src.save_all
   ```

   该命令只读取 Notebook 已产出的权重、实验日志等文件，**不会重新训练，也不会覆盖或修改任何原始文件**。

## 5. 代码模块说明

- **`config.py`**：集中管理随机种子（`SEED = 24101426`，本人学号）、项目路径、类别名、图像形状、划分参数（`TEST_SIZE=0.2`、`CV_FOLDS=5`），其他模块统一从这里取常量，避免硬编码。
- **`data_processing.py`**：封装 CIFAR-10 读取、数据校验、`[0,1]` 归一化、展平、分层划分；支持从已有 `data_split.npz` 加载，或仅凭标签重建划分索引；输出划分摘要与类别分布。
- **`features.py`**：构建标准化 / PCA 特征流水线，提供 fit / transform 分离接口；从已拟合对象中抽取 scaler、PCA 统计量与解释方差，不重跑训练。
- **`models.py`**：组装逻辑回归、随机森林流水线；定义与 Notebook 逐层一致的 `SimpleCNN`（两层 Conv-ReLU-Pool + Flatten + Linear），封装设备选择、权重加载、训练循环与最优权重保存。
- **`evaluate.py`**：统一的 5 折分层交叉验证评估；最终模型在封存测试集上仅评估一次，落盘准确率、混淆矩阵、分类报告等指标；导出 CV 全量明细与 CNN 测试指标。
- **`save_all.py`**：按 data / features / models / metrics 四个模块汇总现有结果，并生成 `manifest.json` 清单。

## 6. 复现与公平性约束

- **固定随机种子**：全流程统一使用 `SEED`，数据划分、交叉验证折、模型初始化均可复现。
- **预处理只在训练折上拟合**：StandardScaler、PCA 等预处理只在训练数据上 `fit`，验证集与测试集只做 `transform`，避免信息泄漏。
- **测试集封存**：调参与选模型只依据训练集交叉验证与验证集；官方测试集仅在最终模型确定后评估一次，不反复跑测试集调参。
- **结果持久化**：数据划分、训练好的模型与权重单独保存（`.npz` / `.pkl` / `.joblib` / `.pt`），Jupyter 内核崩溃后可直接加载继续出图，无需重跑训练。
- **大文件不入库**：数据集、模型权重与训练产物均由 `.gitignore` 排除；需要复现时按 `data/README.md` 重新下载数据后重跑关键单元格即可。
