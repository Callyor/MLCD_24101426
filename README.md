# MLCD_24101426 — CIFAR-10 图像分类课程设计

## 1. 项目简介

本项目为机器学习课程设计，任务是在 **CIFAR-10** 数据集上完成端到端的图像分类实验，重点不是"把准确率刷高"，而是走完一套**规范、可复现、公平比较**的建模流程。

- **数据集**：CIFAR-10，60,000 张 32×32 三通道彩色图像，10 个类别（airplane / automobile / bird / cat / deer / dog / frog / horse / ship / truck），官方划分为 50,000 训练 + 10,000 测试。
- **实验主线**：数据校验与 EDA → 预处理与数据划分 → 基线模型 → 线性/树模型/CNN 对比 → 交叉验证与调参 → 消融实验 → 统一评估与实验记录。

### 已完成的工作

| 阶段 | 内容 |
|---|---|
| 数据读取与校验 | 按 pickle 格式读取 `data_batch_1~5`、`test_batch`、`batches.meta`；校验样本数、标签范围、图像形状（CHW 3×32×32） |
| EDA-1 | 类别分布统计与各类样例可视化：10 类样本量均衡，无类别不平衡问题，准确率指标不会被多数类虚高 |
| EDA-2 | 各类图像平均亮度统计：automobile / bird / cat / deer / dog / horse 亮度与背景色调相近，属于易混淆类别 |
| EDA-3 | 类间可分性线索与 train/test 分布一致性检查：各类样本严重重叠，训练集与测试集平均亮度基本一致（约 120.7 vs 121.5） |
| 预处理 | 方案一：`float32` + 归一化到 `[0,1]`；方案二：标准化流水线（适合 LR / SVM / KNN）；方案三：标准化 + PCA 降维流水线 |
| 数据划分 | 按训练 / 验证 / 测试三段划分，划分结果固化保存，后续所有模型复用同一份划分 |
| 基线 | 基线1：分层随机 `DummyClassifier`（多数类 / 随机）；基线2：逻辑回归 |
| 模型对比 | 逻辑回归、随机森林、CNN（PyTorch）在同一划分、同一评估函数下比较 |
| 调参 | 逻辑回归网格搜索（`GridSearchCV`）+ 分层 K 折交叉验证，记录最优参数与 5 折均值±标准差 |
| 消融实验 | A1：LR 是否需要标准化（固定无 PCA）；A2：LR 是否需要 PCA（固定带标准化） |
| 公平性约束 | 所有模型统一调用同一评估函数；预处理只在训练折上拟合；测试集仅在最终模型确定后评估一次 |

## 2. 环境配置

- **操作系统**：Windows 10/11（64 位）
- **Python**：3.14.11（Anaconda）
- **虚拟环境**：conda 环境 `mlcourse`
- **关键依赖**：见 `requirements.txt`（numpy 2.5.4 / pandas 3.1.0 / matplotlib 3.11.2 / scikit-learn 1.9.1 / torch 2.14.1+cu126 / joblib 1.6.0）

创建并激活环境：

```bash
conda create -n mlcourse python=3.14 -y
conda activate mlcourse
pip install -r requirements.txt
```

> PyTorch 如需 GPU 版本，按官方命令安装对应 CUDA 版本；无 GPU 时 `pip install torch` 的 CPU 版本同样可跑通全部实验（CNN 训练会慢一些）。

## 3. 运行步骤

1. 克隆仓库并进入根目录：

   ```bash
   git clone <仓库地址> MLCD_24101426
   cd MLCD_24101426
   ```

2. 下载 CIFAR-10 数据集并解压到 `data/` 下，使目录形如 `data/cifar-10-batches-py/`（下载地址与校验信息见 `data/README.md`）。

3. 安装依赖（见上一节）。

4. **在仓库根目录启动 Jupyter**，再打开 notebook：

   ```bash
   jupyter lab            # 或 jupyter notebook
   ```

   然后打开 `notebooks/Untitled.ipynb`，**从上到下顺序执行**（第 1 个单元格已内置 `%cd ..`，负责把工作目录切回仓库根目录）。

   > ⚠️ Notebook 中的路径均为**相对仓库根目录**的写法（`cifar-10-batches-py/...`、`experiments/experiment_log.csv`、`cnn_best.pt`）。因此**不要跳过第 1 个 `%cd ..` 单元格**，否则在 `notebooks/` 目录下运行时内核工作目录为 `notebooks/`，路径将找不到对应文件。

5. 训练完成后，实验记录会追加写入 `experiments/experiment_log.csv`，CNN 最优权重保存为 `cnn_best.pt`。

## 4. 目录结构

```text
MLCD_24101426/
├── README.md               # 项目简介、环境配置、运行步骤（本文件）
├── requirements.txt        # 依赖及版本
├── data/                   # 数据目录（数据集本体不入库，仅保留下载说明）
│   └── README.md           # CIFAR-10 下载链接与放置方式
├── notebooks/
│   └── Untitled.ipynb      # EDA 与全部实验 Notebook（数据读取→EDA→划分→基线→模型→调参→消融）
├── src/                    # 模块化代码（数据处理、特征、训练、评估）
├── experiments/
│   └── experiment_log.csv  # 实验记录表（模板见附录 C）
├── reports/
│   ├── report.docx         # 课程设计报告
│   ├── ai_usage_log.md     # AI 使用日志
│   └── slides.pptx         # 答辩 PPT
└── team.md                 # 同学帮助情况说明
```

## 5. 复现说明

- 全流程固定随机种子（`SEED`），数据划分、交叉验证折、模型初始化均可复现。
- 数据划分、训练好的模型与最优权重均已单独持久化（`.npz` / `.pkl` / `.joblib` / `.pt`），Jupyter 内核崩溃后可直接加载继续出图，无需重跑训练。
- 大文件（数据集、模型权重）不入 Git 仓库；如需复现，按 `data/README.md` 重新下载数据后重跑关键 Cell 即可。
