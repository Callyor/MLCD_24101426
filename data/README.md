# 数据目录说明

## 1. 数据集

本项目使用 **CIFAR-10** 数据集（Canadian Institute For Advanced Research，10 类彩色图像）。

| 项目 | 说明 |
|---|---|
| 图像数量 | 60,000 张（50,000 训练 + 10,000 测试） |
| 图像尺寸 | 32 × 32 像素，3 通道（RGB） |
| 类别数 | 10（airplane / automobile / bird / cat / deer / dog / frog / horse / ship / truck） |
| 每类样本 | 训练 5,000 张，测试 1,000 张 |
| 官方版本 | Python 版本（pickle 格式） |

## 2. 下载地址

数据集体积较大（Python 版压缩包约 163 MB，解压后约 180 MB），**不纳入 Git 仓库**，请自行下载。

- 官方下载页（CIFAR-10 and CIFAR-100 Datasets）：<https://www.cs.toronto.edu/~kriz/cifar.html>
- Python 版本直链：<https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz>
- 中文镜像（下载慢时备选）：<https://ai-atest.bj.bcebos.com/cifar-10-python.tar.gz>

校验信息（官方 tar.gz）：

- 文件大小：约 170,498,071 字节
- MD5：`c58f30108f718f92721af3b95e74349a`

## 3. 放置方式

下载后解压到本目录，最终形成的目录结构应为：

```text
data/
├── README.md                  # 本说明文件
└── cifar-10-batches-py/       # 解压后的数据集目录
    ├── batches.meta
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    ├── readme.html
    └── test_batch
```

Windows 下可用以下命令解压（在仓库根目录执行）：

```powershell
tar -xzf cifar-10-python.tar.gz -C data
```

## 4. 注意事项

- 数据文件（`*.tar` / `*.tar.gz` / `cifar-10-batches-py/`）均已在 `.gitignore` 中排除，**不要提交到仓库**。
- 提交作业时本目录只需保留本 `README.md`，评审者按上述链接自行下载即可复现。
- 若后续更换数据集来源，请同步更新本文件中的链接与校验信息。
