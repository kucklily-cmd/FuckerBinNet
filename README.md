# FuckerBinNet

ISPRS Vaihingen 高分辨率遥感语义分割。当前最好模型是 **D0 + APEM**。

官方测试是 D4：水平/垂直翻转，以及 0.75、1.0、1.25、1.5 四个尺度。mIoU 和 Mean F1 按五个前景类平均，不含 Clutter。

## 结果

| 模型 | mIoU | Mean F1 | OA |
|---|---:|---:|---:|
| 同初始化 D0 | 83.8684% | 91.0313% | 93.1553% |
| D0 + APEM | **84.2952%** | **91.2907%** | **93.1962%** |

| 类别 IoU | D0 | D0 + APEM |
|---|---:|---:|
| 不透水面 | 93.5450% | 93.6033% |
| 建筑 | 92.0009% | 92.4010% |
| 低矮植被 | 73.3848% | 73.4356% |
| 树 | 82.0434% | 81.7986% |
| 车 | 78.3679% | 80.2376% |

数字来自 `results/` 里的官方 D4 记录。验证集分数不能和这张表直接相减。

## 模型

骨干是 Swin-B。解码器是双流 PyramidMamba：语义流处理深层特征，边界流处理浅层特征，两者在 1/4 分辨率上门控融合。

APEM 在融合后的特征上，为五个前景类各维护一个训练期 EMA 原型，并把原型相似度作为残差加到原来的分类头上。缩放系数从 0 开始，所以训练第 0 步等于原来的 D0。杂类仍由原分类头负责。

训练设置：种子 42，ImageNet 初始化，90 轮。先训练 APEM，再训练同初始化的 D0。

## 目录

- `config/vaihingen/thesis_esdfr.py`：训练配置
- `geoseg/models/PyramidMamba.py`：双流解码器
- `geoseg/models/class_prototype_residual.py`：APEM
- `train_supervision.py`：训练入口
- `vaihingen_test.py`：D4 测试入口
- `results/`：官方 D4 指标和验证集对比
- `experiments/run_d0_apem_pair.sh`：服务器上的成对训练脚本

## 运行

把 Vaihingen 数据放到：

```text
data/vaihingen/train
data/vaihingen/test
```

安装依赖：

```bash
pip install -r requirements.txt
```

还需要已安装的 PyTorch，以及 `mamba-ssm`。Swin 预训练权重通过 `SWIN_WEIGHTS_PATH` 指定。

训练 APEM：

```bash
export USE_DUAL_STREAM=1 USE_APEM=1 USE_ESDF=0 USE_BCM=0 USE_HWDE=0
export USE_ESDF_V5_PAIR=1 SEED=42 SEED_MODEL_INIT=1
export MAX_EPOCH=90 MONITOR=val_F1 OPTIM_RECIPE=baseline
export BASE_LR=6e-4 BACKBONE_LR=6e-5 TRAIN_BS=1 VAL_BS=2 ACCUM=4
export EXP_TAG=vaihingen-dual-d0-apem-e90
python train_supervision.py -c config/vaihingen/thesis_esdfr.py
```

D4 测试：

```bash
python vaihingen_test.py -c config/vaihingen/thesis_esdfr.py -t d4
```

权重文件约 1.9GB，超过 GitHub 单文件限制，因此不在本仓库中。对应文件名是 `vaihingen-dual-d0-apem-e90-apem-screen-s42.ckpt`。
