# 代码架构

## 设计目标

1. **三个人能并行，互不阻塞**：流水线按阶段切开，阶段之间只靠固定格式的文件衔接。做融合的人不需要视频和骨干，做分析的人不需要 GPU。
2. **报告里每个数字都能复现**：每张表对应 `configs/` 下的一个文件，每个数字对应 `results/runs/` 下的一条记录。记录里有完整配置、代码提交号和特征版本。
3. **加东西不改公共代码**：新的骨干、采样器、融合方式都是"放一个文件 + 注册一个名字"，不改 `__init__.py`，也不改训练循环。
4. **公平比较有保障**：所有方法共用同一个 manifest、同一套指标代码、同一种测试采样方式。超参只在验证集上选。

## 数据流

```mermaid
flowchart LR
    V[HMDB51 视频<br/>data/] -->|actionrec.data.hmdb51| M[manifest<br/>data/manifest_split1.csv]
    M --> E
    V -->|actionrec.data.extract<br/>冻结骨干| E[特征缓存<br/>features/&lt;骨干&gt;/]
    C[实验配置<br/>configs/*.toml] --> R
    E --> R[actionrec.run<br/>采样 → 融合 → 分类头]
    R --> J[运行记录<br/>results/runs/&lt;实验&gt;/*.json]
    J -->|actionrec.eval.summarize| S[results/summary.md]
    J -->|load_predictions| Q[混淆矩阵、错例、图表<br/>（C）]
```

图中方框之间传递的都是**文件**（manifest、特征缓存、配置、运行记录），改一个阶段的内部实现不影响其他阶段。

| 阶段 | 入口 | 输入 | 输出（接口） | 负责 |
|---|---|---|---|---|
| 数据划分 | `python -m actionrec.data.hmdb51` | 视频 + 官方划分文件 | `data/manifest_split1.csv` | A |
| 特征提取 | `python -m actionrec.data.extract` | manifest + 视频 | `features/<骨干>/`（见"接口 1"） | A |
| 训练评估 | `python -m actionrec.run <配置>` | manifest + 特征缓存 + 配置 | `results/runs/`（见"接口 3"） | A 跑 baseline 和消融，B 跑融合 |
| 融合方法 | `actionrec/models/fusions/*.py` | — | 注册的融合模块（见"接口 2"） | B |
| 汇总分析 | `python -m actionrec.eval.summarize` 等 | 运行记录 | 表格、图 | C |

## 目录

```
actionrec/
  registry.py              通用注册表 + 自动导入子模块
  config.py                RunConfig：实验配置、TOML 读取、网格展开、运行标识
  run.py                   唯一的训练/评估入口
  utils.py                 选设备、原子写文件、记录 git 版本
  backbones/               冻结骨干（只在提取阶段用）
    base.py                  Backbone 接口 + BACKBONES 注册表
    clip.py                  clip-vit-b16
    embeddinggemma.py        embeddinggemma2-740m（MediaPipe / LiteRT-LM）
  data/
    hmdb51.py              官方划分 → manifest
    video.py               ffmpeg 解码、运动强度
    extract.py             提取并缓存特征
    cache.py               特征缓存的读写（接口 1）
    store.py               把缓存读进内存，按采样策略出批次
  sampling/samplers.py     帧采样策略（A）：uniform / tsn / dense / motion / diverse / kmeans / semantic
  models/
    base.py                Fusion 接口 + FUSIONS 注册表（接口 2）
    classifier.py          融合模块 + 线性分类头
    fusions/               每种融合方法一个文件（B），自动登记
      mean.py
  engine/
    train.py               训练循环、预测
    zero_shot.py           零样本分类
    records.py             运行记录的读写（接口 3）
  eval/
    metrics.py             统一指标
    summarize.py           运行记录 → Markdown 表
configs/                   一个文件 = 报告里的一组实验
tests/                     合成数据上的测试，CI 自动运行
scripts/                   下载数据
docs/                      本文档
```

## 三个接口

### 接口 1：特征缓存 `features/<骨干名>/`

| 文件 | 内容 |
|---|---|
| `meta.json` | 骨干名、维度、缓存了哪些帧（`all` 或 `uniform:16`）、预处理、权重版本、生成时的代码提交号 |
| `text_classes.pt` | `classes`、`prompts`、`embeddings`（零样本用的类别文本特征） |
| `<类别>/<视频>.pt` | `features` float16 [K, D]（未归一化）、`frame_idx` int64 [K]（原视频帧号）、`motion` float32 [T]（原视频每帧运动强度） |

- CLIP 缓存全部帧（K = T），所有采样策略都能用。
- EmbeddingGemma 2 每帧约 120 ms（是 CLIP 的 8 倍），只缓存均匀取的 16 帧。
- 提取前会比对 `meta.json`：设置不同就报错，避免两种设置的特征混在一个目录里。
- 缓存不进 git。打包后的缓存发布在 GitHub Release `features-v1`，用 `scripts/download_features.sh` 下载。只有 `packed/`、没有逐视频文件时也能训练，只要打包文件与 manifest 对得上（`FeatureStore` 会检查）。

### 接口 2：融合模块（B 的工作在这里）

```python
# actionrec/models/fusions/my_fusion.py
from actionrec.models.base import FUSIONS, Fusion

@FUSIONS.register("my_fusion")
class MyFusion(Fusion):
    def __init__(self, dim, num_frames, *, layers=2, dropout=0.1):   # 超参都用关键字参数并给默认值
        super().__init__(dim, num_frames)
        ...
        self.out_dim = dim                                           # 输出维度，默认等于 dim

    def forward(self, x, times):
        # x:     [B, n, D]  帧特征，已 L2 归一化
        # times: [B, n]     每帧在原视频中的相对时间 0~1（非均匀采样时可用于位置编码）
        return ...          # [B, out_dim]
```

要求：

- 能处理任意 n ≥ 1：帧数消融时，测试帧数可能和训练帧数不同。
- 超参全部有默认值。

`tests/test_fusion_contract.py` 会自动对所有登记的融合模块检查以上两点。

配置里这样用：

```toml
experiment = "fusion_my"
fusion = "my_fusion"
num_frames = 8
[fusion_args]
layers = 2
[grid]
"fusion_args.dropout" = [0.0, 0.1, 0.3]
```

### 接口 3：运行记录 `results/runs/<实验>/<run_id>.json`

每次运行（一个配置的一个种子）一个文件：

- `run_id` = 可读名 + 配置哈希。同一配置同一种子重跑，会覆盖同一个文件。
- 不同人只新增自己实验目录下的文件，所以 git 合并不会冲突。

| 字段 | 内容 |
|---|---|
| `identity` | 决定结果的配置项（不含种子、路径、设备） |
| `config` | 完整配置 |
| `metrics` | `top1`、`mean_class_acc`、`val_top1`（没有验证集时为 null） |
| `predictions` | 测试集逐视频的 `pred` 和 `confidence`，顺序与 manifest 一致 |
| `feature_meta`、`git`、`created`、`train_seconds` | 可追溯信息 |

分析时用 `load_predictions(record)` 还原成逐视频的表（包含 video_id、真实类别、预测类别、是否正确、置信度），用于画混淆矩阵、挑错例。

## 实验流程

```bash
python -m actionrec.run configs/xxx.toml --dry-run   # 先看会跑哪些配置
python -m actionrec.run configs/xxx.toml --resume    # 跑；中断后加 --resume 续跑
python -m actionrec.eval.summarize --out results/summary.md
```

- **调参只看验证集**：配置里写 `val_fraction = 0.1`，从训练集按类别分层留出 10%。验证集划分固定，与种子无关。参考 `configs/tune_linear.toml`。
- **测试采样是确定性的**：同一配置下种子只影响训练，所以标准差反映的是训练的随机性。
- **跨骨干比较用 `pool`**：`pool = 16` 让 CLIP 只在均匀取的 16 帧里采样，与 EmbeddingGemma 2 缓存的帧完全相同。`tests/test_store.py` 检查这一点。
- 临时改一个参数：`--set lr=0.05`，值按 TOML 语法解析。

## 扩展

| 想加 | 做法 |
|---|---|
| 融合方法（B） | `actionrec/models/fusions/` 下新建文件，用 `@FUSIONS.register` 登记（见接口 2） |
| 采样策略（A） | 在 `sampling/samplers.py` 里写一个同签名的函数，用 `@register` 登记，并在 `tests/test_samplers.py` 补性质测试。需要帧特征的再加 `@content_based`，会收到 `feats [T, D]`，结果按视频缓存 |
| 骨干 | `actionrec/backbones/` 下新建文件，继承 `Backbone`，登记工厂函数；然后运行 `extract --backbone 名字` |
| 指标 | 加到 `eval/metrics.py` 的 `compute_metrics`，所有运行自动记录 |
| 分析和图（C） | 读 `load_records()` / `load_predictions()`，不要直接解析 JSON 结构以外的东西；脚本放 `actionrec/eval/`，图输出到 `results/figures/` |

## 协作约定

- 每个人在自己的分支上开发，提 PR 合并到 `main`；CI（ruff + pytest）会在每个 PR 上自动运行，通过后再合并。
- 各自主要改的目录：A 改 `data/`、`sampling/`、`backbones/`；B 改 `models/fusions/`；C 改 `eval/`、`report/`。改公共部分（`config.py`、`run.py`、`engine/`、`cache.py`、`records.py`）先在群里说一声，因为这些是接口。
- `results/runs/` 和 `results/summary.md` 要提交：这就是报告数字的出处。`features/`、`data/`、`checkpoints/` 不提交。
- 不要手改运行记录；数字不对就修代码后重跑。
