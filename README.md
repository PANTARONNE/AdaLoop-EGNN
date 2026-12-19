# AdaLoop-EGNN

在 QM9 单目标回归上比较固定深度 EGNN、共享参数 Loop-EGNN，以及学习停止循环次数的 AdaLoop-EGNN。
当前 AdaLoop 使用两个独立训练阶段：先按 batch 随机深度训练预测器，再冻结预测器、只训练停止器。

所有配置使用本地 PyG QM9 数据协议。默认训练入口仍为固定深度 `qm9_egnn`；
AdaLoop 需要显式选择 `qm9_adaloop_egnn_predictor` 和 `qm9_adaloop_egnn_halting`。
详细模型与损失定义见 [EGNN 说明](docs/EGNN.md) 和 [AdaLoop 说明](docs/AdaLoopEGNN.md)，
验证结果见 [VALIDATION.md](VALIDATION.md)。

## 环境与数据

从仓库根目录运行命令。已有环境直接激活：

```bash
conda activate AdaLoopEGNN
```

重建环境：

```bash
conda env create -f environment.yml
conda activate AdaLoopEGNN
python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e '.[dev]'
```

已验证环境为 Python 3.11、PyTorch 2.3.1+cu121、PyG 2.7.0、NumPy 1.26.4。
[requirements-wsl.lock.txt](requirements-wsl.lock.txt) 保存已记录的环境依赖版本。
训练设备默认为 `auto`，可通过 `trainer.device=cpu` 或 `trainer.device=cuda:0` 指定。

默认数据目录为 `data/qm9`，现有 `processed/data_v3.pt` 可直接使用。
常规训练在缺少数据时由 PyG 下载、准备 QM9；独立两阶段 smoke 脚本要求已有缓存。
覆盖数据位置使用 `dataset.root=/data/qm9`，smoke 脚本使用 `--data-root /data/qm9`。
数据路径会在保存配置中转为绝对路径，后续预测和分析需能访问该位置。

数据与目标处理约定：

- 默认划分为 110000 train / 10000 validation / 剩余 test，`dataset.split_seed=42`；训练 `seed` 独立设置。
- 样本 ID 使用原始 QM9 idx，完整划分写入 `split_ids.json`。
- 默认 `task.target=mu`，`task.normalization=mad`。MAD 使用训练集均值和平均绝对偏差；
  也支持 `standard` 和 `none`。归一化仅拟合训练标签，MAE/RMSE 和预测 CSV 使用原属性单位。
- 直接使用 PyG 标签，不额外扣除原子参考能，也不重复转换 Hartree。
  `U0`（列 7）和 `U0_atom`（列 12）是不同目标。
- 适配器保留 19 个目标；默认学习率表覆盖 `mu, alpha, homo, lumo, gap, r2, zpve, U0, U, H, G, Cv`。
  选择其他目标时需显式设置 `optimizer.learning_rate`。

## 训练配置

配置位于 [configs/experiment](configs/experiment)。`K` 表示执行深度，AdaLoop 中表示最大循环次数。

| `experiment` | 训练内容 | 默认 K | 默认轮数 |
|---|---|---:|---:|
| `qm9_egnn` | 各层独立参数，末层监督；默认入口 | 7 | 1000 |
| `qm9_loop_egnn` | 共享 EGNN 参数，末层监督 | 7 | 1000 |
| `qm9_loop_egnn_diagnostic` | 共享参数，所有深度等权监督 | 12 | 1000 |
| `qm9_adaloop_egnn_predictor` | 冻结停止器，随机深度训练预测器 | 24 | 1000 |
| `qm9_adaloop_egnn_halting` | 冻结预测器，仅训练停止器 | 24 | 500 |
| `qm9_smoke` | 固定深度基线短程训练 | 3 | 3 |
| `qm9_adaloop_egnn_smoke` | 仅预测器阶段短程训练 | 4 | 3 |

完整配置默认 hidden_dim=128、batch size=96、Adam、MAE loss 和每 epoch 一次 cosine 调度。
`qm9_smoke` 使用 hidden_dim=32、batch size=32；AdaLoop smoke 使用 hidden_dim=32、batch size=16。
两种 smoke 均取 192 个样本，划分为 128/32/32。短程误差用于检查流程。

### AdaLoop 两阶段训练

先训练预测器：

```bash
python scripts/train.py experiment=qm9_adaloop_egnn_predictor task.target=mu
```

从日志中的 `output=...` 获取第一阶段运行目录，替换以下 `PREDICTOR_RUN` 后训练停止器：

```bash
python scripts/train.py experiment=qm9_adaloop_egnn_halting task.target=mu \
  init_from=outputs/PREDICTOR_RUN/checkpoints/best.pt
```

两个阶段分别生成运行目录，不会根据 epoch 自动切换。最大深度、预测主干、目标属性、归一化设置和数据划分需匹配；
若第一阶段覆盖了这些参数，第二阶段需使用相同设置。

第一阶段训练 initializer、共享 EGNN、readout 和预测 head，停止器被冻结且不参与前向计算。
每个 batch 均匀采样一个深度 `d ∈ [1, K]`，整个 batch 使用该深度的归一化预测误差训练。
验证计算全部深度，不调用停止器：

| 第一阶段验证字段 | 含义 |
|---|---|
| `validation_mae` | 每个分子选取绝对误差最小的深度，再对分子平均；用于选择 `best.pt` |
| `validation_mean_depth_mae` | 所有分子、所有深度的平均绝对误差 |
| `validation_final_depth_mae` | 全部使用第 K 层预测的 MAE |
| `validation_oracle_depth` | 每个分子最优深度的平均值，并列时选择较浅层 |
| `validation_loss` | 所有深度归一化误差的平均值 |

第一阶段的 `validation_mae` 是 **oracle MAE**，使用真实标签选层，是理想选层的误差下限。

第二阶段固定预测器。`model.halting.input=delta` 默认使用相邻轮次的原子特征差分。
设置 `model.halting.input=delta_current_previous` 可按 `[Δh_t, h_t, h_(t-1)]` 顺序拼接。
设置 `model.halting.input=delta_initial` 可按 `[Δh_t, h_0]` 顺序拼接，其中 `h_0` 是初始化器的原始表示。
设置 `model.halting.input=current_previous` 可按 `[h_t, h_(t-1)]` 顺序拼接本轮与上一轮表示。
以上四种输入都先经过节点 MLP，再按 `model.halting.pooling` 聚合并输出分数。
设置 `model.halting.input=gru` 时，单层单向 GRU 按 `h_0, h_1, …, h_t` 的顺序读取每个原子的特征，
本轮隐藏状态直接池化，再经过原有图级 MLP，不再经过节点 MLP。
GRU 隐藏维度复用 `model.halting.hidden_dim`，初始隐藏状态为零，每次模型调用独立初始化。
例如可使用 `model.halting.input=delta_initial model.halting.pooling=sum` 训练该停止器。
默认 `sum` 按分子求和；`sum_max_var` 对节点网络输出逐通道计算总和、最大值和总体方差，
按该顺序拼接。GRU 模式的统计量直接取自隐藏状态。
输入方式与聚合方式可以独立组合，例如训练 GRU 历史输入和统计聚合的停止器：

```bash
python scripts/train.py experiment=qm9_adaloop_egnn_halting task.target=mu \
  model.halting.input=gru model.halting.pooling=sum_max_var \
  init_from=outputs/PREDICTOR_RUN/checkpoints/best.pt
```

也可将 `input` 设为 `delta` 使用差分输入。旧 checkpoint 缺少 `pooling` 时按 `sum` 加载。
切换输入或聚合方式时通过 `init_from` 开始新停止器训练，`resume` 要求沿用原配置。

**默认停止器**使用 `model.execution.inference_rule=max_net_gain`。令 `e_t` 为原单位下的绝对误差，
每个非末层的监督目标为 `G_t = e_t - min(e_j, j > t)`。若后续各层误差均更大，则收益为负。
停止器预设默认启用 `model.halting.gain_normalization=depth_mad`。训练开始前，冻结的预测器
额外遍历一次训练集，逐层计算收益均值和平均绝对偏差，写入 `gain_normalization.csv` 和检查点。
训练和验证在归一化空间计算 MAE，按最低 `validation_normalized_gain_mae` 保存 `best.pt`，
并列保留最早轮次。`metrics.csv` 同时记录原单位下的 `train_gain_mae` 和 `validation_gain_mae`。
推理先恢复原单位，再在首次预测收益小于等于校准阈值时退出。

对照实验可指定 `model.halting.gain_normalization=none`，直接预测原单位收益并按最低
`validation_gain_mae` 选模。旧净收益检查点按 `none` 加载，使用新预设续训旧模型时需显式指定
`model.halting.gain_normalization=none`。续训复用检查点内的统计量，切换模式须从预测器重新初始化。

**原概率模式**可通过 `model.execution.inference_rule=stop_probability` 启用。
恢复旧概率停止器时也需指定此项。每层的停止概率是到达该层的概率与当前条件停止概率的乘积，末层接收剩余概率。

训练和逐轮验证完整展开到第 K 层，按逐分子最浅最优层的停止路径计算负对数似然。
逐轮的 `argmax_accuracy` 和 `argmax_mae` 使用停止概率最高的层，并列取最浅层。
`metrics.csv` 和训练日志中的 `train_argmax_within_one_accuracy`、`validation_argmax_within_one_accuracy`
记录该层与 oracle 深度相差至多一层的分子比例。
`oracle_mae` 记录每个分子的最小绝对误差的均值。`validation_argmax_accuracy` 用于保存停止器的 `best.pt`，
并列时保留最早轮次。损失定义见 [AdaLoop 说明](docs/AdaLoopEGNN.md)。

`init_from` 可指定第一阶段的 `best.pt` 或 `last.pt`，只复制预测器权重和归一化参数；
停止器重新初始化，优化器、cosine 周期、epoch 和历史最佳指标均重新开始。
来源路径和 SHA256 记录在 metadata 中。停止器阶段必须提供 `init_from` 或同阶段 `resume`。

训练结束后，最佳权重在验证集上完整展开一次，扫描 `trainer.halting_threshold_grid`（Hydra 支持整列表覆盖）。
两种模式均在末层强制停止。概率模式在停止概率首次严格超过阈值时退出。
净收益阈值与预测目标同单位，允许负数，可在训练命令中添加
`'trainer.halting_threshold_grid=[-0.01,0,0.001,0.005,0.01,0.02,0.05]'`。
校准优先选择命中最浅最优深度次数最多的阈值，平局时依次选择总停止深度较小、阈值较小的方案。
`validation_threshold_sweep.csv` 记录各候选的指标，`best.pt` 的 `calibration` 保存选定阈值。
预测导出和诊断使用该阈值。独立测试命令将结果写入运行目录的 `test_halting_metrics.json`。

```bash
python scripts/evalHalting.py --checkpoint outputs/HALTING_RUN/checkpoints/best.pt --device cuda:0

# 净收益模式可临时覆盖单个阈值、扫描指定列表或回放验证集校准网格
python scripts/evalHalting.py --checkpoint outputs/HALTING_RUN/checkpoints/best.pt --threshold 0.01
python scripts/evalHalting.py --checkpoint outputs/HALTING_RUN/checkpoints/best.pt --thresholds -0.01 0 0.01 0.05
python scripts/evalHalting.py --checkpoint outputs/HALTING_RUN/checkpoints/best.pt --sweep
```

单阈值的性质预测来自实际提前退出，另做完整展开以计算收益 MAE 和 Oracle 指标。
多阈值共用一次完整展开，按各阈值回放退出决策并写入 `test_threshold_sweep.csv`。
测试集只报告结果，不重新选阈值或修改 checkpoint。

### 基线与逐深度诊断

```bash
python scripts/train.py experiment=qm9_egnn task.target=mu
python scripts/train.py experiment=qm9_loop_egnn task.target=gap model.execution.depth=8
python scripts/train.py experiment=qm9_loop_egnn_diagnostic task.target=mu
```

`task.supervision=final` 只监督最终深度；`all_steps` 等权监督所有深度，共用预测 head。
基线两种监督方式都按最终深度的 validation MAE 选模。
`final` 模型的中间层未获直接监督，逐层结果应注明训练协议。

### 短程验收

基线短程训练：

```bash
python scripts/train.py experiment=qm9_smoke
```

AdaLoop 完整两阶段链路使用独立脚本：

```bash
python scripts/smokeAdaLoop.py --data-root data/qm9 --device auto --inference-rule max_net_gain
```

省略 `--inference-rule` 时验收原概率模式。脚本调用正式 `train()`，分别训练预测器 1 轮、停止器 2 轮，
检查预测器状态完全不变、完整展开与实际提前停止的预测和停止深度一致，
并导出测试集预测及 `smoke_summary.json`。可用 `--normalization standard` 或 `none` 切换归一化，
用 `--output-root` 指定输出位置。直接运行 `experiment=qm9_adaloop_egnn_smoke` 只覆盖预测器阶段。

## 输出与恢复训练

每次训练在 `output_root`（默认 `outputs`）下创建唯一目录：

```text
outputs/EXPERIMENT_NAME__UTC_TIMESTAMP_RUN_ID/
  config.yaml
  metadata.json
  split_ids.json
  checkpoints/best.pt
  checkpoints/last.pt
  metrics.csv
  predictions/
  logs/train.log
```

AdaLoop 目录名包含目标、阶段、最大深度和 seed；固定深度目录名包含目标、参数共享设置、深度、监督方式和 seed。
两个阶段均从第一轮起保存最佳模型。`metrics.csv` 按样本数累计指标，避免小尾批次获得过高权重。

同阶段恢复使用 `last.pt`，并重复原运行的配置覆盖参数：

```bash
python scripts/train.py experiment=qm9_adaloop_egnn_predictor task.target=mu \
  resume=outputs/PREDICTOR_RUN/checkpoints/last.pt
python scripts/train.py experiment=qm9_adaloop_egnn_halting task.target=mu \
  resume=outputs/HALTING_RUN/checkpoints/last.pt
```

`resume` 与 `init_from` 互斥；恢复停止器时不需要再访问第一阶段文件。
恢复会创建新目录，载入模型、优化器、scheduler、目标变换和 Python/NumPy/Torch/CUDA、DataLoader RNG，
保留已有最佳 checkpoint；新 `metrics.csv` 只记录新增轮次。支持 epoch 边界恢复。

模型、task、数据、优化器、loader、seed、梯度裁剪和 scheduler 配置需与原运行一致。
默认 `trainer.scheduler.t_max=${trainer.epochs}`，因此直接增加 `trainer.epochs` 会同时改变 cosine 周期并被拒绝。
若要续跑至更大的轮数，必须保持原 `t_max`，且总轮数不能超过该周期；
正式训练中断后恢复通常只需使用原来的轮数设置。
旧自动 warm-up / 联合训练配置及其 adaptive checkpoint 已不再支持。

## 预测导出

将 `FIXED_RUN` 和 `HALTING_RUN` 替换为对应训练目录。

固定深度模型一次展开导出所有深度：

```bash
python scripts/predict.py --checkpoint outputs/FIXED_RUN/checkpoints/best.pt --split test
```

输出 `predictions/test_best_by_depth.csv`，每行对应样本、性质与读出深度。
包含真实值、预测值、单位、checkpoint SHA256、split ID、seed 和训练协议。
可用已有逐层 CSV 绘制误差曲线：

```bash
python -m eqcompute.analysis.depthCurves \
  outputs/FIXED_RUN/predictions/test_best_by_depth.csv \
  --output outputs/FIXED_RUN/predictions/depth_curve.png
```

AdaLoop 的停止推理使用**停止器阶段 checkpoint**：

```bash
python scripts/predict.py --checkpoint outputs/HALTING_RUN/checkpoints/best.pt --split test
python scripts/predict.py --checkpoint outputs/HALTING_RUN/checkpoints/best.pt \
  --split validation --mode diagnostic
```

默认 `hard` 模式实际提前退出，已停止分子的节点和边从后续计算中移除，
输出 `test_best_adaptive.csv`。`diagnostic` 完整展开所有深度，
输出 `validation_best_diagnostic_by_depth.csv`，含逐层预测、停止分数（末轮留空）及深度统计。
净收益模式下 `stop_score` 为预测收益，`stop_probability` 留空。
预测器阶段的停止器尚未训练，其停止结果不作为推理性能报告。

预测支持 `--device auto|cpu|cuda:0`、`--batch-size` 和 `--overwrite`；已有输出默认拒绝覆盖。
测试集用于最终报告，模型和超参数选择依据验证集。

## 深度扫描与汇总

固定深度配置可通过 Hydra 串行扫描多个组合：

```bash
python scripts/train.py -m experiment=qm9_egnn \
  'model.execution.depth=1,2,3,4,6,8,10,12' \
  'model.weight_tying=false,true' 'seed=0,1,2'
```

单机多 GPU 调度使用 `sweepDepth.py`。每个深度 × seed 独立训练，每张 GPU 同时运行一个任务：

```bash
python scripts/sweepDepth.py --gpus 0,1 --depths 2,4,8,12 --seeds 0,1,2 \
  --weight-tying true -- experiment=qm9_loop_egnn task.target=mu
```

`--weight-tying true/false` 必填。其他设置通过 `--` 后的 Hydra 参数传入；
深度、seed、参数共享设置、设备、resume 和 Hydra 扫描参数由调度器管理。
追加 `--dry-run`（放在 `--` 之前）可只检查配置与任务列表，不启动训练或准备数据。
GPU 编号按当前 CUDA 可见设备顺序解释，子进程使用分配到的单张 GPU。
调度前串行准备一次数据，再启动训练；CPU 数据加载开销随并发数增加。

输出结构为：

```text
outputs/_depth_sweeps/BATCH_ID/
  jobs.json
  logs/kDEPTH_sSEED.log
  runs/kDEPTH_sSEED/TRAINING_RUN/
```

`jobs.json` 记录参数、状态、退出码、日志和运行目录。失败后继续其他任务，失败任务可缩小深度/seed 列表重跑；
中断会终止本批次子进程。调度器不自动续训，单任务恢复使用 `train.py resume=...`。

汇总脚本只支持固定深度模型，通过 `sweepDepth.py` 生成的 `jobs.json` 查找各运行：

```bash
python scripts/evalDepth.py --sweep-dir outputs/_depth_sweeps/BATCH_ID --device auto
```

按深度输出各 seed 的 validation/test MAE 均值和样本标准差，test 使用最终训练深度的预测。
有效测试预测缓存会复用；缺失时重新评估。失败或不完整任务会说明并跳过，有跳过任务时返回非零退出码。
该汇总入口不处理 AdaLoop 的 oracle 和在线停止指标。

## 分子深度分析与绘图

对停止器阶段运行目录生成逐层 diagnostic 预测和分析；默认使用 validation，可用 `--split test` 切换：

```bash
python scripts/depthComplexity.py --run-dir outputs/HALTING_RUN
python scripts/depthWorsening.py --run-dir outputs/HALTING_RUN
```

两者需要 `checkpoints/best.pt` 和保存的数据划分，支持 `--device`、`--batch-size`、`--overwrite`。
默认复用有效缓存，补齐缺失产物；来源不符或内容不完整时报错。

| 输出目录 | 内容 |
|---|---|
| `analysis/depth_complexity/validation/` | `complexity.csv`、`oracle.csv`、`depth_complexity.csv`、`summary.json` |
| `analysis/depth_worsening/validation/` | `depth_worsening.csv`、`summary.json` |

复杂度包括总原子数、重原子数、等权回转半径、元素种类数和元素熵。
`oracle_depth` 按逐分子最小预测误差选择，平局取较浅层；`halt_depth` 取checkpoint 的停止规则首次触发的深度，或强制末轮。
Oracle 使用真实标签，仅作为理想选层参照。相邻深度分析统计所有分子从 k 到 k+1 的绝对误差严格增加比例，
持平不计入变差，分母包括所有分子。

绘图只读取分析 CSV，不重新运行模型：

```bash
python plot/depthComplexity.py \
  --input outputs/HALTING_RUN/analysis/depth_complexity/validation/depth_complexity.csv \
  --complexity all --output-dir outputs/HALTING_RUN/analysis/depth_complexity/validation/figures
python plot/depthDistribution.py \
  --input outputs/HALTING_RUN/analysis/depth_complexity/validation/depth_complexity.csv \
  --output-dir outputs/HALTING_RUN/analysis/depth_complexity/validation/figures
python plot/depthWorsening.py \
  --input outputs/HALTING_RUN/analysis/depth_worsening/validation/depth_worsening.csv \
  --output-dir outputs/HALTING_RUN/analysis/depth_worsening/validation/figures
```

分别生成五种复杂度与深度的散点图、Oracle/停止深度比例直方图、相邻深度误差变差比例图，
输出 SVG 和 300 DPI PNG。绘图要求 Matplotlib 可找到真实 Arial 字体；
Windows/WSL 可读取 Windows 字体，Linux 需准备 Arial。
本机已验证的字体环境配置与原始结果路径见 [验证记录](VALIDATION.md)。

## 代码结构与 Trace

```text
Dataset → collate → SupervisedBatch
Task → Model → ModelOutput → loss
Trainer → backward / optimizer / metrics / checkpoint
Checkpoint → predict → CSV → analysis / plot
```

- `src/eqcompute/data/`：PyG QM9 适配、样本身份、划分和 batch。
- `src/eqcompute/models/`：EGNN、参数共享、固定/随机/自适应执行和停止器；当前坐标固定，使用分子内完全有向图。
- `src/eqcompute/tasks/`：目标归一化、训练阶段、冻结规则、监督与 loss。
- `src/eqcompute/training/`：优化器、scheduler、checkpoint 初始化与恢复、通用训练循环。
- `src/eqcompute/evaluation/`：固定深度和 adaptive 预测导出。
- `src/eqcompute/analysis/` 与 `plot/`：结果分析和绘图。

显式请求逐层预测或状态：

```python
from eqcompute.models.trace import TraceSpec

# 固定深度模型：逐层预测；保留梯度，可用于多深度监督。
out = model(batch.graph, task.context, trace=TraceSpec(predictions=True))

# AdaLoop：完整展开，收集逐层预测及指定深度的状态。
out = model(batch.graph, task.context, execution_mode="diagnostic", trace=TraceSpec(
    node_features=True, graph_features=True, positions=True, depths=(1, 3)
))
```

`predictions_by_depth` 按执行模式和监督需要保存预测；`trace` 表示为 detached CPU copies。
AdaLoop 的普通 eval 推理默认实际提前停止；完整轨迹需显式选择 `diagnostic`。

## 验证

```bash
QM9_ROOT=data/qm9 python -m pytest -q
python -m ruff check src tests scripts plot
git diff --check
```

测试不会下载 QM9。未设置有效 `QM9_ROOT` 时跳过真实数据集成测试；CUDA 不可用时跳过 GPU 测试。
绘图测试也要求 Arial 字体。

2026-10-22 已在 `AdaLoopEGNN` 环境、RTX 3060 上完成 **225 passed、0 failed、0 skipped**；
MAD 和 standard 两种归一化均完成两阶段 CUDA 短程验收，预测器状态保持不变，停止深度一致率为 100%。
结果与复现条件见 [VALIDATION.md](VALIDATION.md)。完整 1000 + 500 轮训练需另行启动。
