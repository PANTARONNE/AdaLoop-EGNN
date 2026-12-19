# 单性质 AdaLoop-EGNN（M0–M3）

消息传播使用 `models/backbones/EGNN.py` 中的 `EGNNStep`，完全图、固定坐标、共享参数。
固定深度基线支持独立参数和共享参数；AdaLoop 复用同一消息传播计算。
本轮实现单性质模型，不包含 property embedding 或多性质联合训练。

**范围与配置**

| 配置 | 用途 |
|---|---|
| `qm9_loop_egnn_diagnostic` | M0：共享参数、Kmax=12、所有深度等权 MAE 监督 |
| `qm9_adaloop_egnn_predictor` | 预测器训练，1000 epochs，hidden_dim=128、Kmax=24 |
| `qm9_adaloop_egnn_halting` | 冻结预测器，仅训练停止器，500 epochs |
| `qm9_adaloop_egnn_smoke` | 本地 PyG QM9 短程验收，hidden_dim=32、Kmax=4、3 epochs |

默认 `task.target=mu`、`task.normalization=mad`，归一化仅用训练标签拟合。
可通过 `task.normalization=standard` 或 `none` 切换；对照实验需统一该设置。
改变深度仍使用 `model.execution.depth`；自适应模型中该值表示 Kmax。

固定深度、Loop、M0 诊断和 AdaLoop 均直接使用 `dataset=qm9`、`dataset.root=data/qm9`。
已有 `processed/data_v3.pt` 可直接加载，无需另行准备 XYZ 或 atomref。
默认划分为 110000 train / 10000 validation / remaining test，
`dataset.split_seed=42`；所有基线需使用相同划分和标签处理。
PyG 标签直接读取，不额外扣除原子参考值；zpve 为 eV，U0 是总能量目标。
`qm9_egnn` 和 `qm9_loop_egnn` 仍默认 final 监督。

## 停止器与在线推理

令 $h_v^{(0)}$ 为初始化器给原子 $v$ 的表示，$\Delta h_v^{(t)}=h_v^{(t)}-h_v^{(t-1)}$。
`model.halting.input` 决定每个原子的输入 $x_v^{(t)}$。默认 `delta` 使用差分，
`delta_current_previous` 沿特征维拼接 $[\Delta h_v^{(t)}, h_v^{(t)}, h_v^{(t-1)}]$。
`delta_initial` 沿特征维拼接 $[\Delta h_v^{(t)}, h_v^{(0)}]$，其中 $h_v^{(0)}$ 是初始化器的原始表示。
`current_previous` 沿特征维拼接 $[h_v^{(t)}, h_v^{(t-1)}]$，输入维度为 $2H$。
`gru` 使用单层单向 GRU 汇总每个原子从初始化到本轮的历史：

$$
r_v^{(-1)}=0,\qquad
r_v^{(0)}=\operatorname{GRUCell}(h_v^{(0)},r_v^{(-1)}),\qquad
r_v^{(t)}=\operatorname{GRUCell}(h_v^{(t)},r_v^{(t-1)}).
$$

GRU 输入宽度为 $H$，隐藏宽度为 $C=\texttt{model.halting.hidden\_dim}$，参数在所有原子与轮次间共享。
本轮 $r_v^{(t)}$ 直接池化并输入图网络，不再经过节点 MLP。
GRU 使用 PyTorch 默认初始化，无 dropout；历史状态每次模型调用从零开始，训练时不截断跨轮梯度。
在线退出时，GRU 状态与仍然活跃的原子同步裁剪。预测器阶段和最大深度为 1 时不执行 GRU。

`model.halting.pooling` 独立选择节点网络输出的聚合方式。默认 `sum` 对每个分子计算

$$
s_t=\rho\!\left(\sum_v\phi(x_v^{(t)})\right).
$$

设置 `pooling=sum_max_var` 时，令 $z_v=\phi(x_v^{(t)})$，按分子逐通道计算

$$
g_t=\left[\sum_v z_v,\; \max_v z_v,\; \frac{1}{N}\sum_v(z_v-\bar z)^2\right],
\qquad s_t=\rho(g_t).
$$

其中 $\bar z=\frac{1}{N}\sum_v z_v$。方差的分母为分子节点数 $N$，单原子分子的方差为零。
普通输入的统计量取自节点 MLP 的输出；`gru` 模式令 $z_v=r_v^{(t)}$，直接统计 GRU 隐藏状态。

| `input` | `pooling` | 节点网络 $\phi$ | 图网络 $\rho$ |
|---|---|---|---|
| `delta` | `sum` | `H → C → C` | `C → C → 1` |
| `delta_current_previous` | `sum` | `3H → C → C` | `C → C → 1` |
| `delta_initial` | `sum` | `2H → C → C` | `C → C → 1` |
| `current_previous` | `sum` | `2H → C → C` | `C → C → 1` |
| `delta` | `sum_max_var` | `H → C → C` | `3C → C → 1` |
| `delta_current_previous` | `sum_max_var` | `3H → C → C` | `3C → C → 1` |
| `delta_initial` | `sum_max_var` | `2H → C → C` | `3C → C → 1` |
| `current_previous` | `sum_max_var` | `2H → C → C` | `3C → C → 1` |
| `gru` | `sum` | `GRUCell(H, C)` | `C → C → 1` |
| `gru` | `sum_max_var` | `GRUCell(H, C)` | `3C → C → 1` |

旧 checkpoint 缺少 `input` 或 `pooling` 字段时分别使用 `delta` 或 `sum`。
切换输入或聚合方式时通过 `init_from` 复用预测器开启新停止器训练；
恢复训练 `resume` 要求输入、聚合方式及隐藏维度等模型配置与 checkpoint 一致。

MLP 隐藏层均使用 SiLU（GRU 使用标准 sigmoid 门和 tanh 候选状态），
末层为带偏置的线性层。`model.halting.hidden_dim` 指定宽度 $C$，默认 64。
参数跨深度共享，输出对原子排列不变。停止器实验默认采用 `max_net_gain`，线性层预测逐层归一化的有符号收益。
在首次预测收益小于等于验证集校准阈值时退出，末层强制停止。

原概率模式使用 `model.execution.inference_rule=stop_probability`。
初始到达概率为 1。每层的停止概率为到达概率乘以 sigmoid(score)，
继续到下一层的概率为到达概率乘以 (1 − sigmoid(score))。末层接收剩余概率。
在线推理在当前层停止概率首次严格超过校准阈值时退出，末层强制停止。

| 模式 | 用途与实际执行 |
|---|---|
| `random_depth` | 预测器训练。每个 batch 均匀采样一个深度，用该深度的归一化误差训练 |
| `predictor_full` | 预测器验证。展开全部深度，按原单位的逐分子最优 MAE 选择 checkpoint |
| `argmax` | 概率停止器训练与验证。计算全部预测与前 $K-1$ 个停止分数，选择概率最高的最浅层 |
| `full` | 净收益停止器训练与验证。完整展开，按在线停止规则选层，收益损失使用所有非末层 |
| `diagnostic` | 完整展开，按需导出各深度的表示快照 |
| `hard` | 默认推理。在 eval 与 inference_mode/no_grad 下按分子退出，压缩后续计算的节点和边 |

## 最大净收益回归

记 $e_{i,t}=|\hat y_{i,t}-y_i|$ 为反归一化后的性质绝对误差。对每个 $t<K$，
监督标签为 $G_{i,t}=e_{i,t}-\min_{t<j\le K} e_{i,j}$。最小值只在严格后续深度上计算，
保留负收益。标签不额外扣除逐层成本。停止器从当前及历史特征预测收益，真实标签只用于监督和评估。

默认 `model.halting.gain_normalization=depth_mad`。加载预测器及其性质变换后，用
`predictor_full` 对训练集完整展开一次，只保留各分子的原单位收益。在 CPU 上用双精度逐层计算

$$
\mu_t = \frac{1}{N}\sum_i G_{i,t},\qquad
s_t = \max\left(\frac{1}{N}\sum_i |G_{i,t}-\mu_t|,10^{-8}\right).
$$

监督目标为 $z_{i,t}=(G_{i,t}-\mu_t)/s_t$。损失 `normalized_gain_mae` 对所有分子和非末层的
$|\hat z_{i,t}-z_{i,t}|$ 求平均。`full`、`diagnostic`、`hard` 均先恢复
$\hat G_{i,t}=s_t\hat z_{i,t}+\mu_t$ 再与阈值比较。`gain_mae` 和导出的收益始终使用原单位。
`gain_normalization.csv` 逐层记录 `depth,mean,mad,scale,sample_count`，其中 `mad` 是应用下限前的值。
统计量固定在模型 buffer 中，续训和评估直接从检查点恢复。

`model.halting.gain_normalization=none` 时直接以 `gain_mae` 为损失。两种模式在 $K=1$ 时均记零并跳过更新。

## 概率模式的最优停止路径负对数似然

每个分子的目标层是物理单位下绝对误差最小的第一层。设该层为 t，训练损失为
−log(p_t)。对目标层之前的 logits 计算标签为 0 的 BCE，对目标层的 logit
计算标签为 1 的 BCE。每条路径求和，再对分子取平均。目标在末层时只监督前面的继续决定。
K=1 时损失为零，命中率为 1。

**训练示例**

```bash
python scripts/train.py experiment=qm9_adaloop_egnn_predictor task.target=mu
python scripts/train.py experiment=qm9_adaloop_egnn_halting task.target=mu \
  init_from=outputs/<predictor_run>/checkpoints/best.pt

# 使用全部循环历史与 sum/max/variance 池化
python scripts/train.py experiment=qm9_adaloop_egnn_halting task.target=mu \
  model.halting.input=gru model.halting.pooling=sum_max_var \
  init_from=outputs/<predictor_run>/checkpoints/best.pt
```

`init_from` 必须指向预测器阶段的 checkpoint，可指定 `best.pt` 或 `last.pt`。
只迁移预测器权重及归一化参数，不复制停止器、优化器、scheduler、epoch 或历史最佳指标。
来源阶段、预测主干、最大深度、目标属性、归一化设置和数据划分必须匹配；
输出 metadata 记录来源路径与 SHA256。停止器无 `init_from` 或 `resume` 时直接报错。
已有预测器 checkpoint 可用于 `init_from`，包括曾配置 CDF 的预测器阶段。

本地真实 QM9 短程验收：

```bash
python scripts/smokeAdaLoop.py --data-root data/qm9 --device auto --inference-rule max_net_gain
```

脚本要求已有 `processed/data_v3.pt`，不下载数据。使用 mu、MAD、128/32/32 个分子，
分别训练预测器 1 轮、停止器 2 轮，产生两个独立运行目录。
检查冻结的预测器状态完全一致，并从停止器 `best.pt` 重建模型执行 full/hard 对照。
汇总记录预测器目录及 oracle MAE、停止器 MAE 和预测一致性。
可传 `--normalization standard` 切换性质归一化，或 `--gain-normalization none` 关闭净收益归一化。
单独使用 `qm9_adaloop_egnn_smoke` 配置默认只训练预测器。

**Checkpoint 与日志**

`last.pt` 每 epoch 保存 model/controller、optimizer、scheduler、task 阶段、transform 和 RNG。
两个阶段均从第一轮起选择 `best.pt`。预测器按最低 oracle validation MAE，
净收益停止器按最低 `validation_normalized_gain_mae`，关闭归一化时按最低 `validation_gain_mae`。
概率停止器按最高 `validation_argmax_accuracy`。并列保留最早一轮。
旧净收益检查点缺少归一化字段时视为 `none`，续训需指定 `model.halting.gain_normalization=none`。
续训须沿用原停止规则。恢复旧概率停止器需添加 `model.execution.inference_rule=stop_probability`。
同阶段恢复使用对应配置，保留原运行的配置覆盖参数，例如：

```bash
python scripts/train.py experiment=qm9_adaloop_egnn_predictor \
  resume=outputs/<predictor_run>/checkpoints/last.pt
python scripts/train.py experiment=qm9_adaloop_egnn_halting \
  resume=outputs/<halting_run>/checkpoints/last.pt
```

`resume` 与 `init_from` 互斥。恢复时保持模型、数据、task（含 phase）、
优化器及 cosine 周期一致；恢复停止器时不需要重新提供第一阶段文件。
旧联合训练 checkpoint 不兼容，不实现从旧 Loop 权重迁移。

`metrics.csv` 的指标按样本数加权。两个阶段分别记录在各自运行目录中。
净收益模式记录 `train_gain_mae` 和 `validation_gain_mae`。开启逐层归一化时还记录
`train_normalized_gain_mae` 和 `validation_normalized_gain_mae`，分别等于 `train_loss`、`validation_loss`。
概率模式的 `loss` 是最优路径 NLL（自然对数）。其训练和逐轮验证的
`argmax_accuracy` 和 `argmax_mae` 均按非条件停止概率最大的最浅层计算。
`oracle_mae` 是逐分子最小绝对误差的均值。`train_executed_depth` 记录训练完整展开的深度 K。

训练结束时，最佳权重在验证集上完整展开一次，
扫描 `trainer.halting_threshold_grid`（Hydra 支持整列表覆盖）。
两种模式都最大化 Oracle 深度命中数，相同时优先选择总停止深度较小、随后阈值较小的方案。
净收益网格可包含任意有限实数，单位与目标性质一致。概率网格仍限制在 [0, 1]。
`validation_threshold_sweep.csv` 记录各候选的指标，`best.pt` 的 `calibration` 保存选定阈值。
预测导出和诊断使用该阈值。独立测试命令将结果写入运行目录的 `test_halting_metrics.json`。

```bash
python scripts/evalHalting.py --checkpoint outputs/HALTING_RUN/checkpoints/best.pt --device cuda:0
python scripts/evalHalting.py --checkpoint outputs/HALTING_RUN/checkpoints/best.pt --thresholds -0.01 0 0.01
```

净收益模式下 `--threshold` 临时覆盖校准值，`--thresholds` 指定扫描列表，`--sweep` 复用校准网格。
扫描对一次完整展开的结果回放，保存 `test_threshold_sweep.csv`，不在测试集选择阈值。

**预测、Oracle 与结构指标**

```bash
python scripts/predict.py --checkpoint outputs/<run>/checkpoints/best.pt --split test
python scripts/predict.py --checkpoint outputs/<run>/checkpoints/best.pt \
  --split validation --mode diagnostic
```

上述停止推理示例应使用停止器阶段 checkpoint；预测器阶段的停止器尚未训练。
自适应默认输出 `test_best_adaptive.csv`，一行对应一个分子，含 hard 预测与停止/执行深度。
diagnostic 输出 `validation_best_diagnostic_by_depth.csv`，含逐层预测、stop_probability 和 stop_score，末轮强制退出时该分数留空。
净收益模式将预测收益写入 stop_score，stop_probability 留空。
所有文件保存 checkpoint 哈希、split ID、checkpoint 的停止策略与阈值 和执行模式。
旧 fixed checkpoint 仍输出原 `*_by_depth.csv`；`evalDepth.py` 仅汇总 fixed 模型。

M0 固定轨迹或 adaptive diagnostic 轨迹均可离线计算 Oracle：

```bash
python -m eqcompute.analysis.oracleDepth \
  outputs/<run>/predictions/validation_best_by_depth.csv \
  --checkpoint outputs/<run>/checkpoints/best.pt \
  --output outputs/<run>/analysis/oracle.csv

python -m eqcompute.analysis.complexity \
  --checkpoint outputs/<run>/checkpoints/best.pt --split validation \
  --output outputs/<run>/analysis/complexity.csv
```

Oracle 按 checkpoint 的训练集 scale 缩放绝对误差，仅输出误差最小的深度；
平局取最浅深度，另保存 normalization 和 scale。错误列为归一化绝对误差，
unit 列标记原目标单位。
检查哈希、性质、单位、深度覆盖和重复行；存在 split_ids.json 时还检查整套样本覆盖。
Oracle 使用标签，仅供分析，不能用于推理或 test 超参选择。

结构指标包括总原子数、重原子数、等权几何中心回转半径（坐标单位 Å）、元素种类数和
自然对数元素熵。暂不包含化学图直径、环数和可旋转键。EGNN 完全图不能用于解释
化学图距离或局部传播范围。

**验收**

```bash
python -m pytest -q
python -m ruff check src tests scripts
```

测试覆盖可手算的路径 NLL、梯度、controller 注册、共享参数、对称性、单节点图、单层概率越阈停止、
CPU/CUDA 非连续图压缩、实际算子工作量、阶段切换、断点恢复、配置归一化切换、
预测/分析 provenance，以及原有模型和固定深度回归。结果见 [验收记录](../VALIDATION.md)。
