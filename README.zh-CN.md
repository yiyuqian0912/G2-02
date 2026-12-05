# RIND / G2-02

[完整研究链路报告](docs/RIND_RESEARCH_CHAIN.zh-CN.md) · [实验状态](docs/PROJECT_STATUS.zh-CN.md) · [English](README.md)

目标是在学生不知道全场障碍物几何的情况下，从局部响应反演驱动源位置，并通过同场景多视窗观测逐步减少不确定性。物理模型为正强度、二值可见性、无距离衰减的线性叠加。

## 当前主线

1. **Phase1定位**：单贡献响应与窗口位置 → 全场源位置概率。已有正式测试结果。
2. **Phase2分层**：原始多源响应与窗口位置 → 有效层数、无序二值贡献掩码。v6在学生内部自主减去单层贡献，只监督最终层数和掩码；本地已回收的正式测试为层数94.63%、单层IoU≥0.90通过率88.02%。复杂窗口仍有大量守恒拒绝，完整分析见[结果审核](Phase1_Single_Source_Single_Intensity/docs/BEST16_RL_RESULTS_REVIEW.zh-CN.md)。
3. **RL主动观测**：冻结Phase1定位器，独立训练小型空间Actor–Critic选择16×16观测块。只扩展版已有9,872个测试几何的正式结果；可修剪版支持新增、删除、重新启用和停止，训练已完成、完整评价待补。完整多源闭环仍需跨窗贡献关联。

当前关注层数预测准确率与单层IoU≥0.90通过率，两项等权。完整响应是守恒约束，不是v6重建loss。教师剥离顺序、中间残差、强度和真源编号不进入学生前向。有效层数R不等于物理源数K；32为兼容已有复杂标签的执行上限。

方法、证据、负结果、指标口径与研究限制见[完整报告](docs/RIND_RESEARCH_CHAIN.zh-CN.md)。

## 三维阶段

**Phase3：RIND3D v0.1 三维单源。** [`Phase3_Single_Source_3D/`](Phase3_Single_Source_3D/README.md) 读取已发布的 RIND3D v0.1 数据：1,000 个认证三维场景、256,000 个观测窗口。
* 提供受限局部观测加载、认证物理查询、交互式场景查看器和探索性的自适应八叉树教师，使用独立的 `uv` 环境。
* [下载 RIND3D-v0.1.tar.zst](https://drive.google.com/file/d/1PmMp39En-uc4QTgACd_EpS4mTZ3wO7yx/view?usp=drivesdk)：633,273,091 字节，SHA256 `1f5a2ff2bd9ac4a479a074b33e0d06f160706e4369b199144ee117693913ee1e`。安装与查看器用法见 Phase3 README。

**Phase4：RIND3D-100K 三维多源。** 研究在三维多源世界中如何仅凭有限的局部观测推断源的全局位置。
* 流水线包括认证的物理渲染、FastLabel 高效概率标注和 Student 训练。
* 详见 [`Phase4_Multi_Source_3D/README.md`](Phase4_Multi_Source_3D/README.md)。
* [外部三维基线](Baseline/README.md) 提供 Perceiver IO 和 TFNO 的归档训练、多窗推理与动态拓展对照。

## 目录职责

下一轮为[R4增量续训](Phase2_Multi_Source/docs/R4_FOCUS_TRAINING.zh-CN.md)：从上述实验最佳epoch46初始化，**只训练新增真实、不重复R4**，旧训练窗口不重跑，明确排除R≥5。固定R≤4验证/测试子集保护前三类，并在同一子集重新评估旧模型；没有合格改善则保留原最佳权重。启动：

```bash
./run_r4_masks_tmux.sh start all --training-data new-only --additional-r4 all --workers 16 \
  --gpus auto --auto-batch --gpu-reserve-gib 12
./run_r4_masks_tmux.sh status
```

默认输出`outputs/masks_implicit_v6_r4_incremental`。`all`追加所有符合去重和多样性限制的可用新R4；没有新数据则报告并停止。旧R4准备缓存参数相符时会自动复用，模型结构、教师BFS规则和原权重保持，R不等于真实光源数。只训练R4可能遗忘前三类，小学习率和验证保护用于控制被选权重的退化。

| 路径 | 内容 |
|---|---|
| `Phase1_Single_Source_Single_Intensity/` | 单贡献物理教师、模型、训练、评价与位置场浏览器 |
| `Phase2_Multi_Source/src/rind_phase2/` | 多源数据、几何遮挡、加权响应和候选工具 |
| `Phase2_Multi_Source/research/implicit_slots/` | 当前分层学生、标签缓存、训练、指标和旧权重对比 |
| `Phase2_Multi_Source/research/layered_residual/` | 逐层教师、共享候选渲染、历史定位实验与浏览器 |
| `Phase2_Multi_Source/research/active_observation/` | 新增像素预算、移动/扩窗环境及参考策略 |
| `Phase2_Multi_Source/dataset_update/` | 安装数据、随机强度派生、重复几何安全拼接 |
| `Phase3_Single_Source_3D/` | RIND3D v0.1 数据接口、场景查看器、认证物理查询与单源教师实验 |
| `Phase4_Multi_Source_3D/` | RIND3D-100K：生成器、认证后验标注（tau-pencil、FastLabel）、100K 数据流水线与 Student 研究 |
| 各阶段的 `configs/`、`tests/`、`docs/` | 版本化实验、回归测试、方法及运行文档 |
| `docs/` | 跨阶段研究报告、状态和紧凑证据 |
| `tools/` | 仓库检查、从正式源码构建服务器包 |

Phase1的 `part_e/`、`student_baseline/` 仍是运行依赖。历史训练入口和配置用于复现旧权重；当前版本无需复制另一套源码目录。

## 环境

在G2-02根目录运行：

```bash
./setup.sh
export RIND_PYTHON="$PWD/.venv/bin/python"
```

安装器在用户目录准备Python 3.12和固定依赖，无需sudo/snap。默认CUDA 12.4；CPU安装可用 `RIND_TORCH_BACKEND=cpu ./setup.sh`。已有环境直接设置 `RIND_PYTHON=/absolute/path/to/python`。

原始数据需单独安装，见[多源数据说明](Phase2_Multi_Source/dataset_update/README.zh-CN.md)及[Phase1服务器说明](Phase1_Single_Source_Single_Intensity/docs/SERVER_100K_MULTISCALE.zh-CN.md)。已有完整分层缓存和旧v5最佳权重时，v6训练无需原始ZIP或重新渲染位置教师。

## 当前训练与评价

以下源目录是服务器上一轮大实验示例；必须包含完整 `mask_records.json`、`mask_cache/` 与v5 `models/seed_0/best.pt`。缺失时明确报错，不回退到小数据集。

```bash
unset RIND_MASKS_CONFIG RIND_DECOMPOSITION_CONFIG RIND_TMUX_SESSION
./run_implicit_masks_tmux.sh start all \
  --source-root outputs/masks_disentangled_v5_complex245746 \
  --expected-source-epoch 16 \
  --run-name masks_implicit_v6_best16 \
  --session rind_v6_best16 \
  --gpus auto --auto-batch
./run_implicit_masks_tmux.sh status --session rind_v6_best16
```

全部原训练记录及追加复杂窗保留，验证/测试名单不变；真实数量以缓存索引和日志为准。任务在tmux后台运行，可断开SSH/VPN。再次启动复用配置与epoch末的 `last.pt`，不承诺恢复到中断batch。

```bash
./run_implicit_masks_tmux.sh logs --session rind_v6_best16
./run_implicit_masks_tmux.sh attach --session rind_v6_best16
./run_implicit_masks_tmux.sh start evaluate --session rind_v6_best16 --gpus auto
```

最后一条只做正式评价。上述命令的新输出位于 `Phase2_Multi_Source/outputs/masks_implicit_v6_best16/`，保留旧权重，并检查继承的最佳轮次为16：

- `models/seed_0/best.pt`、`last.pt`：最佳模型与恢复断点。
- `training_summary.json`、`models/seed_0/training.json`：训练记录。
- `evaluation/seed_0/primary_metrics.json`：两个主要指标及分层结果。
- `evaluation/seed_0/reference_comparison.zh-CN.md`：相同名单上的旧最终best/新best对比；旧训练未完成时记录pending。
- `tmux_runs/`：持久日志、执行命令、退出码。

当前运行和加速细节见 [best16续训说明](Phase2_Multi_Source/docs/V6_BEST16_RUN.zh-CN.md)，完整协议见 [v6说明](Phase2_Multi_Source/docs/SEQUENTIAL_COUNT_SHAPE.zh-CN.md)。历史v1–v5、数据扩充、诊断、槽数搜索与动态观测入口集中在 [Phase2文档索引](Phase2_Multi_Source/docs/README.zh-CN.md)。旧定位浏览器仍可用于对应旧产物，当前纯分层结果不自动获得完整位置场可视化。

## 检查与服务器包

```bash
"$RIND_PYTHON" tools/check_repo.py
"$RIND_PYTHON" tools/package_update.py
```

默认生成 `dist/RIND_Phase2_Update.tar.gz`；解压前缀固定为 `RIND_Phase2_Training_Minimal`。可以用 `--output /path/to/RIND_Phase2_Update.tar.gz` 指定同名目标。源码包不含原始数据、缓存、虚拟环境、权重或逐窗结果。

本地的这些实验产物仍保留，由 `.gitignore` 排除。GitHub保存源码、配置、测试、方法与紧凑证据。维护规则见 [仓库整理约定](docs/REPOSITORY_MAINTENANCE.zh-CN.md)。

## 单源RL动态选窗（独立实验）

最新连通视窗版支持**边缘添加、删除非割点块、重新启用和停止**，分别记录测量区域与保留区域。五档累计像素预算为4,096/16,384/65,536/131,072/262,144；删除不退款，融合会撤销该块证据。定位候选间距8像素，复用冻结Phase1权重；新选路器使用独立实验名。

```bash
./run_single_source_rl.sh all --gpus auto --gpu-min-free-gib 24 --gpu-max-utilization 100 \
  --run-name single_source_rl_connected_view_full \
  --config configs/active_rl_connected_view_full.json
```

2026-11-09修复验证结果汇总通信：使用独立CPU/Gloo分块通道并检查消息长度/阶段，避免GPU对象汇总申请异常巨量显存；模型和PPO仍在GPU。更新后可先运行`./run_single_source_rl.sh train --check-communication --gpus auto`，通过后用原实验名续训。

该可修剪版已完成80,000个训练场景覆盖，策略约105K参数；完整评价因进程等待超时退出，尚无正式测试对照。前台、tmux、续训、下载及逐步修剪可视化见 [连通不规则视窗指南](Phase1_Single_Source_Single_Intensity/docs/CONNECTED_VIEW_RL.zh-CN.md)。下方保留已有完整测试结果的只扩展版。


冻结已有Phase1定位器，训练选路策略。新版从一个16×16块开始，每次在整个已观测区域的四邻接边缘添加一个新块；独立查询Phase1，保留原始小窗概率的逐点最小值，再归一化。新增全量配置，继承全部80,000/10,000/10,000场景划分，测试排除上轮审阅的128个场景；以实际解析数量为准。每个训练场景至少完成一条轨迹后才允许结束。原64块乘积融合实验保留。

```bash
./run_single_source_rl_tmux.sh start all --gpus auto \
  --run-name single_source_rl_frontier16_minimum_full \
  --config configs/active_rl_frontier16_minimum_full.json \
  --phase1-run outputs/experiments/phase1_100k_multiscale_h20_memmap \
  --data-root data/raw/phase1-single-source-100k
./run_single_source_rl_tmux.sh status --run-name single_source_rl_frontier16_minimum_full
```

运行、融合定义、参数与逐步HTML可视化见 [16块最小值版指南](Phase1_Single_Source_Single_Intensity/docs/FRONTIER16_MINIMUM_RL.zh-CN.md)。服务器原v1已完成128场景测试：观测扩展有效，但PPO未证明优于随机或直接扩窗；详见 [审核报告](Phase1_Single_Source_Single_Intensity/docs/results/rl_single_source_v1_review.zh-CN.md)。后续16块只扩展版已完成80,000训练场景覆盖和9,872个测试几何评价：65,536像素预算下，PPO/随机平均MAP误差为307.38/478.97px，Recall@32为6.31%/3.13%。该版本有相对收益，但绝对定位仍不精确，不代表最新可修剪版的成绩。真源只用于训练奖励及离线评价，不进入策略。
