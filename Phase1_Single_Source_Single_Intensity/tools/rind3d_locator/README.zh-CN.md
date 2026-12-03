# RIND3D 单源位置概率场训练

## 训练与监督

每个样本对应一个 (场景槽位, 视窗, 物理源编号)。仅选该源自身产生自由空间明暗界面、并有 FastLabel v3.4 的 certified 或 certified_stat 证书且 TV 上界 ≤ 0.05 的通道。状态、源编号、全场几何和真实坐标均不进入网络。样本来自已经合并的逐场景标签，未合并场景和不合格通道的计数见 inventory.json。强度用于构造叠加观测，定位网络读取分离后的单位二值响应。训练时用逐源真值响应，部署时同一接口可接分解网络的输出。本实验检验给定正确单层响应时的定位能力。

以 100K v3 实际存储的已认证窗口/源为总体，训练损失为各样本等权的稀疏教师交叉熵。这里保留自然采样及覆盖采样的原始比例。论文若要估计按自然提案频率加权的 T* 总体，需另做带权实验。

训练复用 RIND3D_StudentResearch 的 2,000,417 参数参考模型。GPU 直接在打包的 ZYX 位图上计算六邻接明暗界面，再按位计数，得到 XYZ 顺序的 4×32³ 观测（亮、暗、障碍和边界比例），另读入视窗原点和边长。3D CNN 编码局部特征，16³ 个全局粗格查询通过交叉注意力读取视窗，每个粗格内部预测 8³ 个细格的条件分布。全场 128³ 格的离散质量和为 1，完整落在视窗中的格质量为 0。物理场每边 1024 体素。磁盘只保存小型快照、模型权重及评估结果，直接从原压缩文件读取单源通道。每个 DataLoader 进程保存至多 12 个场景的内存缓存。

## 服务器运行

在 /home/qq/yiyu/RIND3D_Server 下执行。启动器复用原训练环境的 PyTorch 及同一 CPython 版本渲染环境中的 zstandard，默认无需安装包。若 PyTorch 在其他位置，设置 R3D_LOCATOR_PYTHON。环境不同或权限受限时可指定 R3D_DATA_ROOT 和 R3D_LOCATOR_OUT，所有命令复用相同变量。输出目录应位于持久化磁盘上。

```bash
# 256 场景验证，默认 2 个 epoch，使用全部 4,405 / 624 / 548 个样本
bash run_3d_locator.sh start pilot --gpus auto
bash run_3d_locator.sh status pilot
bash run_3d_locator.sh attach pilot

# 正式实验。此例允许全部 8 张卡，请按实际资源选择
bash run_3d_locator.sh start full --gpus 0-7 --epochs 20 --batch-size 8
bash run_3d_locator.sh status full
bash run_3d_locator.sh logs full
```

auto 在进程启动时筛选当前可见、剩余显存至少 20 GiB 的 GPU，可用 --gpu-min-free-gib 调整。此筛选只衡量显存，和渲染同时运行时宜显式分配 GPU，例如 --gpus 6,7；显式列表必须在调度器允许的范围内。训练使用每卡一个 DDP 进程、支持时启用 BF16，细格归一化与损失使用 FP32。--batch-size 是每卡样本数，--workers 是每卡数据进程数（默认 2）。若数据进程在容器内报告共享内存不足，可使用 --workers 0 或扩大 /dev/shm。Ctrl+B 后按 D 可脱离会话。

第一个 full 默认冻结启动时可用的标签，后续启动同一输出自动复用快照，从 latest.pt 最近完成的 epoch 恢复。train/val/test 由 sha256(scene_id) mod 100 按 80/10/10 划分；快照固定场景身份、逐源资格及物理/标签文件哈希。新增数据应使用新的输出目录创建快照。--require-scenes 100000 可明确要求至少十万个有合格标签的独立场景；如果生成活动存在最终拒绝的场景槽位，按实际交付的已认证场景数规划。prepare 可以提前创建快照。维护不同输出时建议同时设置不同的 R3D_LOCATOR_SESSION。

```bash
# 已有部分数据模型与最终数据实验并存的示例
R3D_LOCATOR_OUT=/home/qq/yiyu/rind3d_locator_final \
  bash run_3d_locator.sh start full --gpus 0-7 --require-scenes 100000

# 默认 full 目录单独重做锁定测试
bash run_3d_locator.sh evaluate --gpus auto

# 仅做接线测试可限制样本。请为试跑使用独立输出目录
R3D_LOCATOR_OUT=/home/qq/yiyu/rind3d_locator_debug \
  bash run_3d_locator.sh pilot --gpus auto --epochs 1 --sample-limit 32 --test-limit 16
```

训练默认 AdamW、学习率 0.0003、梯度范数上限 1、每轮验证 CE 选最佳，连续 4 轮无提升早停。可调整 --lr、--patience、--seed、--epochs。恢复使用原学习率、种子、样本配置和全局 batch；允许增加目标 epoch 数。验证和测试各样本精确计数一次。末个训练 batch 的占位项损失权重为 0。独立 pilot 的 all 命令会训练并用最佳验证权重评估。正式训练时通常保留 --test-limit 0、--sample-limit 0（默认）。运行日志记录在输出目录的 tmux 子目录。

## 验收

### 在 H20 上选择 batch 和读取进程数

在训练开始前运行以下命令。它在现有训练折上比较每卡 batch 和每卡读取进程数，使用真实解压、特征、前向传播、梯度、优化器与多卡同步。每组使用同一批有序训练样本，每卡预热 64 条、计时 256 条。每次试验启动新进程，从随机初始化的权重开始。模型检查点保持原样。

```bash
bash run_3d_locator.sh benchmark --gpus auto --bench-batches 8,16,32 --bench-workers 2,4
```

计时前在每张入选卡上逐字节对照 CPU 特征，每个归档尺度抽取一条真实单源层，检查记录随报告保存。每组输出全机每秒训练样本数以及各卡峰值中最大的已分配和已保留显存。推荐组合写入输出目录下本次 `benchmark_*/summary.json` 的 `fastest` 字段。共享服务器的其他任务、文件缓存及当时可用卡数会影响结果。需要更稳定的比较时，可将每卡测量量调至 `--measure-examples 1024`；预热数与测量数均须被所选 batch 整除。训练启动后每轮也会记录实际吞吐，保存在 `epochs/*.json`。全新训练使用所选的每卡 batch 和读取进程数，续训沿用检查点的全局 batch。

默认输出目录为 /home/qq/yiyu/rind3d_locator_pilot 和 /home/qq/yiyu/rind3d_locator_full。

- inventory.json 给出物理场景、已合并且有认证标签的场景及各集合的窗口/源样本数量。
- epochs/*.json 给出每轮训练/验证结果。latest.pt 含优化器状态，best.pt 由验证集选择。
- metrics.json 由锁定测试集生成。full_locked_test 标记是否使用了该快照的全部测试样本。by_example 等权汇总已认证样本，scene_balanced 先在同一场景内平均。另有按视窗边长的结果。
- 均匀基线是在视窗外的体积上均匀采样，部分覆盖的候选格按可用体积赋权。CE gain = CE_uniform − CE_student。信息恢复率 = (CE_uniform − CE_student)/(CE_uniform − H_teacher)，其中的分子与分母使用相同的汇总口径。负值表示该指标低于均匀基线。
- Dice@90 比较教师和学生各自从高到低覆盖 90% 概率质量的区域，分界处的同值格全部保留。报告相同规则下的均匀 Dice 和二者之差。
- 对真源三维欧氏半径 32、64、128 体素，统计球内候选格中心的质量和，分别给出学生、教师、均匀基线及学生减均匀的差值。真实源坐标只在锁定测试时读取。
- paired_scene_mean_ci95 给出按场景配对 bootstrap（1,000 次）的 95% 区间。comparison 的 positive、negative、inconclusive 对应区间全正、全负和跨零。结合 CE、形状和近源质量判断，不预设绝对准确率。
- test_examples.jsonl 可按场景/窗口/源追查。metrics.json 的 examples_directory 指向本次的样例目录。默认从不同测试场景预选 3 个样例，保存全局学生场、稀疏教师场、源坐标、压缩的局部二值响应与障碍掩码及窗口坐标；--save-examples 可调整。模型输出全图的归一化误差逐样本检查，稀疏 CE 同全图取值交叉核验。

物理数据由原服务器包提供。这个增量包不包含原始场景、虚拟环境或预训练权重。

## 解耦与直接学习的配对实验

使用 `run_3d_ablation.sh` 一次顺序训练两套独立模型并做配对测试。训练单位改为窗口，两组共享冻结的场景划分、窗口清单、采样种子、定位器初始权重和优化参数。每个窗口的所有界面源均须有认证位置场。原始数据中的每个源按场景固定的随机强度参与形成总响应，常亮源的背景贡献保留在输入中。对每个终点评分时，将同一窗口所有界面源的认证位置场逐格取最大值，再全场归一化为一个目标。均匀基线仍按视窗外可用体积计算。

| 分组 | 模型实际收到的观测 | 训练监督 | 测试流程 |
|---|---|---|---|
| 解耦（decomposed） | 叠加响应和局部障碍特征、窗口位置和尺度 | 分解头学习无序的逐源可见性和边界特征、有效源数和槽位存在性；共享定位器学习每个真实单层对应的认证位置场 | 预测 1–4 个界面源的局部特征，分别定位，逐格取最大质量后归一化 |
| 直接（direct） | 同一叠加响应和局部障碍特征、窗口位置和尺度 | 一张融合位置场 | 从整个窗口直接输出一张归一化全场位置图 |

两组用相同的 3D 定位骨干（2,000,417 个参数）。解耦组额外有 21,232 个参数，用于在共同的 32³ 特征网格上预测自由区域内的亮响应和边界占比。在本对照中，解耦监督直接取自原生物理源通道。它衡量加入显式分层结构和逐源监督的整体作用。这里的中间量是定位器使用的池化特征，仅计数形成界面的源。原有 `run_3d_locator.sh` 仍可单独测量给定真实单层时的定位表现。

两个模型均从本实验的相同随机骨干初始化训练，各自按**同一验证集的端到端融合场 CE**选最佳轮次与早停。多源窗内逐源定位损失先取平均，每个窗在一轮中占相同权重。验证和测试时模型只收到叠加观测构造的局部特征（响应一阶与二阶矩、障碍和响应边界比例）以及窗口坐标。解耦组自行决定启用哪些槽位。

```bash
cd /home/qq/yiyu/RIND3D_Server
bash run_3d_ablation.sh start pilot --gpus auto
bash run_3d_ablation.sh status pilot

bash run_3d_ablation.sh start full --gpus auto --epochs 20 --batch-size 2
bash run_3d_ablation.sh status full
bash run_3d_ablation.sh attach full
```

`full` 在第一次启动时冻结数据目录中可用的合格窗口。对于正在追加的 100K campaign，可查看 `paired_inventory.json` 核实实际覆盖，最终数据到齐后指定一个新的 `R3D_LOCATOR_OUT` 建快照。`--sample-limit` 和 `--test-limit` 在该实验中以窗口计数。默认输出在 `/home/qq/yiyu/rind3d_ablation_{pilot,full}`。每组有独立的 `latest.pt` 和 `best.pt`。恢复沿用原先的全局 batch、种子、学习率、早停和窗口范围。

`paired_metrics.json` 记录锁定快照上的 CE、相对均匀的 CE 增益、KL、信息恢复率、Dice@90 和真源半径 32/64/128 体素内的质量。近源质量在窗口中对各个有标签的真源分别测量后取平均。查看 `by_interface_source_count` 可区别单源界面与多个源同时形成界面的窗口。主表 `scene_balanced` 先在场景内平均，`paired_scene_ci95` 对相同测试场景做 1,000 次配对 bootstrap。名称以 `decomposed_minus_direct_` 开头的差值为解耦减直接，所列指标均为较高更好。`paired_test.jsonl` 保存逐窗评分，`examples/` 保存同一视窗的两组预测、融合标签和可评估源的真实位置。首次评估先比较增益和不确定区间，绝对门槛待实际数据结果确定。
