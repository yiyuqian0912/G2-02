# 3D 窗口响应分解训练

给定窗口的叠加响应和同尺寸的局部障碍掩码，学生输出有效层数、每层的原始分辨率二值掩码及正强度。该任务使用已有 3D 窗口归档，独立保存标签和权重。

## 运行

在装有更新包的 RIND3D_Server 目录运行。pilot 默认训练 2 轮，full 默认 20 轮；两者均先准备标签，再训练并用最佳验证权重评估测试集。

```bash
bash run_3d_decomposition.sh start pilot --gpus auto
bash run_3d_decomposition.sh status pilot
bash run_3d_decomposition.sh start full --gpus auto --label-workers 4 --batch-size 64 --epochs 20
bash run_3d_decomposition.sh attach full
bash run_3d_decomposition.sh status full
```

默认全量数据在 /home/qq/yiyu/rind3d_100k_v3，输出在 /home/qq/yiyu/rind3d_decomposition_full，tmux 会话同名 rind3d_decomposition_full。可以用 R3D_DATA_ROOT 和 R3D_LOCATOR_OUT 分别指定数据与实验输出。相同命令可从已发布的标签分片和最后完成的 epoch 恢复。前台仅准备全量标签可运行 `bash run_3d_decomposition.sh prepare --label-workers 4`。单独评估已有最佳权重可用 `bash run_3d_decomposition.sh evaluate --gpus auto`。

## 数据与监督

每个物理场景内沿用定位器的随机强度生成规则，种子为 11，强度下限为 0。生成器从归档二值通道合成 float64 叠加响应。RDS 只读测得的标量和窗内障碍，使用上升量联合播种、按共享面计数的 κ 核对与原尺度逐层剥离。自由体素响应恒定的窗口和未完成分解的窗口单独计数。完整分解中的全亮层及 5 层以上的窗口均保留。同一可见图样可能代表多个源，监督目标为 RDS 的有效层集合。指标衡量学生复现该集合的能力。

相邻且标量相同的自由体素构成一个区域。每个 RDS 掩码都是这些区域的并集，按区域存储一个成员位即可无损记录原尺度标签。模型从区域强度、体积、质心、包围盒和共享面邻接编码局部几何。学生输入由观测构造，真源位置、逐源通道、教师剥离顺序和中间残差均未进入前向计算。训练、验证、测试使用与两个定位器相同的 scene_id 哈希分折（80/10/10）。

## 预测与目标

图编码器汇集邻接与窗口特征，层数头预测有效层数。共享的循环解码器读取自己的状态和剩余响应，依次提出可重叠的二值层。每步按当前支持上的最小剩余响应扣减，后续步骤可继续处理未解释部分。区域按原始体素数加权，因此损失与 IoU 保留体素尺度。

训练前向展开训练集可见最大层数。损失对前 R 个提议与 R 个教师标签做最小总代价的一对一匹配，提议顺序自由；R 只用于损失。推理按预测层数取有效前缀。训练目标等权结合归一化层数交叉熵与逐层形状损失，后者等权结合 BCE/log(2) 和 Dice 误差，先按窗口平均。评价时缺失的预测层按 IoU=0 计入分母。超过训练容量的真实测试层也进入分母。

强度由预测掩码与已知响应进行 float64 拟合。仅当每个有效层非空、彼此不同、具有正强度，并且每个自由体素的剩余响应都在 [0, 1e-9] 内时才接受输出。未通过时返回 unresolved。重建是硬约束。可通过 `Decomposer.decompose_window(response, obstacle)` 对一个 Z,Y,X 窗口做独立推理；complete 时返回可展开使用的 Z,Y,X 掩码与拟合强度。

## 检查训练

- `inventory.json` 记录场景数、各分折的层数与窗口尺寸分布、跳过原因和标签签名。准备过程为 CPU 分片并行，已完成分片可复用。
- `epochs/*.json` 记录训练损失及每轮验证指标。验证集的层数准确率与单层 IoU≥0.90 达标率等权选择 `best.pt`，`latest.pt` 用于恢复优化器。
- `metrics.json` 记录最佳模型在锁定测试集上的层数准确率、单层达标率、按 R 分层结果、保守重建通过率以及训练集众数预测基线。主指标覆盖全部可评估窗口，强度 MAE 的分母单列为通过约束且成功配对的层数。
- `--batch-size` 是每卡每次更新的窗口数。不同大小的区域图在同一优化批内按大小分组，`--batch-nodes`（默认 16384）限制每个微批的填充节点数；超出此值的单图独立处理。CUDA 支持时用 BF16，多卡用 DDP，每个逻辑批仅同步一次梯度。吞吐与显存需在目标 GPU 上实测。
