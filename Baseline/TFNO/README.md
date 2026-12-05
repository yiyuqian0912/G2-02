# Tensorized Fourier Neural Operator

[共有数据与动态训练](../README.md) · [结构和张量约定](DESIGN.md) · [测试记录](../VALIDATION.md)

正式模型在世界对齐的 128³ 网格累积所有已测体素。首选 [voxel-input.json](voxel-input.json) 在每个 8³ 块中直接对每个体素的五项特征做可学习的投影，形成 20 个通道。原 [config.json](config.json) 先对固定的 2³ 子格取均值，可作为输入分辨率对照。两者都结合覆盖比例、观测尺度、观测掩码和 XYZ 坐标，输入官方 NeuralOperator 三维 TFNO。配置为 4 层、隐藏宽度 64、三个轴各 16 个模式及 rank 0.12 的 Tucker 分解。FFT 保持 FP32，谱块可按层重算激活。官方 `ComplexTucker` 以实部和虚部存储参数供 DDP 同步，谱运算仍使用复数。每加入一窗，就从累积的观测网格重新预测全局场。

在 G2-02 根目录运行。在共有说明的环境中安装 `Baseline/TFNO/requirements.txt`，设置 `DATA`、`RUN`。

~~~bash
DIR="$RUN/TFNO"
CFG=Baseline/TFNO/voxel-input.json
COMMON=(--root "$DATA" --snapshot "$RUN/teacher_snapshot.npz" --device cuda)
python -m Baseline.TFNO.train archive "${COMMON[@]}" --config "$CFG" --output "$DIR/archive"
python -m Baseline.TFNO.infer "${COMMON[@]}" --checkpoint "$DIR/archive/best.pt" \
  --output "$DIR/archive-test"
~~~

四卡使用 `torchrun --standalone --nproc_per_node=4 -m Baseline.TFNO.train archive` 加相同参数。归档训练使用 AdamW，学习率 3e−4，默认每卡 batch 1、累积 8 个批次、20 轮。多窗微调每卡 batch 1、累积 4 个批次、学习率 1e−4。显存随 padding、隐藏宽度、批量及 FFT 工作区变化。6 GB 笔记本在默认正式配置的前向 FFT 阶段触到显存上限。先在目标设备运行正式探针，再确定训练批量。

~~~bash
python -m Baseline.probe --architecture TFNO --config "$CFG" "${COMMON[@]}"
~~~

已有测量可以经 `infer --window FILE.npz` 输入。文件字段为 `origin_xyz`、`response_zyx`、`solid_zyx`。任意合法原点使用体素在世界坐标中的实际覆盖。依序重复 `--window` 形成无重叠历史，并保存每个前缀的全局概率。Python 接口同样使用 `ObservationMemory.add(Reading)` 与 `log_probability()`。

已通过官方算子的真实样本前向与反向、权重和优化器恢复、双进程 Gloo、独立 PPO 更新、同路径回放和认证 CUDA 拓展。正式逐体素输入在 CPU 上完成了三个完整预算的 128³ 终点推理和单窗反向。在目标 GPU 上还需验证长历史训练显存、多卡 NCCL 与训练收敛。[三档预算验收](../VALIDATION.md#三档实际预算)
