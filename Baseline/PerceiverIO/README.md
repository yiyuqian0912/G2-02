# Perceiver IO

[共有数据与动态训练](../README.md) · [结构和张量约定](DESIGN.md) · [测试记录](../VALIDATION.md)

256 个宽度 256 的潜变量通过交叉注意力读入已测块，再经过 8 层、8 头潜变量自注意力。坐标查询通过第二次交叉注意力读取潜变量。解码器按 4096 个查询分块执行，反向时可重算激活。每次拓展保留此前的 token，恒定响应的观测也进入历史。

| 正式配置 | 输入投影前的空间信息 | 空间查询和读出 |
| --- | --- | --- |
| [config.json](config.json) | 16³ 块内每 2³ 体素的五个统计量 | 32³ 个查询，每个查询共享一份注意力结果，分别预测 4³ 个格子 |
| [voxel-input.json](voxel-input.json) | 8³ 块中每个体素的测量特征直接进入可训练投影 | 相同的 32³ 查询和分块读出 |
| [voxel-query.json](voxel-query.json) | 相同的 8³ 逐体素输入 | 128³ 个查询，每个输出格用自己的坐标读取潜变量 |

三项均在全部 2,097,152 个格子上计算训练损失。建议正式对照优先训练 `voxel-input.json`，用相同快照、种子、样本数和评估路径比较另外两种配置。这样可以检验细小界面的位置和逐格查询分别带来多少收益。每种配置使用独立输出目录，归档、多窗和 PPO 接续使用同一配置及其定位器权重。配置间的质量差异仍需训练和验证。

在 G2-02 根目录运行。先按共有说明设置 `DATA`、`RUN` 并准备快照。下列命令演示原分块配置。运行逐体素输入对照时，将 `CFG` 设为 `Baseline/PerceiverIO/voxel-input.json`、`DIR` 设为 `"$RUN/PerceiverIO-voxel-input"`，在共有拓展命令组装 `COMMON` 之前也设置这两个值。

~~~bash
DIR="$RUN/PerceiverIO"
CFG=Baseline/PerceiverIO/config.json
COMMON=(--root "$DATA" --snapshot "$RUN/teacher_snapshot.npz" --device cuda)
python -m Baseline.PerceiverIO.train archive "${COMMON[@]}" --config "$CFG" --output "$DIR/archive"
python -m Baseline.PerceiverIO.infer "${COMMON[@]}" --checkpoint "$DIR/archive/best.pt" \
  --output "$DIR/archive-test"
~~~

四卡使用 `torchrun --standalone --nproc_per_node=4 -m Baseline.PerceiverIO.train archive` 加相同参数。AdamW 默认学习率 3e−4，20 轮，每卡 batch 2，累积 4 个批次。每轮存 `latest.pt`，验证 CE 最低的权重为 `best.pt`。多窗默认每卡 batch 1，累积 4 个批次，学习率 1e−4。`latent_count`、`query_grid`、`query_chunk` 分别控制潜变量数量、查询网格和单次解码开销。支持 BF16 的 GPU 用 BF16 执行网络，概率归一化以 FP64 累加。

~~~bash
python -m Baseline.probe --architecture PerceiverIO --config "$CFG" "${COMMON[@]}"
python -m Baseline.PerceiverIO.training_probe --config "$CFG" \
  --root "$DATA" --snapshot "$RUN/teacher_snapshot.npz" --index 0
~~~

第二条命令在单张 CUDA 卡上取训练折中的同一微批，使用配置中的 batch、梯度累积与 AdamW，做两次更新并输出 JSON。第二次包含已分配的优化器状态。记录分别给出前向、反向和优化器阶段的 PyTorch allocated 与 reserved 峰值，不写权重。[实测结果](../VALIDATION.md#perceiver-io-训练显存与分辨率对照)

使用已有测量时，给 `infer` 重复传入 `--window FILE.npz`。文件字段为 `origin_xyz`（长度 3 的整数数组）、`response_zyx`（实测标量立方体）、`solid_zyx`（同形布尔立方体）。原点可为任意合法整数，当前拓展协议要求窗口无重叠。多个文件依序输出 `prefix-0001.npz` 等累计概率场。Python 接口为 `ObservationMemory.add(Reading)` 和 `log_probability()`，正式拓展环境传入 `zone=704`。

已通过真实样本的 CPU 训练与恢复、双进程 Gloo、独立 PPO 更新、同路径回放、认证 CUDA 拓展和一条正式 128³ 的 CUDA 前向与反向。高性能 GPU 环境还需验证完整预算的长历史吞吐、多卡 NCCL 和训练收敛。
