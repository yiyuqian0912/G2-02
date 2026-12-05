# Perceiver IO

[共有数据与动态训练](../README.md) · [结构和张量约定](DESIGN.md) · [测试记录](../VALIDATION.md)

正式模型从 16³ 世界坐标块形成输入 token，块内二体素子格的五个统计通道送入可训练嵌入。256 个宽度 256 的潜变量读入任意数量的已测块，再经过 8 层、8 头潜变量自注意力。32³ 个坐标查询读取潜变量，每个查询独立输出 4³ 个子格 logits，组成 128³ 的世界输出。解码器分块执行并可重算训练激活。每次拓展保留此前的 token，恒定响应的观测也进入历史。

在 G2-02 根目录运行。先按共有说明设置 `DATA`、`RUN` 并准备快照。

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
~~~

使用已有测量时，给 `infer` 重复传入 `--window FILE.npz`。文件字段为 `origin_xyz`（长度 3 的整数数组）、`response_zyx`（实测标量立方体）、`solid_zyx`（同形布尔立方体）。原点可为任意合法整数，当前拓展协议要求窗口无重叠。多个文件依序输出 `prefix-0001.npz` 等累计概率场。Python 接口为 `ObservationMemory.add(Reading)` 和 `log_probability()`，正式拓展环境传入 `zone=704`。

已通过真实样本的 CPU 训练与恢复、双进程 Gloo、独立 PPO 更新、同路径回放、认证 CUDA 拓展和一条正式 128³ 的 CUDA 前向与反向。高性能 GPU 环境还需验证完整预算的长历史吞吐、多卡 NCCL 和训练收敛。
