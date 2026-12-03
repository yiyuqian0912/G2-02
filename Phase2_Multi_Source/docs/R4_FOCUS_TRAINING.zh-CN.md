# 从现有最佳模型续训：四层窗口增强

本轮保留既有 BFS 有效层标签，重点改进 R=4；R≥5 不在本轮训练、模型选择和评价范围内。R 是有效层数，不是物理源数 K。R≥5 不代表原场景错误，也不宣称四个物理源一定只能产生四个 BFS 有效层。

## 训练变化

- 默认从 `outputs/masks_implicit_v6_best16/models/seed_0/best.pt` 续训；目前已完成实验的最佳 epoch 为 46。启动会冻结实际 best、校验与原缓存的签名，保存权重 SHA 与 epoch；不从随机权重开始，不覆盖旧 best/last。
- 模型结构、32 步安全容量、无序形状监督、响应硬约束全部保留。不强行把预测层数截成 4；预测多于真实标签的情况仍由层数监督惩罚。
- **默认只训练新增 R4 窗口**（`--training-data new-only`），旧 309,448 个 R≤4 训练窗口不再参与梯度更新。旧数据与旧权重保留；验证和测试仍使用原 R=1–4 固定子集。任何窗口都不截掉后几层来冒充四层。
- 新增数据仅使用同一冻结训练划分中未使用的真实视窗，沿用原 BFS 标注代码；只有完整分解恰为 R=4 才追加。按场景/源配置/物理窗口去重，限制每配置最多追加 8 个、每几何最多 32 个窗口。
- 默认 `--additional-r4 all`：扫描可用训练视窗并追加所有符合上述规则的 R4。也可明确给整数配额，例如 50000；不足则保存实际数量与缺口并停止，不重复凑数。如果没有任何新四层窗口，也停止并报告。
- 这一步只生成廉价的局部分层答案，不计算源候选位置、不渲染位置概率场。原始数据与原 `mask_protocol.json` 仅在新窗口准备阶段需要；缓存完成后，train/evaluate 可只用本轮缓存、配置及冻结权重。
- 两项损失仍为层数 0.5、形状 0.5；在全是 R4 的新训练集内，统一的 R4 类别权重会在归一化中抵消，不表示额外增加一项损失。增量模式学习率 **2e-6**，全部模块同倍率，**10 轮上限、patience=3**；从继承权重建立新的微调优化器，后续同名运行恢复它自己的 last.pt。
- 最佳模型按验证集 R4 层数准确率与单层形状达标率的平均值选择。R1/R2/R3 各自的层数和形状指标相对初始化验证基线均不得下降超过 0.005，整体层数和形状也有同样保护。没有符合保护条件的改善时保留初始化权重；这不是测试集表现不退化的保证。

## 数据范围与可比性

对当前 345,746 / 12,500 / 12,500 的缓存，旧 R≤4 训练部分有 **309,448** 个窗口，其中 R4 **55,789** 个，本轮默认均不重跑。验证为 **12,145**，测试为 **12,139**。例如新增 50,000 个 R4，则每轮只训练 50,000 个，不是 359,448 个；验证、评价与数据准备耗时仍需另算。

只训练四层数据可能产生灾难性遗忘，特别是让层数分类逐渐偏向 4。小学习率与前三类验证保护只能限制被选作 best 的退化，不保证优化过程中不退化；没有合格改善时 best 保持初始化权重，last 仍用于恢复训练。测试集不参与选权重。

若显式需要旧方案，可用 `--training-data full-replay` 和不同 run-name：它重跑全部旧 R≤4 加新增 R4，学习率 5e-6、最多 30 轮。本次默认不采用该方案，模式改变必须使用新的运行名，不能混用优化器断点。

验证/测试只使用原队列中预先指定的 R≤4 子集，不添加、不重抽、不将训练数据放入评价。原完整队列和旧报告保留；本轮总体结果不可与旧完整队列的总体结果直接比较。

最终会用同一份 R≤4 验证/测试子集重新评估被冻结的 epoch 46 旧模型，输出配对比较。报告保留原窗口数、排除的 R≥5 数量与覆盖率，继续报告响应守恒验收情况，不因未通过守恒而把窗口从两项主要指标分母删除。

## 更新服务器并启动（Mac / 服务器分别执行）

Mac：

```bash
scp -P "$RIND_SSH_PORT" ~/Desktop/RIND_Phase2_Update.tar.gz "$RIND_SSH_HOST":/home/qq/yiyu/
```

服务器：

```bash
cd /home/qq/yiyu
tar -xzf RIND_Phase2_Update.tar.gz
cd RIND_Phase2_Training_Minimal

./run_r4_masks_tmux.sh start all \
  --training-data new-only \
  --additional-r4 all \
  --workers 16 \
  --gpus auto --auto-batch --gpu-reserve-gib 12
```

如果想追加固定数量，用 `--additional-r4 50000`，并设置新的 `--run-name masks_implicit_v6_r4_delta50000`。同名运行的语义配置冻结，不允许修改配额或训练模式混用已有 checkpoint。`all` 是符合去重和多样性限制的全部可用新 R4，不是预先承诺的样本数。

如果旧 `outputs/masks_implicit_v6_r4_focus` 已准备完毕，配置器会在原源缓存和采样参数完全一致时自动复用其中的新增 R4，直接抽取增量缓存，不重新读取原始响应或标注。也可通过 `--prepared-root outputs/YOUR_PREPARED_R4_RUN` 指定；不匹配则明确报错。未准备完成才需要扫描/标注新窗口。

默认源实验、原标签协议位置分别是 `outputs/masks_implicit_v6_best16` 与 `outputs/masks_only_100k`；可用 `--source-root`、`--label-protocol-root` 明确修改。缺失数据或协议会报出路径，不使用人工场景替代。自动找卡、BF16、GPU 解码、自动 microbatch 和 DDP 沿用现有实现；新数据扫描/分层使用现有 CPU/Numba 工作者，训练数值运算使用 GPU。本地无 H20，不能承诺实际利用率或吞吐。

查看/继续：

```bash
./run_r4_masks_tmux.sh status
./run_r4_masks_tmux.sh logs
./run_r4_masks_tmux.sh start train --gpus auto --auto-batch --gpu-reserve-gib 12
```

使用自定义 run-name 时，这几条命令都加相同的 `--run-name`。断开 VPN 后 tmux 继续运行，日志与结果写入磁盘。准备阶段按块断点恢复；训练阶段从 last.pt 恢复。

## 输出

`Phase2_Multi_Source/outputs/masks_implicit_v6_r4_incremental/`：

- `r4_protocol.json`：源缓存签名、范围、随机种子、不可变采样配置。
- `r4_chunks/`：可恢复的新增真实 R4 窗口、掩码、强度与去重标识。
- `r4_preparation_report.json`：实际追加数量、缺口、跳过原因、排除范围。
- `mask_records.json`、`mask_cache/`：训练列表只有新增 R4；验证/测试包含原 R≤4 固定子集，偏移重新压紧；`old_training_windows_replayed=0` 明确记录没有重跑旧训练数据。
- `models/seed_0/best.pt`、`last.pt`、`training.json`：新的权重与训练记录。
- `evaluation/seed_0/primary_metrics.json`、`reference_comparison.json`：两个主要指标、各层数/size 分组及同窗旧模型配对比较。
- `tmux_runs/`：离线日志、命令、退出码。

下载评价结果到独立目录（不下载缓存和权重）：

```bash
# 服务器
tar --exclude='*.pt' --exclude='./mask_cache' --exclude='./r4_chunks' \
    --exclude='./runtime' --exclude='./warm_start' \
    -czf /home/qq/yiyu/rind_r4_results.tar.gz \
    -C /home/qq/yiyu/RIND_Phase2_Training_Minimal/Phase2_Multi_Source/outputs/masks_implicit_v6_r4_incremental .

# Mac
LOCAL="$HOME/Desktop/G2-02/results/r4_incremental"
mkdir -p "$LOCAL"
scp -P "$RIND_SSH_PORT" "$RIND_SSH_HOST":/home/qq/yiyu/rind_r4_results.tar.gz "$LOCAL/"
tar -xzf "$LOCAL/rind_r4_results.tar.gz" -C "$LOCAL"
```
