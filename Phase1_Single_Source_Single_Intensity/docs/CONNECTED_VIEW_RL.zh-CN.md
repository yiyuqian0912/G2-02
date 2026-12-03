# 连通不规则观测视窗：扩展、修剪与精确定位

2026-11-08。目标是在累计观测预算内，提高单源坐标定位的准确性。冻结已有Phase1定位器，训练独立PPO策略选择一个非空、四连通的观测块集合。本版的空间最小单元是完整16×16块；尚不是逐像素编辑，也不保证找到全场数学意义上的最优视窗。

## 运行

2026-11-09通信修复：旧版在验证阶段使用默认NCCL组的`gather_object`，日志出现异常的“超过1EB”分配。现已将结果和控制消息移到独立CPU/Gloo组，分块传输并预先检查长度、顺序和校验和。模型与优化器仍在GPU；无需重新生成教师或丢弃已有断点。该错误的底层起因尚不能仅凭原日志确定。

更新包后，可先运行真实设备通信自检（不读取数据或训练模型）：

```bash
cd /home/qq/yiyu/RIND_Phase2_Training_Minimal
./run_single_source_rl.sh train --check-communication \
  --gpus auto --gpu-min-free-gib 24 --gpu-max-utilization 100
```

每个rank应打印3轮`communication probe ... passed`。至少两个rank才检验跨卡通信；单rank输出会注明没有检验跨进程路径。该自检支持`train`入口，不能使用`all --check-communication`，因为`all`会先执行单进程prepare。

沿用服务器现有单源100k原始数据和Phase1最佳权重，无需重新生成位置教师。使用新实验名，旧选路结果和Phase1权重保留。

```bash
cd /home/qq/yiyu/RIND_Phase2_Training_Minimal

./run_single_source_rl.sh all --gpus auto --gpu-min-free-gib 24 --gpu-max-utilization 100 \
  --run-name single_source_rl_connected_view_full \
  --config configs/active_rl_connected_view_full.json
```

这是前台运行，需保持SSH连接。中断后用相同命令恢复；只训练可将`all`改为`train`，只生成指标与图改为`evaluate`。断点包含策略、优化器和场景覆盖；未完成轨迹重新开始。新输入及动作头与旧RL策略不兼容，本版重新训练选路器；已有Phase1定位网络保持冻结并完整复用。

需要tmux时仍可使用：

```bash
./run_single_source_rl_tmux.sh start all --gpus auto --gpu-min-free-gib 24 --gpu-max-utilization 100 \
  --run-name single_source_rl_connected_view_full \
  --config configs/active_rl_connected_view_full.json
./run_single_source_rl_tmux.sh status --run-name single_source_rl_connected_view_full
```

`--gpus auto`自动选择满足空闲显存和近期利用率条件的全部GPU，一进程一卡；也可指定卡数。放宽后的默认条件为：三次采样的最少空闲显存≥24 GiB、最高利用率≤100%。允许已有进程及正在计算的GPU参与，不再要求低利用率；不会终止已有任务。

`--gpu-min-free-gib`和`--gpu-max-utilization`均可覆盖默认值，利用率范围0–100。也支持环境变量`RIND_RL_MIN_FREE_GIB`与`RIND_RL_MAX_UTILIZATION`，命令参数优先。它们仅控制选卡，不限制或预留实际显存；GPU在启动后仍可能被其他任务占用。共享高负载GPU不一定提高总吞吐。

若要进一步放宽，可显式使用`--gpu-min-free-gib 16 --gpu-max-utilization 100`，但显存余量更紧。恢复严格选择可用`--gpu-min-free-gib 32 --gpu-max-utilization 20`。这些运行参数不改变模型或数据协议，同一实验名可继续恢复；前台和tmux入口均支持。

## 两种区域与五档预算

- `U`：所有曾经测量的块。费用为`256×|U|`，包含初始块，删除不退还费用。
- `A⊆U`：当前保留的块，必须非空且四连通。位置分布只由这些块的证据得到。
- 未测量块的响应不会进入策略输入。重新启用已测量块不收费、不调用定位器。

| 预算像素 | 最多唯一测量块 | 占1024×1024全场 |
|---:|---:|---:|
| 4,096 | 16 | 0.390625% |
| 16,384 | 64 | 1.5625% |
| 65,536 | 256 | 6.25% |
| 131,072 | 512 | 12.5% |
| 262,144 | 1,024 | 25% |

训练每条轨迹随机选择一档预算。评价在同一批场景和固定起点上逐档进行，记录预算上限和实际花费。预算用尽仍允许删除或启用已知块；每条轨迹动作数上限为`min(max_steps, edit_step_multiplier×预算块数)`，默认系数2、全局上限2,048。反复修剪可能先耗尽动作额度，不能因此声称已花完像素预算。

继承Phase1全部独立场景划分，训练/验证/测试预计80,000/10,000/9,872，以实际协议为准；测试排除此前审阅的128个场景及同几何组。训练至少500次更新，并要求每个训练场景至少完成一条轨迹；访问不足会继续训练。验证固定128场景、所有五档预算选优，最终完整验证与测试均按五档评价。

## 动作和连通性

动作包含停止、添加一个边缘块、删除一个保留块。添加从**当前保留视窗**的完整四邻接边缘选择，可以启用已测量的块，也可以付费测量新块。可删除初始块，但不能删除最后一块。

删除前用迭代Tarjan算法检测割点，禁止把视窗拆为两部分。允许L形、条带、分支和带孔区域。这里的连通性是观测块集合的空间连通性，不表示传感器或机器人能穿越障碍物。

## 可撤销的概率融合

每个新测量块独立调用Phase1一次，获得全场概率质量`P_i(s)`。仅对当前保留且非恒定的块计算：

\[
m_A(s)=\min_{i\in A,\ i\text{有效}}P_i(s),\qquad
P_A(s)=m_A(s)/\sum_u m_A(u).
\]

全亮/全暗块照常收费，但按中性证据处理；若所有保留块都恒定，返回均匀先验。使用原始每块概率的log值，禁止对前次归一化结果递归取min。删除会撤销该块造成的压制，重新启用会恢复该块证据。保留集合不变时，结果与操作顺序无关。

实现用GPU最小值树维护原始log概率，单块修改约为`O(N log B)`，`N`为位置候选数，`B`为可测量块数。没有为每次删除重算整个观测历史。恒定块增删跳过树更新，已测量块的原始预测保留到轨迹结束。

显式零值约束交集为空时返回冲突，不用均匀分布掩盖问题。当前冻结Phase1输出有限log概率，通常不会产生真正空交集。这仍是最小值共识分布，不是精确贝叶斯后验；增加预算并不保证误差单调下降。

本版候选间距从16调整为**8像素**，1024场景对应16,384个全场候选点。定位器直接查询更密坐标，不重训Phase1；此举提高输出分辨率，不保证模型本身能达到8像素精度。观测块仍为16×16，两种大小不同。

## 奖励与模型

训练质量函数为：

\[
Q(A)=-\log(1+d_{MAP}/16)
 +0.1\,[\log(M_{16}+10^{-8})+\log(M_{32}+10^{-8})]/2.
\]

`d_MAP`为最高概率候选到真源的距离；`M16/M32`为真源邻域概率质量。每个动作（包括停止）奖励为`Q_after−Q_before−0.001`，折扣为1。误差是主要项，正确邻域质量为辅助项；没有单独奖励位置熵降低，也没有以面积最小为主目标。参数可在配置中修改。

对一条轨迹，奖励和严格为`Q_final−Q_initial−0.001×动作数`，因此原样删除再加回不会凭空获益。验证选优使用最终Q，优先看定位质量。真源坐标仅用于奖励、评价和图中标注，不进入Actor或Critic。

策略保留空间CNN，输出每块的添加分数、删除分数及停止分数。8个图像通道为：已观测响应均值、测量覆盖、当前保留掩码、融合log概率、每块原始预测熵、最近操作块、x/y坐标。8个标量包含预算、动作进度、保留面积、有效块比例和最近操作坐标。原始块熵是已测量预测的描述特征，不作为集中度奖励。

Phase1推断、概率树、奖励与PPO计算在选定GPU上；文件读入和轻量拓扑/调度 bookkeeping在CPU。现阶段没有H20实测吞吐，不能宣称算力已满载或新策略优于旧策略。

验证结果、场景调度状态、验证分数和控制消息只通过CPU/Gloo传输，不再调用GPU对象集合通信。每条消息先交换固定长度CPU头部，检查阶段、序号、长度及错误状态；结果按512条一批、字节按4MiB分块。长度异常会在分配前报错，避免按照异常值申请GPU内存。分配上限针对每批消息，不限制总测试场景数。

日志新增模型组/控制组初始化、DDP开始/完成、验证开始/本地结束/汇总完成，以及验证阶段的周期进度。`training.json.metadata_transport`记录`cpu-gloo-bounded-v1`。RL的tmux运行默认关闭C++栈符号化，保留Python异常栈；需要额外C++调试时可设置`RIND_RL_CPP_STACKTRACES=1`。

## 结果与可视化

目录：

```text
Phase1_Single_Source_Single_Intensity/outputs/active_rl/
  single_source_rl_connected_view_full/
```

`evaluation/report.zh-CN.md`及`metrics.json`包括各预算下的平均/中位/P90定位误差、Recall@8/16/32、真源邻域质量、实际测量像素、保留像素、删除与启用次数、最终连通率，以及几何场景聚类的配对bootstrap区间。

对照包含随机扩展、紧凑扩展、基于已知响应边界扩展、随机增删、训练前策略；都使用同一定位器、融合、起点及预算，没有预读待观测响应。前三者为只扩展对照，随机增删及PPO可编辑。

`index.html`链接各预算的代表轨迹。每页可播放每一步：未观测区域为灰色，已测量但删除的块变淡，当前保留块显示青框；同时显示操作块响应、该块原始概率及当前保留集合的融合概率。删除步骤会清楚显示费用保持不变和证据撤销。

NPZ保存每步融合/原始概率、`raw_log_probability`、共同候选坐标和`retained_mask`。重新计算融合时应使用原始log概率，避免float32概率下溢被误当成物理零值。JSON保存完整动作及费用记录。指标覆盖整个测试集，代表图不替代总体统计。

训练和评价完成后，服务器打包可视化与指标（排除权重快照）：

```bash
RUN=/home/qq/yiyu/RIND_Phase2_Training_Minimal/Phase1_Single_Source_Single_Intensity/outputs/active_rl/single_source_rl_connected_view_full
tar --exclude='*.pt' -czf /home/qq/yiyu/rind_rl_results.tar.gz \
  -C "$RUN" protocol.json training.json training_schedule.json evaluation figures index.html
```

Mac下载并打开：

```bash
LOCAL="$HOME/Desktop/G2-02/results/single_source_rl_connected_view_full"
mkdir -p "$LOCAL"
scp -P "$RIND_SSH_PORT" "$RIND_SSH_HOST":/home/qq/yiyu/rind_rl_results.tar.gz "$LOCAL/"
tar -xzf "$LOCAL/rind_rl_results.tar.gz" -C "$LOCAL"
open "$LOCAL/index.html"
```

## 可核验性质与局限

在环境仅接受合法动作的条件下，非空连通性由初始单块、边缘添加及禁止删除割点归纳保持。费用恰等于唯一测量块数乘256。最小值树对当前保留字段取min，故能撤销删除项，且与相同保留集合的操作顺序无关。这些是实现不变量，不是全局最优选窗定理。

单元测试包含独立连通性判定、长链/环、预算耗尽后修剪、删除与启用不重复测量、概率树与直接重算对照、冲突回滚、真值隔离、反向传播、串并行评价及断点恢复。真实小规模数据流程用于检验接口；正式100k训练的精度提升、最佳预算与运行效率需要服务器结果判断。

通信修复已通过本地四进程CPU/Gloo检查：不等长与空结果、分块传输、模拟1EB长度拒绝、阶段错序拒绝、序列化错误同步。另已跑通四进程真实小数据训练/评价（部分rank无验证或测试场景），并恢复为单进程续训。H20/NCCL仍需服务器自检与实际验证确认。

通信行为依据[PyTorch 2.4.1源码](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/distributed/distributed_c10d.py)：NCCL对象集合通信会把序列化字节放到GPU，先交换长度再调整缓冲区。类似1EB症状也有[上游记录](https://github.com/pytorch/pytorch/issues/145965)，但这不能证明本项目与该记录具有相同底层根因。

新观测块可能包含真源，保持实际选路分布，不按真源位置筛除；这可能超出Phase1原训练窗口分布。几何划分审计覆盖Phase1发布数据及权重保存的场景划分；定位器追加的Phase2残差层尚未独立完成跨数据集几何隔离审计，`protocol.json`保留该限制。
