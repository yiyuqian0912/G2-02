# 完整 RL 评价与多源主动观测链路

更新：2026-11-13。复用现有权重，不训练、不重渲染教师、不覆盖旧实验。

## 本轮完成什么

1. 为已经训练的 connected-view PPO 补齐完整验证/测试评价。修复方式是独立 GPU 进程共享持久任务队列，不再在末尾进行跨 rank 汇总等待。
2. 实现多源闭环原型：**取得完整新视窗 → 学生分层 → 每层调用冻结 Phase1 → 关联并更新各贡献的位置场 → PPO 选择下一次观测**。
3. 保存指标、逐步轨迹、每窗学生掩码与强度、每层位置场及独立 HTML 可视化。

这两项实验分开解读：单源评价沿用冻结协议，是原 RL 的正式评价；多源目前是冻结单源策略的迁移实验，不是已训练完成的多源 RL。是否接近真源，必须等服务器结果。

## 运行前保留的文件

代码包不含数据或权重，直接覆盖安装根目录的代码即可；以下服务器文件保留原位：

- `Phase1_Single_Source_Single_Intensity/outputs/active_rl/single_source_rl_connected_view_full/{protocol.json,best.pt,initial.pt,phase1_frozen.pt}`。
- `protocol.json` 指向的单源原始数据。这里用于解码已观测像素，不是重新生成教师。
- `Phase2_Multi_Source/outputs/masks_implicit_v6_best16/` 中已记录的 v6 权重快照或 `models/seed_0/best.pt`。
- v6 配置指向的多源数据，支持已有 union/强度 overlay 读取器；可用 `--data-root` 显式指定。
- 已安装的 Python 环境。依次寻找 `RIND_PYTHON`、安装根 `.venv`、Phase1 `.venv`。

不自动寻找其他较小模型替代。找不到权重/数据、签名不一致、候选网格未满足 Fourier 采样要求时明确报错。

## 完整运行

在服务器安装根目录执行：

```bash
cd /home/qq/yiyu
tar -xzf RIND_Phase2_Update.tar.gz
cd RIND_Phase2_Training_Minimal

./Phase1_Single_Source_Single_Intensity/run_active_chain_tmux.sh start all \
  --gpus auto --gpu-min-free-gib 24 --eval-batch-size 16
```

会先完成全验证/测试评价，再在真实多源 scene=3017、view=12 上运行三个预算、四个选窗对照。默认预算为 16,384 / 65,536 / 262,144 像素；策略为 PPO、随机扩展、紧凑扩展、随机增删。默认起点来自该数据集的真实视窗，属于个案展示，不据此估计整个多源数据集的成功率。

所有结果在：

```text
Phase1_Single_Source_Single_Intensity/outputs/active_chain_v1/
├── single_source_evaluation/
│   ├── episodes.sqlite              持久任务状态，留在服务器
│   ├── plan.json                    冻结协议、权重散列和评价范围
│   ├── worker_*.log                 每卡日志
│   ├── evaluation/metrics.json      正式汇总和配对置信区间
│   ├── evaluation/episodes.json     逐场景/预算/策略原始结果
│   ├── evaluation/validation_final.json
│   ├── figures/                     静态图和可播放的真实轨迹
│   └── index.html
├── multisource/
│   ├── summary.json                 各策略/预算的初始与最终误差
│   ├── ppo_budget65536/
│   │   ├── metadata.json            每步计费、匹配、歧义和真源诊断
│   │   ├── window_000.npz           原始响应、学生掩码/强度及位置场
│   │   ├── trajectory.npz           每步汇总场和逐贡献位置场
│   │   └── index.html              可选层/轨迹、逐步播放、真源开关
│   ├── ...
│   └── index.html
├── tmux_runs/                       开始时间、日志、退出码
├── index.html
└── RIND_Active_Chain_Results.tar.gz  可复制的结果包，排除权重和队列缓存
```

前台运行：

```bash
./Phase1_Single_Source_Single_Intensity/run_active_chain.sh all --gpus auto
```

## 单独执行、检查和续跑

```bash
# 后台任务状态和最后日志
./Phase1_Single_Source_Single_Intensity/run_active_chain_tmux.sh status
./Phase1_Single_Source_Single_Intensity/run_active_chain_tmux.sh logs

# 已完成/待完成任务数及结果文件状态，不需要 GPU
./Phase1_Single_Source_Single_Intensity/run_active_chain.sh status

# 仅补齐正式单源评价
./Phase1_Single_Source_Single_Intensity/run_active_chain_tmux.sh start evaluate --gpus auto

# 单源指标已齐全后，单独跑多源实验或换一个真实视窗
./Phase1_Single_Source_Single_Intensity/run_active_chain_tmux.sh start multisource \
  --gpus auto --scene 3017 --view 12

# 只打包已有结果
./Phase1_Single_Source_Single_Intensity/run_active_chain.sh export
```

同一个 tmux session 仍运行时不要重复 start。中断后重跑相同命令，评价只处理未完成任务；正常结束的多源策略/预算组合会直接复用，未完成的单条轨迹重新开始。改变权重、推断代码、关联阈值或同名轨迹的关键参数时，程序拒绝混用，须指定新的 `--output`。

`--gpus auto` 选择空闲显存至少 24 GiB 的全部可见卡，允许卡上已有任务及 100% 利用率；尊重调度器的 `CUDA_VISIBLE_DEVICES`。也可设卡数或逗号分隔物理编号，例如 `--gpus 4`、`--gpus 0,4`。评价一进程一卡；快卡继续领取任务，慢卡不阻塞其他卡领取。多源个案按轨迹串行在所选卡中空闲显存最多的一张运行。没有自动 CPU 回退。

评价 batch 不改变冻结模型、预算或测试集合。若共享卡发生 OOM，减小 `--eval-batch-size 8` 后原命令续跑；已提交结果保留。没有测得吞吐前，不声称显存占满就是最快。

SQLite 队列需要支持同机文件锁的文件系统。若服务器主目录的文件系统不支持 WAL/锁，把 `--output` 指向自己可写的本机磁盘目录，不硬编码 `/scratch`。

快速安装检查，不执行推断：

```bash
./Phase1_Single_Source_Single_Intensity/run_active_chain.sh check
```

小规模真实数据冒烟（单源前两场，明确标为 smoke，不能当作完整评价）：

```bash
./Phase1_Single_Source_Single_Intensity/run_active_chain.sh evaluate \
  --gpus auto --scene-limit 2 --eval-batch-size 4 --plots 1
```

## 如何判断收敛

**单源**：按预算比较 PPO 与相同场景/起点的对照。主要看 MAP 距离、Recall@8/16/32、误差中位数/P90、真源邻域质量及 90% 区域真源覆盖率；置信区间沿用同几何组配对 bootstrap。误差不降而位置场变尖，是错误集中，不算定位改善。评价不重新选择 best，不用测试集调整策略。

**多源**：使用真源位置做一对一最小距离匹配，仅用于离线诊断。报告每个真源的匹配 MAP 距离、均值、Recall@8/16/32、轨迹数以及是否轨迹数正确且全部真源都在 32 像素内。缺失轨迹按全场对角线距离计；多余轨迹会降低 precision。有效贡献数本来可能不同于真实源数，所以数量相等这一项仅是辅助真源诊断，不能替代逐层质量解释。

每步还保存拒绝分层、无法关联、容量不足等原因；未知关联不伪装成确定排除。对照既列预算上限，也列实际花费；提前停止的策略不能声称花满预算。

## 多源推断与融合约定

1. 每次读取完整 64×64（可选 128×128）真实方形测量，供 v6 学生处理；不能把不规则包围盒内未测像素填零后当作观测。保留的多个方形并集四连通，可增删但不退款。当前宏步长为方窗边长；未实现逐像素编辑。
2. 学生只看测量响应和窗口坐标；没有真实源编号、源数、强度列表、教师掩码或全场障碍物输入。v6 的正强度与守恒门控通过后，才将其二值层掩码送入 Phase1。无法解释的视窗保留测量成本，记录拒绝，不偷偷改用教师答案。
3. 每层使用同一个冻结 Phase1，在相同全场网格上归一化。强度单独保存，不把强度当作位置分数。恒定整窗中性处理；若分解出的某层自身全亮/全暗，单独保存均匀未知位置场，不送入未接受这类训练的定位器、不参与 min、不凭空确定源身份。未知字段保留在展示汇总中，不能因此声称完整定位。静态训练以外的全正/含源视窗如实记录为分布变化风险，不用真值筛掉。
4. 跨窗用位置场的 Bhattacharyya 重叠做一对一匹配，要求阈值与双向差距均通过。明确匹配才将该轨迹**原始归一化字段的逐点最小值**更新，然后归一化。两种可能同样合理时保留未归属字段，不以其否定现有轨迹。此关联是保守启发式，仍可能错误，尚无源身份正确性证明。
5. 不同贡献的字段先分别归一化，再取最大值并归一化为展示汇总；不对不同源取 min。汇总不是完整多源后验，也不是某点至少有一个源的概率。图上可单独看每条轨迹，避免汇总掩盖某一源的退化。
6. 删除视窗时，从仍保留视窗的原始字段重建关联和 min，撤销删除证据；关联顺序固定为取得视窗的先后。重新关联后轨迹编号可能变化，不将编号当作真实源身份。

旧 PPO 以单源 16×16 动作训练。这里将其添加/删除分数在完整方窗内取均值作为宏动作分数；观测响应经过已测范围内的幅值归一化。该转接改变了策略的输入和动作分布，因此必须叫**迁移实验**。随机/紧凑为只扩展对照；另提供相同增删动作集合的 `random_edit`。不能将个案成功称为多源 RL 已经得到验证。

## 复制到本地和可视化

在 Mac 本地执行（不是 SSH 终端内）：

```bash
mkdir -p ~/Desktop/G2-02/results/active_chain
scp -P "$RIND_SSH_PORT" \
  "$RIND_SSH_HOST":/home/qq/yiyu/RIND_Phase2_Training_Minimal/Phase1_Single_Source_Single_Intensity/outputs/active_chain_v1/RIND_Active_Chain_Results.tar.gz \
  ~/Desktop/G2-02/results/active_chain/
tar -xzf ~/Desktop/G2-02/results/active_chain/RIND_Active_Chain_Results.tar.gz \
  -C ~/Desktop/G2-02/results/active_chain/
open ~/Desktop/G2-02/results/active_chain/active_chain/index.html
```

多源网页包含无损压缩的轨迹数据，离线打开即可；需浏览器支持 `DecompressionStream`。候选字段的原始数据留在 NPZ；HTML 为 float32 显示副本，色条随当前面板最大值变化，不改变推断概率。

## 本地检查与待服务器确认

- 本地小型冻结 RL 权重和真实数据已跑通任务队列、全部对照、指标及真实轨迹导出；这是工程冒烟，不是最新大模型的效果结果。
- 回归测试覆盖：队列独占与中断恢复、过期提交拒绝、批量提交原子性、原评价数值一致性、raw-min 顺序不变、不同贡献分开处理、歧义不否定、预算/连通/删除，以及链路文件接口和网页脚本语法。合成接口测试单独标注，不进入正式报告。
- 最新 20M 定位器及 v6 大模型权重只在服务器；完整 GPU 评价、多源迁移性能和真源收敛结论待服务器实际运行。没有把上述单元测试或既有单窗成功当作闭环收敛证据。
