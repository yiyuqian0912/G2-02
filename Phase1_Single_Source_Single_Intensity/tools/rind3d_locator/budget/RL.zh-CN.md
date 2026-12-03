# 3D 学生模型的动态视窗扩展

这项实验单独训练一份 PPO 策略。它从 64³ 起始块出发，在预先声明的无源观测区内，每次追加一个面相邻的立方体。已观测体素永久保留并只计费一次。训练与测试默认使用 1024³ 全场的 5%、10%、15% 三档预算。每步优先在预算可容纳的最大合法尺度上选位置，可用边长为 256、128、64、32。

| 名义预算 | 可读取的不同体素 | 全场实际占比 |
|---|---:|---:|
| 5% | 53,673,984 | 4.9988% |
| 10% | 107,347,968 | 9.9976% |
| 15% | 160,989,184 | 14.9933% |

起始块也计费。5%、10% 向下取整到 32³ 个体素的整数倍。15% 沿用原有固定窗的 544³，确保 A、B 和动态路径的读数完全相同。

## 在服务器启动

等待两个 locator 的预训练和分解模型训练结束。默认从同级目录 `rind3d_budget15_full` 读取 `pretrain/locators.json` 和场景快照，从 `rind3d_decomposition_full` 读取 `best.pt` 和 `inventory.json`。启动器按哈希核对并固定三个权重，各模型采用相同的 scene_id 分折。数据归档、权重和大窗实验可以分别保存在不同目录。

```bash
cd /home/qq/yiyu/RIND3D_Server
bash run_3d_rl.sh start full --gpus auto --budget-percent 5 10 15
bash run_3d_rl.sh attach full
bash run_3d_rl.sh status full
```

输出目录为 `/home/qq/yiyu/rind3d_learned_rl_multibudget_full`。已有分片数据和模型直接复用。新增视窗按策略的动作在线渲染。PPO 默认训练 64 次更新，每卡每次采 2 个训练场景。每个场景从同一起点按三档预算分别走一条完整路径，每批做 4 次 PPO 优化。三个预算共享策略，动作特征显式包含总预算和剩余比例。优势在各档内独立标准化，每档动作损失先取平均，再将三档等权平均。验证也在同一批场景分别走三档，按三档 Mass@128 的等权均值选择一份最佳策略。参数可用 `--ppo-updates`、`--episodes-per-rank`、`--ppo-epochs`、`--ppo-val-scenes` 修改。训练中断后使用相同卡数和训练配置重启，程序从最后一次已保存的更新继续。可指定 `--gpus 0-3`。仅重新评估固定的最佳策略用 `bash run_3d_rl.sh evaluate --gpus auto`。

用全量权重先检查少量场景时，给试跑单独设置输出目录和会话，避免与正式结果共用清单。

```bash
R3D_LOCATOR_OUT=/home/qq/yiyu/rind3d_rl_check R3D_LOCATOR_SESSION=rind3d_rl_check \
  bash run_3d_rl.sh start full --gpus auto --scene-limit 4 --ppo-updates 1 \
  --episodes-per-rank 1 --ppo-val-scenes 2 --save-examples 2
```

## 一步观测如何影响选路

学生从新视窗内的叠加响应和障碍掩码预测各层。在通过正强度、非负残差和逐体素重建核验后，每个具有自由空间明暗界面的掩码经单源定位器生成一张位置场。恒定窗、未通过验证的分解、仅有均匀贡献的窗仍消耗预算；系统保留此前的位置证据，并记录原因。

跨窗关联使用两个场的峰值归一化重叠度。唯一匹配的证据逐点取最小值，新假设独立保留。最后逐假设归一化，逐点取最大值并再次归一化，得到用于定位的融合场。跨窗匹配是启发式规则。

策略根据候选块位置、已测邻域的边界强度、位置场的峰值与质心、熵和剩余预算为合法动作打分。训练奖励是本次观测产生的定位质量增量。令 `m32` 和 `m128` 表示各真源相应半径内概率质量的平均，`w128` 表示其中最低的 128 体素邻域质量。质量为 `0.5 log(m32+1e-9) + 0.25 log(m128+1e-9) + 0.25 log(w128+1e-9)`。源坐标用于预先筛选符合无源区约定的场景、模拟训练回报和事后评分。实际选路只读取已观测到的证据。

## 检验策略是否帮助定位

固定窗 A、B 保留方法中的 15% 设定。三档都在同一批锁定测试场景比较 C 和同预算随机扩窗，只有 15% 档增加固定窗对照。各组为 A（固定窗直接 locator）、B（固定窗学生解耦加单源 locator）、C（PPO 扩窗加同一套学生）。另设随机连通扩窗，与 C 共用初始块、合法动作、预算、解耦和融合规则。随机对照在每个场景使用一个固定随机种子。全组保留解耦失败样本。固定窗边长 544 超出两个模型归档训练时的最大边长 256，且动态路线可以读到 32³ 的块。C 与 B 的差值同时包含窗口尺度、形状和融合的影响，C 与随机扩窗的差值用来判断选路本身的贡献。

- `evaluation/summary.json` 的 `by_budget` 下按 5、10、15 分开。每档完整报告在 `evaluation/budget_05/summary.json`、`budget_10/summary.json` 或 `budget_15/summary.json`，提供 Mass@32/64/128、最弱源质量、各组场景均值和场景配对 bootstrap 区间。`C minus initial` 衡量相对起始块的增益，`C minus B` 比较固定窗，`C minus random` 衡量学到的策略相对随机选路的增益。
- 每个测试场景的 JSON 记录每一步读入的坐标、边长、累计体素、分解状态和真源附近质量。汇总另有分解状态计数。获得任何有效证据前采用预先声明无源区外的均匀分布。初始块读完后记录的场用于计算 C minus initial。
- `--save-examples` 控制保存前多少个测试场景的最终三维概率数组（C 与随机三档都有，A/B 在 15% 档）。安装 Matplotlib 的环境可用以下命令绘制已保存案例。可加 `--slot 场景编号`。

```bash
python3 locator/budget/plot_rl.py --run /home/qq/yiyu/rind3d_learned_rl_multibudget_full --budget 10 --output rl_case.png
```
