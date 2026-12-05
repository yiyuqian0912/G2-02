# RIND3D 外部基线

[Perceiver IO](PerceiverIO/README.md) · [TFNO](TFNO/README.md) · [本地验收记录](VALIDATION.md)

两种模型和现行 RIND3D 的直接定位对照读取同一种观测。多源场景在每个体素只提供一项标量叠加响应，外加窗内 SOLID、窗口原点和边长。数据适配器按现有强度规则生成这项测量，传给模型的对象只有测量值与窗口信息。全局几何、真实逐源响应、源数及源坐标留在模拟、监督或评价侧。正式输出为世界坐标下的 `float32[128,128,128]` XYZ 概率质量，线性格点编号为 `x*128**2+y*128+z`。

### 两种监督目标

| 阶段 | 输入 | 目标 |
| --- | --- | --- |
| `archive` | 归档单窗的混合响应和 SOLID，边长 64、128 或 256 | 复用现行 3D 直接定位器的 `Windows`。对同一窗中各有资格的通道，使用已有的逐格最大值再归一化 Teacher 目标 |
| `history` | 合法随机拓展路径的一个前缀，包含前缀中每个窗口 | 同场景所有物理源的等权坐标监督，同格源合并质量。这是经验位置目标。已有认证 Teacher 场对应单窗观测 |

归档阶段按单窗排除已知无源体积，使用边界格子的实际重叠比例。拓展阶段使用主实验的 `[0,704]^3` 无源区，并沿用场景筛选、起点、面相邻动作、最大可用边长优先规则和累计体素计费。正式预算为全世界 5%、10%、15%，实际分别为 53,673,984、107,347,968、160,989,184 体素，含 64³ 起始窗。加入窗口后，模型用整个历史重新预测一张场。两套独立 PPO 使用同一策略结构、动作特征与奖励，分别冻结自己的定位器。 [现行 3D 拓展协议](../Phase1_Single_Source_Single_Intensity/tools/rind3d_locator/budget/RL.zh-CN.md)

### 环境与共有数据

命令均在 G2-02 根目录运行。使用 Linux 和 Python 3.12，先在独立环境安装与驱动对应的 PyTorch 2.6 或更高版本。Perceiver IO 只需共有依赖 `Baseline/requirements.txt`。TFNO 安装表包含共有依赖和固定版本的 NeuralOperator。

~~~bash
python3.12 -m venv "$HOME/.venvs/rind3d-baselines"
source "$HOME/.venvs/rind3d-baselines/bin/activate"
python -m pip install 'torch>=2.6' --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r Baseline/TFNO/requirements.txt pytest
~~~

CPU 环境使用 `https://download.pytorch.org/whl/cpu` 的 PyTorch wheel。正式动态实验使用 Phase4 的认证 CUDA 环境。已装好的服务器渲染环境可通过 `--renderer-python` 和 `--renderer-env` 复用。默认读取本仓库 Phase4 中的 `.venv/bin/python` 和 `r3d_env.sh`。渲染器在独立进程运行。 [Phase4 环境与生产手册](../Phase4_Multi_Source_3D/PRODUCTION_RUNBOOK.md)

将 `DATA` 设置为带 `CONTRACT.json`、`manifest/physical.jsonl`、`labels/consolidated.jsonl` 和对应场景归档的 v3 数据根目录，将 `RUN` 设置为数据目录之外的实验输出目录。正式比较优先直接使用现行 RIND3D 的 `teacher_snapshot.npz` 和动态 `scenes.json`。为一批数据建立新对照时，用同一份冻结快照启动两种基线。

~~~bash
python -m Baseline.prepare --root "$DATA" --snapshot "$RUN/teacher_snapshot.npz" \
  --active-scenes "$RUN/scenes.json" --config Baseline/PerceiverIO/config.json
~~~

此命令复用主实验的 v3 认证窗口筛选和按 scene ID 的 80/10/10 划分。两种模型使用相同的快照、场景清单和种子，训练完再读锁定的测试折。省略 `--active-scenes` 可以只生成归档快照。

### 拓展训练与比较

先从各模型 README 的命令完成归档预训练，然后设置 `ARCH` 为 `PerceiverIO` 或 `TFNO`。

~~~bash
CFG="Baseline/$ARCH/config.json"
DIR="$RUN/$ARCH"
SNAP="$RUN/teacher_snapshot.npz"
SCENES="$RUN/scenes.json"
COMMON=(--root "$DATA" --snapshot "$SNAP" --scenes "$SCENES" --config "$CFG" --device cuda)

python -m "Baseline.$ARCH.train" history "${COMMON[@]}" \
  --initialize "$DIR/archive/best.pt" --output "$DIR/history"
python -m "Baseline.$ARCH.dynamic" train-ppo "${COMMON[@]}" \
  --checkpoint "$DIR/history/best.pt" --output "$DIR/ppo"
python -m "Baseline.$ARCH.dynamic" evaluate "${COMMON[@]}" \
  --checkpoint "$DIR/history/best.pt" --output "$DIR/active" \
  --mode active --policy "$DIR/ppo/best.pt" --random-control
~~~

`--resume` 从上次原子保存的 epoch 或 PPO update 继续，可提高同一配方的 `--epochs` 或 `--updates`。多卡将训练命令中的 `python -m` 换成 `torchrun --standalone --nproc_per_node=4 -m`，续训时使用同样的卡数。CUDA 渲染由每张卡自己的子进程负责，history 阶段的 DataLoader workers 为 0。

比较推理能力时，先用 `--mode random` 生成公共路径，或使用主实验的测试记录。另一模型以 `--mode shared --replay "$PATH_DIR"` 回放。多预算路径根目录包含 `budget_05`、`budget_10`、`budget_15`，也可用 `--budgets 5` 指定一档并直接传入该档的逐场景目录。默认读取 `path`，跟随随机对照时指定 `--path-key random_path`。回放检查场景、起点、动作合法性、顺序及累计预算。基线路径记录还带每窗观测哈希。已有主实验记录按同一场景和渲染协议重建测量。

~~~bash
python -m "Baseline.$ARCH.dynamic" evaluate "${COMMON[@]}" \
  --checkpoint "$DIR/history/best.pt" --mode random --output "$DIR/shared-control"
~~~

当公共路径由 Perceiver IO 生成，切换 `ARCH` 为 `TFNO` 并按上文重新设置 `CFG`、`DIR` 与 `COMMON`，运行回放及配对比较。

~~~bash
python -m Baseline.TFNO.dynamic evaluate "${COMMON[@]}" \
  --checkpoint "$DIR/history/best.pt" --mode shared --replay "$RUN/PerceiverIO/shared-control" \
  --output "$DIR/shared-control"
python -m Baseline.compare_paths "$RUN/PerceiverIO/shared-control/budget_05" \
  "$RUN/TFNO/shared-control/budget_05" --output "$RUN/paired-budget05.json"
~~~

归档包含交叉熵、相对均匀场的信息增益、KL、90% HDR Dice、近源概率质量和场景宏平均。动态每步记录所有真实源的平均和最弱源 Mass@32/64/128。动态 `summary.json` 沿用现行报告的 `C`、`initial`、`uniform` 和可选 `random` 字段，`C` 对应当前基线指定拓展模式的终点。用 `--save-fields` 保存指定数量的终点场。

### 有限资源的验证

`smoke.json` 使用紧凑架构、较小预测网格和较短拓展路径，允许 `--renderer rows` 作诊断。运行 `python -m pytest -q Baseline/tests` 复核模型和拓展接口。执行 `bash Baseline/smoke.sh "$DATA" "$RUN/smoke"` 跑小样本端到端验收，输出目录须是新目录。可用 `python -m Baseline.probe` 对一条真实验证窗测输出、梯度和显存，参数见各模型 README。正式实验使用保持 128³ 输出的 `config.json`。
