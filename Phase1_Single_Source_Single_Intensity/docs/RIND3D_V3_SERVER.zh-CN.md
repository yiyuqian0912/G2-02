# RIND3D v3：服务器生成命令

核对日期：2026-11-19。已拉取 `origin/yushu/3d`，本地 HEAD=`5675574c8206aebe13b1a0f4e596d3a72d3a5051`。已有 2D 修改保留。

若服务器尚未部署 3D 项目，优先使用 [独立包首次安装流程](RIND3D_FIRST_SERVER_SETUP.zh-CN.md)：上传完整代码包并解压到 `/home/qq/yiyu/RIND3D_Server`。下文 Git 克隆方式是另一种部署方式，不应假定服务器已经存在该克隆目录。

本说明直接调用 yushu 的生成入口，不修改生成算法。默认协议为 `rind3d-100k-contract-v3`，标注为 FastLabel v3.4。目标为 100,000 场景、每场 12 个窗口（64/128/256 各 4 个）、1–4 个源、1024³ 世界。保存局部逐源响应及教师位置标签；这些命令不训练学生。

## 1. 服务器上获取本次已核对的版本

在服务器终端执行。独立目录用于本次 3D 发布；不使用旧的 v1 交付包。

```bash
cd /home/qq/yiyu
git clone --branch yushu/3d --single-branch \
  https://github.com/yiyuqian0912/G2-02.git G2-02-3d-v3
git -C G2-02-3d-v3 checkout --detach 5675574c8206aebe13b1a0f4e596d3a72d3a5051
cd G2-02-3d-v3/Phase4_Multi_Source_3D
```

如果 `G2-02-3d-v3` 已存在，不要再次 clone，先在其中执行 `git fetch origin`，再 checkout 上述提交。没有使用 `reset --hard`；若目录内有冲突的本地改动，Git 会拒绝覆盖。

## 2. 首次安装环境

Ubuntu 依赖与本次 3D 独立环境。需要 sudo 的系统依赖安装由你在服务器执行。已有满足要求的依赖可跳过对应安装步骤。

```bash
sudo apt-get update
sudo apt-get install -y build-essential libgmp-dev libmpfr-dev libzstd-dev \
  libboost-dev curl xz-utils libarchive-tools git tmux

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
uv tool install --python 3.12 'cmake>=3.24,<5'
cmake --version

cd /home/qq/yiyu/G2-02-3d-v3/Phase4_Multi_Source_3D
bash RIND3D_Dataset100K/handoff/env/setup_env.sh
source r3d_env.sh
```

`setup_env.sh` 安装 Python 3.12 的独立 `.venv`、固定依赖、原生几何模块，并按 NVIDIA 驱动选择 NVRTC。需要访问 Python 包源及构建依赖的下载源。详细构建说明见当前代码的 `PRODUCTION_RUNBOOK.md`。

## 3. 前台运行 256 场景并统计耗时

以下示例使用 GPU **编号 0–7**。请把 `--gpus 0-7` 改成实际可用编号；可写 `0,2,4` 或 `0-15`。smoke 使用 GPU 0，也应改成所选卡中的一张。

**这里 `--gpus 8` 表示 GPU 编号 8，不表示 8 张卡。** 代码没有旧训练脚本的 `--gpus auto`；`all` 会使用全部检测到的卡，不是筛选空闲卡。

先在本地 Mac 上传本次新增的计时包装脚本到统一工作目录 /home/qq/yiyu，避免假定项目目录已经存在。它不在已拉取的 yushu 提交里；仅调用原生成入口和报告入口，不改生成算法或代码指纹。

```bash
scp -P "$RIND_SSH_PORT" \
  /Users/yiyuqian0912/Desktop/G2-02/Phase1_Single_Source_Single_Intensity/scripts/benchmark_rind3d_256.sh \
  "$RIND_SSH_HOST":/home/qq/yiyu/benchmark_rind3d_256.sh
```

上传脚本不等于部署生成器。以下路径以第 1、2 节已经完成为前提。若服务器并非这个目录，先查找实际入口：`find /home/qq/yiyu -type f -path '*/RIND3D_Dataset100K/scripts/run_node.py' 2>/dev/null`；工作目录是结果中 `RIND3D_Dataset100K` 前面的目录。无结果时先部署第 1、2 节，不要仅创建空的项目目录。

在服务器前台执行。首次 smoke 独立运行，不计入正式 256 场景的时间。

```bash
cd /home/qq/yiyu/G2-02-3d-v3/Phase4_Multi_Source_3D
source r3d_env.sh
python RIND3D_Dataset100K/scripts/smoke_test.py \
  --work /home/qq/yiyu/rind3d_smoke_v3 --gpu 0

bash /home/qq/yiyu/benchmark_rind3d_256.sh \
  --root /home/qq/yiyu/rind3d_v3_benchmark_256 \
  --gpus 0-7
```

不使用 tmux，运行期间保持 SSH/VPN 连接。256 指独立场景目标数，不是标签数：每场景 12 个视窗，对其中各个有效逐源响应通道分别生成标签。若生成或报告异常，脚本返回非零退出码，错误会显示在终端。

计时脚本要求新的输出目录，已有目录会拒绝覆盖，以免复用缓存制造虚假的加速。需要重新测量时更换 `--root`。任务中断后的缓存仍保留，可通过原 `run_node.py` 命令恢复，但这与一次全新基准测试不同。

输出目录内保存：

- `generation.log`：前台输出的完整日志；每 30 秒显示进度。
- `BENCHMARK_RUN.json`：端到端开始、结束时间及卡编号。
- `REPORT.json`、`label_costs.jsonl`：原生统计及各标签耗时。
- `TIMING_SUMMARY.json`、`TIMING_SUMMARY.txt`：平均场景生成耗时、平均单标签耗时、按 64/128/256 分层的均值/P95、总时间和吞吐、失败及完成情况。

场景耗时采用成功任务的 `wall`，包含几何/源生成、局部响应选窗/渲染、压缩和写盘；教师耗时采用标签中的 `wall`，不包含排队和后续日志写入。总时间包含当前进程启动、预热、重试和收尾，不含安装、smoke、报告和额外完整性检查。多卡任务存在重叠，不能把两个单任务均值相加当作总耗时。拒绝/失败次数单列，未认证标签不能当作成功的教师答案。

完成后可单独检查产物；这些检查不计入生成时间。

```bash
python RIND3D_Dataset100K/scripts/verify_root.py \
  /home/qq/yiyu/rind3d_v3_benchmark_256 --labels --workers 8 \
  --physics-every 8 --deep-every 32
python RIND3D_Dataset100K/scripts/coverage_report.py \
  /home/qq/yiyu/rind3d_v3_benchmark_256
```

生成器和 FastLabel 采用独立工作进程。`--label-cpu auto` 按 CPU/RAM 预算确定额外进程数；在 FastLabel 模式下这些进程也绑定 GPU 进行验证，并不等于 CPU-only 标注。几何构造、认证回退和调度仍使用 CPU，不能称为全程 GPU。当前是 yushu 的默认并发设置，没有你的 H20 实测吞吐，不能声称已达到最优利用率。

## 4. H20 验证通过后，完整生成 100,000 场景

H20 正式生产检查还包括多设备一致性、FastLabel 与 TPE 对照、κ/coverage 审阅和恢复测试。见：

`Phase4_Multi_Source_3D/RIND3D_Dataset100K/docs/H20_CANARY_RUNBOOK.md`。

下面是完整生成命令；不要把 Mac 轻量测试或 256 场景运行结束直接当作上述所有检查已经通过。完整任务使用独立数据根，不混用旧协议缓存。

```bash
tmux new-session -d -s rind3d_v3_full \
  "bash -lc '
    set -euo pipefail
    cd /home/qq/yiyu/G2-02-3d-v3/Phase4_Multi_Source_3D
    source r3d_env.sh
    python RIND3D_Dataset100K/scripts/run_node.py \
      --root /home/qq/yiyu/rind3d_100k_v3 \
      --slots 0:100000 --gpus 0-7 \
      --phys-per-gpu 1 --label-gpu-per-gpu 2 \
      --label-cpu auto --rss-gb 3 --progress-s 60
    python RIND3D_Dataset100K/scripts/verify_root.py \
      /home/qq/yiyu/rind3d_100k_v3 --labels --workers 8
    python RIND3D_Dataset100K/scripts/coverage_report.py \
      /home/qq/yiyu/rind3d_100k_v3
    echo RIND3D_V3_FULL_DONE
  ' > /home/qq/yiyu/rind3d_v3_full.log 2>&1"
```

默认同时生成物理数据和教师标签。若只需要先生成几何及局部响应，可给 `run_node.py` 加 `--no-labels`；之后用相同代码、协议和 root 加 `--no-physical --label-slots 0:100000` 补标。物理数据齐全并不等于标签齐全。

## 5. 输出、停止和恢复

```text
/home/qq/yiyu/rind3d_100k_v3/
├── CONTRACT.json                  冻结数据协议
├── CODE.json                      冻结生成/标注代码
├── scenes/0000/000000.npz          场景、局部逐源响应
├── manifest/physical.jsonl         场景状态
├── labels/scenes/...              汇总的教师后验标签
├── labels/failures.jsonl           标注失败记录
├── logs/progress.jsonl             进度与吞吐
├── VERIFY.json                    完整性检查
└── COVERAGE.json                  层数覆盖与标签状态
```

```bash
# 监控
tail -f /home/qq/yiyu/rind3d_v3_full.log

# 请求安全停止；等待工作进程排空
touch /home/qq/yiyu/rind3d_100k_v3/STOP

# 停止完成后，恢复前移除自己创建的停止标记
rm -f /home/qq/yiyu/rind3d_100k_v3/STOP
```

随后重新执行同一条 full 启动命令即可续跑。若 tmux session 仍存在，先查看当前任务，不要重复启动。

`CODE.json` 会拒绝不同版本的代码继续写同一个数据根。不要为消除这个报错随意添加 `--allow-code-change`；协议、随机流与证书参数也不要在同一轮中途改变。

## 本地核对范围

256 场景的回传和新浏览器使用方式见 [256 场景本地可视化](../../Phase4_Multi_Source_3D/docs/BROWSER_256.zh-CN.md)。入口为 `Phase4_Multi_Source_3D/run_browser_100k.sh`，使用独立 `.viewer-venv`，可查看障碍物、真源标注、局部切片及教师概率投影；不需要本地 CUDA 或重新渲染。

本次在 Mac 上执行了 95 项轻量测试，全部通过，涉及采样、加载、直接边界判定、认证字段、恢复日志与代码锁。另核对了 `run_node.py --help` 及安装脚本语法。Mac 检查不代表 H20/CUDA 检查通过；未在你的服务器安装环境或启动生成任务。
