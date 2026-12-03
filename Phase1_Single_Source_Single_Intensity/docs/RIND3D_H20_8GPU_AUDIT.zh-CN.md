# RIND3D 100K：H20 96GB × 8 并行效率审核

审查范围：当前 `RIND3D_Update.tar.gz` 的离线安装、256 场景测试和 100,000 场景生成/教师标注。
结论：**已具备 8 卡并行调度，但目前不能证明算力利用达到最大值；源码存在明确的批量和同步限制。**
本地为 Mac，未执行 H20 性能测量；下文区分源码事实与需要服务器测试的判断。

## 1. 八张卡怎样协同

场景相互独立，教师任务按 `(scene, window, source)` 排队。中央协调器把任务分发给空闲 worker，
每个 worker 固定绑定一个物理 GPU；场景完成后即可开始其教师任务，不等待所有场景生成完毕。
这里无需 DDP 梯度同步或 8 卡 all-reduce；没有模型训练中的反向传播。

默认每张卡有 1 个场景 worker、2 个基础标签 worker。`--label-cpu auto` 依据 CPU 和可用主存预算
增加标签 worker。在当前 **FastLabel** 引擎里，这些额外 worker 也绑定 GPU，负责 CPU 几何工作加 GPU
验证。因此，8 卡并不等于只有 16 个标签进程，总数在数据根 `logs/progress.jsonl` 的 `start` 记录中。

CPU 仍负责几何筛选、精确回退、压缩、队列与落盘。当前实现不能通过命令参数变成全 GPU 算法。
每个 worker 的 OpenMP/Numba/BLAS 线程数限制为 1，避免多个进程各自占满全部 CPU。

## 2. 已确认的效率限制

| 位置 | 当前行为 | 意义 |
|---|---|---|
| `rind3d_100k/coordinator.py` | 每张 GPU 一个 FastLabel 跨进程 semaphore | 同卡标签 GPU 验证串行；CPU 几何阶段可由多个 worker 并行。增加进程主要帮助流水重叠，不保证 GPU 并发增长。 |
| `rind3d_100k/worker.py`、`local_eval.py` | 物理渲染工厂和 LocalScene 批量默认均为 32 | 两处共同限制批量；只改其中一处无效。256³ 窗口最多有 64 个 64³ tile，部分判定会先渲染 8 个 tile 提前退出，批量更大也可能增加无用工作。 |
| `fastlabel/gpuverify.py` | 默认候选批量上限 1024，候选缓冲预算 96 MiB，按几何规模进一步缩小 | 不是针对 H20 96GB 调优的配置；该预算也不代表整个进程只用 96 MiB。 |
| `rendering/cuda_runtime.py` | kernel 后进行 event synchronize，复制为同步 API | CPU 与 GPU、传输与计算重叠受限。 |
| `rind3d_100k/storage.py` | 协调器独占追加日志并同步落盘 | 保证恢复一致性；高延迟共享盘可能成为瓶颈。 |
| `rind3d_100k/coordinator.py` | `auto` 的资源检测未完整考虑所有 cgroup 内存限制 | 容器/受限作业应显式给 `--label-cpu`，查看新增监控中的 cgroup 与主存信息。 |

这些是结构性限制，不等于已经测出它们各占多少耗时。当前 kernel 为可见性、几何和认证计算，
不能按矩阵训练的思路通过 BF16/Tensor Core 直接提速；改变认证精度会改变正确性要求。
也不自动关闭 semaphore、启动系统级 MPS 或取消日志同步。

`--gpu-cap` 是旧 TPE 引擎的选项，不能用它放大当前 FastLabel 的缓冲。旧 `bench_scaling.py` 的 TPE
测试也不能作为当前生产 FastLabel 的八卡加速比。

## 3. 本次已经补齐的功能

- 并发设置贯穿新建 256 测试、断点续生成与全量，避免不同入口偷偷使用不同值。
- 开放 `--phys-per-gpu`、`--label-gpu-per-gpu`、`--label-cpu`、`--rss-gb`、`--reserve-cpus`。
- 自动采样选中各卡的 GPU busy、memory busy、显存、功耗，以及本任务 PID 的 GPU 显存。
- 采样本任务进程树的 CPU 核数、RSS、磁盘读写；保存机器 iowait、主存、cgroup 和文件系统类型。
- 同步保存生产队列、忙碌 worker 数、完成场景数、标签吞吐与失败数。每 10 秒读取小量系统数据，
  不重复渲染，不读取整个标签缓存；监控失败不停止生成。
- `status` 改为读取日志末尾，避免全量运行后反复加载整个日志。
- 完整性检查逐条读取标签 journal；不会把整个 100K 标签 journal 一次性读入内存。

监控输出默认在 `/home/qq/yiyu/RIND3D_Server/pipeline_runs/`：

```text
<run>.canary_256.performance.jsonl
<run>.canary_256.performance.summary.json
<run>.full_100000.performance.jsonl
<run>.full_100000.performance.summary.json
```

续跑的 canary 使用 `canary_256_resume` 文件名。文件名随原有运行日志变化，`latest.json` 保存路径。

```bash
cd /home/qq/yiyu/RIND3D_Server
bash run_all.sh status
bash run_all.sh performance
```

正在运行的旧流程无需为了监控中断，可用新版脚本对当前进程树额外观察 5 分钟：

```bash
bash run_all.sh profile --seconds 300
```

结束时打印并保存 `profile_*.summary.json`。这条命令只读系统状态，不重启生成任务；
监控区间若跨过阶段结束，应分别理解采样区间和数据根最后一条 progress。

## 4. 建议运行参数

保留当前科学协议和默认并发，先前台执行可复用的 256 测试，结束后单独启动全量：

```bash
bash run_all.sh canary --gpus 0-7 \
  --phys-per-gpu 1 --label-gpu-per-gpu 2 --label-cpu auto \
  --rss-gb 3 --reserve-cpus 2 --monitor-interval 10
```

这是保守起点，**不是已经测出的 H20 最优参数**。`rss-gb` 是每进程的 CPU 主存限制，与 H20 显存无关；
3GB 沿用之前部署默认值。若出现 memory 类型隔离失败，需结合 RSS 峰值提高限制并相应减少并发。
同一台服务器运行其他任务时，不应仅依据 GPU 空闲显存增加 CPU worker。

如果已经启动旧版生产任务，先让它继续，并使用只读 profile。不要对同一个数据根同时启动两个协调器。
需要改变并发时，安全停止、等待原进程结束、确认并移除该数据根 STOP 标记，再用新参数恢复。
已完成任务和固定随机流保持复用。**不需要删除缓存或改 `--allow-code-change`。**

## 5. 怎样判断是否还值得加速

主要目标是 **通过认证的标签数/秒、完整场景数/小时和端到端耗时**，同时确保失败率没有升高。
监控中的 `labels_per_s` 是本轮完成标签数/运行时间，是否全部认证还需结合 REPORT 和完整性 gate；
不能把隔离失败、只生成几何或不完整任务算入成功吞吐。

以下只用于定位方向，不构成自动判定：

- GPU busy 较低、CPU 接近分配上限、标签队列充足：优先减少 CPU 几何瓶颈，盲目增加 worker 容易争抢 CPU。
- CPU 有余量、GPU 工作存在空档：比较少量额外标签 worker 是否提高成功吞吐。
- 同卡很多 GPU 进程、CPU 空闲而 GPU 验证等待：重点研究批量和 semaphore 的实际等待，不继续堆进程。
- GPU/CPU 都低、写入/机器 iowait 较高：检查文件系统与其他作业，优先使用用户可写的本地高速盘。
- 各卡长期差异大：先检查其他用户进程和队列末尾任务大小差异，再判断分配不均。
- 故障或重试增加：先解决稳定性；吞吐峰值不能替代完成有效数据的效率。

`nvidia-smi` 的 GPU utilization 表示采样期间有 kernel 执行的时间比例，**不是峰值 FLOPS 的利用比例**。
整卡指标包含其他任务，本任务 GPU 显存按 PID 过滤。CPU/I/O 增量只统计连续两次采样均存在的进程，
会低估很短的子进程；RSS 求和会重复计算共享页，iowait 为整机指标。
定义见 [NVIDIA nvidia-smi 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html#utilization)。

如需量化 8 卡协同加速比，必须用相同 256 slots、协议、源码、有效标签要求，在分别全新的 root 上测
1/2/4/8 卡，并记录 CPU、存储、并发预算是否也随之变化；缓存完成任务不得混入计时。
定义 `S8=T1/T8`、`E8=S8/8`。只跑一次 8 卡没有 T1，不能报告实测 E8。
这种扩展性测试会增加工作量，因此未插入默认生产流程。

## 6. 后续真正的引擎调优

根据 256 的实测，优先比较物理 batch 32/64、FastLabel 候选 batch/缓冲预算，以及 CPU/GPU 阶段的
异步流水，逐项做与原版的逐标签结果对照和数值回归。大 batch 只能在吞吐上升且认证不变时采用。

这些改变涉及冻结的 `CODE.json` 源码树。当前更新仅改变部署入口和监控，92 个核心物理/标签源码
保持原样，可续用同一 campaign。引擎级优化应建立明确的新版本和回归记录，再讨论已有 campaign
如何衔接，不绕过源码校验混写结果。

## 7. 验证状态

已本地检查参数传递、后台阶段顺序、失败 gate、进程/显存归属统计、PID 复用、有限日志读取、
监控异常隔离及离线包内容。Linux 原生构建与单卡 H20 fixtures 已通过，详细记录见下一节。
8 卡吞吐和 1→8 扩展性仍需服务器实测；本次提供可运行、可观测、可调参的 8 卡流程，不声称已达到最大吞吐。

## H20 数值兼容性修复（2026-11-19）

目标 H20 服务器的完整严格自检现已通过。需固定 `NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR`
及 `OPENBLAS_CORETYPE=Haswell`，使生成 ID 与教师概率数组精确复现原参考。两项设置已写入所有
服务器入口；不改变 H20 CUDA 算法与精度。8 卡吞吐仍需 256 测量。详见包内
`H20_NUMERICS_VALIDATION.json` 与仓库的 `RIND3D_SMOKE_REVIEW.zh-CN.md`。
