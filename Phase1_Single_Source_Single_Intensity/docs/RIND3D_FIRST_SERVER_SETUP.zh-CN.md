# RIND3D：先前台 256，再单独启动全量

统一工作目录为 `/home/qq/yiyu`。代码、环境、缓存及日志位于其中的 `RIND3D_Server/`；
smoke、256、100K 数据及导出包也都在工作目录下。旧 2D 训练目录和环境保留。

## H20 数值环境已验证

服务器实测：固定以下两项数值路径后，8/8 场景 ID 精确复现，原版 11 项严格自检全部通过；
Posterior 测试 22 passed、4 skipped，数据集测试 155 passed。未修改算法、参考答案或容差。

```bash
export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR
export OPENBLAS_CORETYPE=Haswell
```

所有服务器入口及生成的 `r3d_env.sh` 都已固定这两项设置。已安装且完成自检的服务器，更新小补丁后可执行：

```bash
cd /home/qq/yiyu/RIND3D_Server
bash run_all.sh canary --gpus 0-7 \
  --verified-smoke /home/qq/yiyu/rind3d_smoke_v3/numerics_profiles.json
```

该入口先核对原版自检报告、包文件、核心源码、Python 和依赖版本及实际环境设置，再复用已通过的自检，
避免重复安装和自检。任一项不符即停止，不绕过检查。256 场景仍需生成、验证、覆盖统计和导出；
前台运行，到 256 即停止，不自动进入全量。8 卡吞吐仍需这次 256 实测。
证明记录见 `H20_NUMERICS_VALIDATION.json`。

## 1. 已经上传大包：只同步小补丁

Mac 执行：

```bash
cd ~/Desktop/G2-02/Phase4_Multi_Source_3D/data/packages
rsync -avP -e "ssh -p $RIND_SSH_PORT" \
  RIND3D_Path_Update.py RIND3D_Path_Update.py.sha256 \
  "$RIND_SSH_HOST":/home/qq/yiyu/
```

服务器执行：

```bash
cd /home/qq/yiyu
sha256sum -c RIND3D_Path_Update.py.sha256 && \
python3 RIND3D_Path_Update.py && \
cd RIND3D_Server && \
bash run_all.sh canary --gpus 0-7
```

补丁验证已上传的 tar（可在工作目录或 /home/test），必要时移到工作目录，再在目标位置解压。
它只更新部署入口和清单，复用大包里的离线依赖。旧 home 安装目录不搬动、不删除。
检测到旧/新位置有任务运行时停止部署；已有目标数据保留，旧 home 下的数据不自动搬迁。
路径表保存在 SERVER_PATHS.json。

首次使用新完整包时，直接传到 `/home/qq/yiyu/`，校验和解压后运行同一 canary 命令：

```bash
cd /home/qq/yiyu
sha256sum -c RIND3D_Update.tar.gz.sha256 && \
tar -xzf RIND3D_Update.tar.gz && \
cd RIND3D_Server && \
bash run_all.sh canary --gpus 0-7
```

## 2. 256 场景：前台运行，不使用 tmux

`canary` 顺序执行离线安装、GPU smoke、256 场景及有效逐源教师标签、完整性校验、覆盖率报告和
可视化打包，然后退出。**不创建 tmux，不启动全量。** SSH/VPN 需保持连接；终端显示实时日志，
同一份日志保存于 `RIND3D_Server/pipeline_runs/`，退出状态写入 latest.json。

数据在 `/home/qq/yiyu/rind3d_v3_benchmark_256/`；首次完整计时生成 TIMING_SUMMARY.json/.txt，
包含场景/标签平均耗时、P50/P95 和总吞吐。若中断后恢复，则保留已有结果，REPORT.json 提供任务耗时，
不能把有缓存的续跑当作新的完整基准。场景与标签耗时有重叠，不能简单相加。

```bash
cat /home/qq/yiyu/rind3d_v3_benchmark_256/TIMING_SUMMARY.txt
bash run_all.sh status
bash run_all.sh performance
```

256 校验成功后导出 `/home/qq/yiyu/rind3d_256_view.tar.gz`，可先下载查看，再决定开始全量。

## 3. 全量：单独启动 tmux 后台

确认 256 的结果后，在服务器执行：

```bash
cd /home/qq/yiyu/RIND3D_Server
bash run_all.sh start --phase full --gpus 0-7
```

全量首先检查 256 完整性 gate；没有合格的 256 就停止，不替你重新生成。随后把完成的 256 场景和
标签复制到全量目录，恢复到总计 100,000 场景。已有全量数据则续做未完成任务。
全量目录为 `/home/qq/yiyu/rind3d_100k_v3/`。不自动重试隔离失败标签，不修改科学协议。

```bash
tmux attach -t rind3d_100k
# Ctrl+B，再按 D：离开会话，任务继续
```

全量会话实时显示日志，也保存到文件。检查状态及性能：

```bash
cd /home/qq/yiyu/RIND3D_Server
bash run_all.sh status
bash run_all.sh logs
bash run_all.sh performance
```

日志查看 Ctrl+C 只退出 tail。停止生成使用 `bash run_all.sh stop`，等待状态显示 worker 已退出；
确认后移除相应数据根的 STOP，再恢复同一阶段。若旧版自动衔接流程仍在运行，先停止并等它退出，
再应用补丁；补丁不会热更新运行中的进程。启动命令不带 --phase 时只做 canary，不能隐式进入全量。
无 tmux 时全量入口使用独立后台进程，状态记录 backend=detached，此时通过 logs 查看。

## 4. 八卡参数与性能

并发参数贯穿前台 canary 和后台 full。默认值是待实测调优的保守起点：

```bash
bash run_all.sh canary --gpus 0-7 \
  --phys-per-gpu 1 --label-gpu-per-gpu 2 --label-cpu auto \
  --rss-gb 3 --reserve-cpus 2 --monitor-interval 10
```

FastLabel 的 label-cpu auto 会依据 CPU 主存/核数增加 GPU 辅助标签进程，不是每张卡仅两个进程。
rss-gb 是每进程 CPU 主存上限，与 GPU 显存不同。默认每 10 秒采样逐卡利用率、本任务显存、CPU、
读写和成功吞吐；监控失败不会中断生成。不重复渲染，不整份加载 100K 标签日志。
完整性能限制见 H20_8GPU_AUDIT.zh-CN.md。当前未实测证明 H20 达到最大吞吐。

```bash
bash run_all.sh profile --seconds 300
```

这是对正在运行流程的只读观测，不重启或改变任务。

## 5. 离线安装和已有依赖

复用 `/home/qq/yiyu/RIND_Phase2_Training_Minimal/.venv/bin/python` 的 Python 3.12.13，以及
`/usr/local/cuda-12.4`。安装源环境只读；两个版本匹配的纯 Python 包复制前验证 RECORD。
新 Python 包在 `.runtime_reuse`，编译工具在 `.toolchain`，缓存和临时目录也在 3D 代码目录。
包内含缺少的 GCC/G++13.4、CMake、GMP/MPFR/zstd、固定 CGAL6.2.1/Boost1.92 和目标 Python wheels。
不需要服务器 apt-get、sudo 或下载；缺项会明确失败。

源依赖清单见 offline/SERVER_REUSE.json。系统 NVRTC 为 12.4.99，区别于此前完整离线包的
12.4.127；算法源码未改，仍必须通过 GPU smoke。已有 CUDA/Python 安装不删除。
原物理/教师 92 文件保持冻结版本，可延续相同 campaign，不使用 --allow-code-change 绕过校验。

## 6. 下载 256 到 Mac 可视化

```bash
cd ~/Desktop/G2-02/Phase4_Multi_Source_3D
mkdir -p data
rsync -avP -e "ssh -p $RIND_SSH_PORT" \
  "$RIND_SSH_HOST":/home/qq/yiyu/rind3d_256_view.tar.gz data/
tar -xzf data/rind3d_256_view.tar.gz -C data
bash run_browser_100k.sh --root data/rind3d_v3_benchmark_256 --port 8793 --open
```

本地检查不替代服务器 Linux 原生构建、GPU 数值检查及八卡吞吐实测。
