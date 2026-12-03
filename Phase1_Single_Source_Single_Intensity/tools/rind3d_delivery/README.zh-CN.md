# RIND3D v3 窗口与加权响应

沿用原 v3 场景、选窗、FastLabel v3.4 和压缩标签库。每个入选窗口至少有一个源在两个六邻接的自由体素上形成明暗边界。只为自身形成这种边界的源提供位置概率标签。

窗口总响应使用每个源的二值可见性与场景内固定的随机强度。默认强度生成沿用既有实现，以 seed 11 和场景 slot 建立 PCG64 流，对各个物理源依编号抽取独立的均匀强度 a∈(0,1)。自由体素上的每源响应为 0 或 a，总响应是各源响应之和，可以超过 1。一个全亮源贡献常量 a。障碍物用独立的掩码标明。每源掩码以 packbits 和 Zstandard 保存，逐源强度及叠加浮点数组可以从原始数据精确重建。概率标签使用原版的压缩日志与逐场景压缩 NPZ，无需导出另一份 SQLite 或融合标签。

## 检查与继续运行

在已安装 v3 的服务器上执行：

```bash
cd /home/qq/yiyu/RIND3D_Server
bash run_3d_delivery.sh pilot --count 256 --reuse-only
```

pilot 默认读同级 rind3d_v3_benchmark_256。校验以原始 manifest 与文件 SHA-256 为依据，并逐窗口核对应该存在的标签编号、状态和证书。缺失记录会计入 incomplete_slots 并返回非零。移除 --reuse-only 可以调用原版生成器补齐指定范围的缺项。

有足够磁盘余量时再启动全量：

```bash
bash run_3d_delivery.sh full --gpus 0-7
bash run_3d_delivery.sh status
```

full 在 tmux 中续跑原 rind3d_100k_v3 目录。按实际缺口选择 slot 范围，沿用场景、标签日志和已合并的逐场景文件。默认保留 4 GiB 磁盘余量，每 5 秒检查一次运行中的生成进程。可指定 --min-free-gib；多个在途写入仍需要空间。服务端完整数据集同时包含 scenes、labels 以及原始合同与清单，续跑时须保留这些文件。probe 用于独立实验，只有有直接明暗边界的源会启动求解。

## 读取窗口

```bash
source r3d_env.sh
PYTHONPATH="all_sources:RIND3D_Dataset100K:${PYTHONPATH:-}" python - <<'PY'
from v3_windows import WindowScene
scene = WindowScene("/home/qq/yiyu/rind3d_v3_benchmark_256", 2)
window = scene.window(0)
print("参与响应的源及强度", window["source_ids"], window["strengths"])
print("有位置标签的源", window["label_source_ids"])
print("总响应范围", window["response"].min(), window["response"].max())
PY
```

source_response、strengths、visibility 和 source_xyz 的第一维按 source_ids 顺序排列。source_fields 以原始源编号为键，其值是 128³ 源空间网格上的稀疏 (cell_ids, probability_mass)。上例中 0 号源全亮，2 号源形成边界。两者都进入总响应，source_fields 的唯一键为 2。真实坐标仅供评估。重复读取同一场景时可复用 WindowScene 实例。
