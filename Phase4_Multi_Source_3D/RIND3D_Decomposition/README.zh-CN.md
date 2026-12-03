# 3D 分解标签（RDS）

对应 methodology 3.3.1。核心算法在 [rds.py](../../Phase2_Multi_Source/src/rind_phase2/rds.py)，与维度无关，只读窗口响应和窗口内障碍掩膜。

```bash
source ../RIND3D_HANDOFF/env.sh
$RIND3D_LABEL_PY build_rds_labels.py --root <RIND3D-100K 根目录> --output <新目录> \
    --seed <整数> --minimum-strength <0 到 1> --workers 4
$RIND3D_LABEL_PY -m unittest test_rds_labels
```

- **强度**：3D 数据各源通道都是单位强度，直接相加会有等强源，RDS 会错并。这里给每个源一个 `(minimum, 1]` 上的随机强度，只由 `(seed, slot)` 决定，同场景所有窗口共用。训练时的响应必须用同一组强度（每个场景文件里的 `source_strengths`）。
- **目标**：`load_masks(path, window, side)` 返回 `(R, L, L, L)` 掩膜（Z, Y, X）和 RDS 强度。掩膜是无序集合。
- **跳过**：响应恒定的窗口不生成标签。
- **核对**：`records.json` 记录每个窗口的层是否等于有效层。核对用到各源通道，RDS 本身不用；重建成功不代表层正确。

本机 256 个场景的核对结果（`--seed 11 --minimum-strength 0.05`，容差 1e-9，整窗与有效层完全一致的比例）：

| 边长 | 窗口数 | 全部 | 1 层 | 2 层 | 3 层 | 4 层 |
|---|---|---|---|---|---|---|
| 64 | 1,024 | 98.1% | 100% | 99.8% | 99.4% | 71.7% |
| 128 | 1,024 | 96.4% | 100% | 99.8% | 96.6% | 76.2% |
| 256 | 1,024 | 84.6% | 100% | 98.9% | 88.5% | 59.0% |

出错的主要来源是阴影边界在同一对体素之间重合，窗口越大越常见（附录 A 的 A1 不成立）。

完整过程、按“不可区分不算失败”口径的结果，以及失败来源分析见 [RDS_REPORT.zh-CN.md](RDS_REPORT.zh-CN.md)。
