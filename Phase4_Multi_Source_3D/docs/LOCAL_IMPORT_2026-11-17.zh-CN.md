# 本地 3D 更新与交付包读取记录

检查日期：2026-11-17。

## 代码更新

已从 `origin/yushu/3d` 执行 `git pull --ff-only`，本地 main 从 `4ed9419` 更新至 `267edce`。这是仓库文档指定的 3D 正式预生产分支。另有 `yushu/3d-experiment` 等研究分支，已获取远端引用，没有将独立实验分支混合进当前代码。

本地原有 21 个已修改文件均保留：README 中文版做了无冲突三方合并，其余文件 SHA256 与更新前一致。原有未提交文件保留。未向 GitHub 推送。

入口：

- [Phase3：三维单源](../../Phase3_Single_Source_3D/README.md)。
- [Phase4：三维多源](../README.md)。
- [100K 当前流水线](../RIND3D_Dataset100K/README.md)。
- [v2 协议](../RIND3D_Dataset100K/contract/RIND3D_100K_CONTRACT_v2.json)。

## 已读取的本地包

文件：`rind3d_100k_handoff_5560a20268d3.tar.gz`（已解包；原压缩包于 2026-12-03 移出仓库目录，单独存放）。

SHA256：`b4f0093b994dad538bde9e0ee5fd3fa4c732c1ccfed1dc4be53ea676497d74d9`。

解包位置：[Phase4/data/handoffs/rind3d_100k_5560a20268d3](../data/handoffs/rind3d_100k_5560a20268d3/)。全部 382 个清单文件的长度与 SHA256 校验通过；归档含清单本身共 383 个文件，解压约 40.9 MiB。原压缩包另行保存。

**这个包是 100K 生产交付包，不是已经生成的 100,000 场景数据。**

它包括：

- 旧版 v1 的生成/标注代码、说明和部分离线依赖。
- 4 个 physical JSON 参考记录。
- 14 个用于标注回归的输入 NPZ：几何平面、窗口原点、局部 lit/solid 压缩位图；另附参考输出摘要。它们不是 14 个完整生产场景，也不是完整后验训练集。
- 没有生产 `scenes/` 容器，没有生产 `manifest/physical.jsonl`。实际完整生产场景数为 0。

14 个真实局部位图已使用当前解码逻辑成功读取：64³ 有 4 个，128³ 有 3 个，256³ 有 7 个。检查了数组形状、1024³ 世界坐标范围及自由体素中的亮/暗样例。参考证书值仅被读取，没有在本机重新计算认证后验。

数据快照单独保存，并通过 `.git/info/exclude` 排除原始材料，未将旧代码覆盖到新代码上。

## 新旧版本区别

| 项目 | 所放交付包 | 当前拉取代码 |
|---|---|---|
| 提交 | 5560a20 | 267edce |
| 协议 | v1 | v2，仍为 provisional |
| 标注 | tau-pencil TPE | FastLabel v3.4 为默认，TPE 留作参考 |
| K 的分布 | 自适应控制器 | 声明的 κ=(0.15,0.15,0.15,0.55) |
| 窗口选择 | 按有效层数削薄以平衡 | natural + 可选 coverage，显式训练权重 |

v2 的目标规模为 100,000 场景、每场 12 个窗口（64/128/256 各 4 个）、K=1–4、逐源二值通道、128³ 位置后验。未计算或保存全场 1024³ 响应。学生输入约定为局部 solid、一个 response 通道、L 和 origin；权重、源数和真源位置不进入学生输入。

## 检查结果

当前代码的 `test_sampling.py` 和 `test_storage_loader.py`：**20 passed**。

覆盖声明采样、权重、读写持久性、标签认证状态/缺失策略、学生输入白名单等；测试中的合成容器只验证接口，不计入真实数据规模。

为这些轻量检查，依赖仅安装到 `/tmp/rind3d-intake-deps`，没有改变 Phase1 的 Python 环境。检查使用本机 Python 3.14；3D 项目声明的正式环境为 Python >=3.12,<3.14，因此这些检查不等于正式环境和 GPU 物理后端认证。

尚未运行原生几何认证、CUDA 生成、GPU 标注、H20 canary 或训练。当前分支仍要求按 H20 canary runbook 验证后再决定大规模生产。

完整机器记录：[IMPORT_2026-11-17.json](../data/handoffs/IMPORT_2026-11-17.json)。
