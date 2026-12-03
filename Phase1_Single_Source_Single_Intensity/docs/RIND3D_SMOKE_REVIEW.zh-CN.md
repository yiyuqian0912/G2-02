# H20 smoke 摘要差异：诊断记录

证据：`Phase4_Multi_Source_3D/data/diagnostics/smoke_diagnosis.tar.gz`，
服务器诊断时间 2026-11-19 19:24:49 UTC。这里记录的是自检样例，256/100K 尚未放行。

## 已确认

1. 安装、原生导入、CUDA 基础 kernel、v1 位图、v2 FastLabel、v3 Gate A 与两场景节点校验通过。
2. v2/v3 保存的窗口、压缩前响应位图摘要和选择统计，与原参考完全一致；4/8 个 scene_id 不同。
   H20 上重新生成的几何 ID 与本机先前保存值 8/8 一致，所有保存 scene_id 的内部重算都一致。
3. 回归样例 `1ea84aaf_249` 的 CPU、G2 host-only、GPU 默认和 GPU float64 四种结果逐字节相同：
   digest=`86239664fe9767e9`，cell=808753，单记录 IN，TV bound=0。
   默认 GPU 实际执行 90 段、234,915 entries，fallback=0，因此不是关闭 GPU 后得到的一致性。
4. 原参考 digest=`8787c7adeb7cbc2a`。Mac CPU 重算复现该参考；体积为
   `1.6552373654865926e-12`。H20 为 `1.6552373654850386e-12`：
   绝对差 `1.5539928744129756e-24`，相对差约 `9.38834e-13`。
   两者归一化后均为同一格的一点质量，分布 TV=0。此结论只覆盖已比较的这个样例。
5. v3 `(slot=2,window=0,source=2)` 的教师输出重复两次逐字节相同：
   digest=`91bcebdbde567f9b`，103 cells，certified_stat，TV bound=0.05；
   与参考摘要不同，但参考和当前的证书摘要 n/K/stage/round/a1/a2 相同。
   slot=0 的已抽查样例也有相同证书摘要和 cell 数；slot=3 的控制样例复现原摘要。
   原参考只保存标签 hash，没有逐格数组，不能仅凭 cell 数与证书字段声称概率完全相同。
6. 教师随机流使用 `(base_seed,slot,window,source)`，不使用 scene_id；两类失败不能简单归为 ID 传递错误。

## 环境与范围

H20：Linux x86_64/glibc2.31，Python3.12.13，NumPy2.5.4，Numba0.68.1，LLVM0.50.0，
SciPy1.18.1，CuPy14.2.0。NumPy 可用 AVX-512，动态 OpenBLAS 使用 SkylakeX 路径。
Mac：ARM64，Python3.14，NumPy2.5.5，Numba0.67.0，LLVM0.49.0。

Mac 和 H20 对相同种子生成的几何 float64 字段存在约 1e-17～2e-16 差异。
这是环境敏感性的直接观测，但两端软件版本也不同，不能单凭它认定唯一根因为 AVX-512。
NumPy 并不承诺不同构建、机器与环境下相同种子产生全部逐位相同的数值，见
[NumPy compatibility policy](https://numpy.org/doc/stable/reference/random/compatibility.html)。

## 已在 H20 验证的修复

新增证据：`data/diagnostics/numerics_profiles.json`。各配置均为隔离子进程，不改参考或数学源码。

| 配置 | 8 个场景 ID 匹配 | CPU 回归摘要 | 原版完整 smoke |
|---|---:|---|---|
| 原生调度 | 4/8 | 不匹配 | 先前失败 |
| 仅关闭 NumPy AVX-512 | 8/8 | 不匹配 | 未再次运行 |
| 仅 Haswell BLAS | 4/8 | 精确匹配 | 未再次运行 |
| 关闭 NumPy AVX-512 + Haswell BLAS | 8/8 | 精确匹配 | 全 11 项 PASS，exit=0 |
| baseline + Nehalem BLAS | 6/8 | 精确匹配 | 未再次运行 |

修复参数为：

```bash
export NPY_DISABLE_CPU_FEATURES=X86_V4,AVX512_ICL,AVX512_SPR
export OPENBLAS_CORETYPE=Haswell
```

完整验证结果：Posterior 22 passed / 4 skipped；Dataset100K 155 passed；v1/v2/v3 物理与教师
fixtures 全部通过；v3 Gate A 两窗的 field_diff、batch_disagree、bad_violation 均为 0；两场景
节点的 3,840 个物理抽查与 480 个独立抽查均无差异；日志恢复检查通过。

这些实验在目标 H20 服务器样例中分别隔离了 NumPy SIMD 调度和 BLAS 调度的影响。修复没有修改 CUDA kernel、
降低 GPU 精度、更新参考摘要或放宽数值容差。CPU 路径调整对实际总吞吐的影响仍要用 256 场景测量。

部署入口、安装脚本、手工 256 包装器及生成的 r3d_env.sh 已统一上述参数。每个生成 worker 继承父进程
环境。原物理/教师 92 文件仍保持冻结版本。

已经安装且完成此次验证的服务器可以传 `--verified-smoke numerics_profiles.json`：必须核对全部 11
项原版 PASS、选中的精确参数、原始报告未改、当前软件版本/NVRTC、已安装环境路径与冻结源摘要，
并重新验证包文件后才复用，省去重复安装和完整 smoke。校验任何一项不一致就停止；不是无条件 skip。

256 仍然前台运行、结束即退出；全量需要另行明确启动。目前没有声称已经完成 256 或 100K 数据生成。
验证摘要另存于 [RIND3D_H20_NUMERICS_VALIDATION.json](RIND3D_H20_NUMERICS_VALIDATION.json)。
