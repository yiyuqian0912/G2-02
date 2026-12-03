#!/usr/bin/env python3
"""Build one stable-name, source-only 3D server package from the pinned Git tree."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time

PHASE1 = Path(__file__).resolve().parents[1]
REPO = PHASE1.parent
TOP = "RIND3D_Server"
PATHS = ["RIND3D_Generator", "RIND3D_Posterior", "RIND3D_Dataset1K", "RIND3D_Dataset100K",
         "docs/RIND3D", "PRODUCTION_RUNBOOK.md", "HANDOFF.md", "RELEASE_CANARY_2026-11-18.md",
         "RIND3D_100K_V3_CONTRACT.md"]

VERIFY = '''#!/usr/bin/env python3
import hashlib, json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'PACKAGE_MANIFEST.json').read_text())
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()
bad=[]
for name, expected in manifest['files'].items():
    path=root/name
    if not path.is_file() or digest(path)!=expected['sha256']:
        bad.append(name)
if bad:
    raise SystemExit('Package files missing/changed: '+', '.join(bad))
print(f"Package OK: {len(manifest['files'])} files; commit={manifest['commit']}")
'''

RUN = '''#!/usr/bin/env bash
set -euo pipefail
R3D_SERVER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$R3D_SERVER_DIR"
if [[ ! -f r3d_env.sh ]]; then echo 'First run: bash setup.sh' >&2; exit 2; fi
source r3d_env.sh
exec bash "$R3D_SERVER_DIR/benchmark_rind3d_256.sh" --root "${R3D_WORK_ROOT:-/home/qq/yiyu}/rind3d_v3_benchmark_256" "$@"
'''

PACK_VIEW = '''#!/usr/bin/env bash
set -euo pipefail
R3D_WORK_ROOT="${R3D_WORK_ROOT:-/home/qq/yiyu}"
R3D_DATA_DIR="${1:-$R3D_WORK_ROOT/rind3d_v3_benchmark_256}"
R3D_EXPORT_FILE="${2:-$R3D_WORK_ROOT/rind3d_256_view.tar.gz}"
R3D_DATA_DIR=$(cd "$R3D_DATA_DIR" && pwd -P)
R3D_DATA_NAME=$(basename "$R3D_DATA_DIR")
if [[ ! -f "$R3D_DATA_DIR/manifest/physical.jsonl" ]]; then echo 'No scene manifest in this data root' >&2; exit 2; fi
mkdir -p "$(dirname "$R3D_EXPORT_FILE")"
tar --exclude="$R3D_DATA_NAME/.cache" --exclude="$R3D_DATA_NAME/labels/journal" \\
  -czf "$R3D_EXPORT_FILE" -C "$(dirname "$R3D_DATA_DIR")" "$R3D_DATA_NAME"
echo "Saved: $R3D_EXPORT_FILE"
'''

README = '''# RIND3D：首次部署及 256 场景前台计时

此包包含完整的生成/标注源码、固定协议及回归 fixtures、Python 3.12 安装包装脚本和计时脚本。
不含数据集、编译缓存、虚拟环境或训练权重。无需在服务器 git clone；解压后目录为 /home/qq/yiyu/RIND3D_Server。
来源提交见 PACKAGE_MANIFEST.json；物理/标签生成源码保持原样。

首次联网安装需要 NVIDIA 驱动、g++ >= 11 和 GMP/MPFR/zstd/Boost 开发头文件。
安装器按需安装 uv、Python 3.12 和 CMake >= 3.24，随后运行原发布版安装器构建几何扩展。
CGAL、Python/CUDA 依赖首次仍需联网下载；该包不是含所有依赖的离线镜像。

服务器终端依次执行：

```bash
cd /home/qq/yiyu
tar -xzf RIND3D_Update.tar.gz
cd /home/qq/yiyu/RIND3D_Server
sudo apt-get update
sudo apt-get install -y build-essential libgmp-dev libmpfr-dev libzstd-dev libboost-dev curl xz-utils libarchive-tools git
bash setup.sh
source r3d_env.sh
python RIND3D_Dataset100K/scripts/smoke_test.py --work "/home/qq/yiyu/rind3d_smoke_v3" --gpu 0
bash run_256.sh --gpus 0-7
```

GPU 参数表示物理编号，0-7 为 8 张卡；可改为 0,2,4。smoke 的 --gpu 也应选其中一张。
256 场景前台运行，不用 tmux；保持 SSH/VPN 连接。smoke 不计入生成时间，须确认通过后再开始计时任务。
输出 root 是 /home/qq/yiyu/rind3d_v3_benchmark_256；该目录必须是新目录，避免复用缓存影响基准。重新测量可传 --root 新目录。
若数据 root 已存在，计时脚本拒绝覆盖；不要为了重新运行而删除已有结果。
均值、P50/P95、分视窗标签耗时、多卡总时间和吞吐在 TIMING_SUMMARY.json/.txt。
场景和标签任务并行，单任务均值不能直接相加当作总耗时。

完成后检查数据，再打包回本地：

```bash
python RIND3D_Dataset100K/scripts/verify_root.py "/home/qq/yiyu/rind3d_v3_benchmark_256" --labels --workers 8 --physics-every 8 --deep-every 32
python RIND3D_Dataset100K/scripts/coverage_report.py "/home/qq/yiyu/rind3d_v3_benchmark_256"
bash pack_256_view.sh
```

本地 Mac 终端执行：

```bash
cd ~/Desktop/G2-02/Phase4_Multi_Source_3D
mkdir -p data
scp -P "$RIND_SSH_PORT" "$RIND_SSH_HOST":/home/qq/yiyu/rind3d_256_view.tar.gz data/
tar -xzf data/rind3d_256_view.tar.gz -C data
bash run_browser_100k.sh --root data/rind3d_v3_benchmark_256 --port 8793 --open
```

可视化代码已在本地 G2-02/Phase4_Multi_Source_3D，不需要在服务器运行可视化。
服务器运行时间尚未实测；源码一致性、包完整性与可本地运行的轻量测试不替代 H20 smoke。
'''

OFFLINE_README = '''# RIND3D：Ubuntu 20.04 / x86_64 完整离线安装

本包已在本地下载 Linux 安装文件：Python 3.12、GCC/G++ 13.4、CMake、GMP/MPFR/zstd、
CGAL 6.2.1、Boost 1.92、完整的 Python/CUDA wheelhouse，以及原发布版生成/标签源码。
NVRTC 固定为 12.4.127，要求现有 NVIDIA 驱动 CUDA API >= 12.4；不包含或修改 NVIDIA 驱动。
不含场景、训练权重或旧渲染缓存。包来源、目标平台与文件校验在 PACKAGE_MANIFEST.json。

服务器不运行 apt-get/uv/pip 联网下载，不需要 sudo。所有依赖解压到项目私有 .runtime。
setup.sh 只用本地 explicit Conda 包和 --no-index wheelhouse；C++ 扩展仍需在服务器本机编译。
此包专用于 Linux x86_64 / glibc >= 2.31，不能把其中的 Linux Python 在 Mac 上运行。

服务器执行：

```bash
cd /home/qq/yiyu
tar -xzf RIND3D_Update.tar.gz
cd /home/qq/yiyu/RIND3D_Server
bash setup.sh && \\
source r3d_env.sh && \\
python RIND3D_Dataset100K/scripts/smoke_test.py --work "/home/qq/yiyu/rind3d_smoke_v3" --gpu 0 && \\
bash run_256.sh --gpus 0-7
```

先前 APT 失败不影响此流程，不必继续修改系统软件源。GPU 物理编号按实际可用卡修改，smoke 的
--gpu 也要选择其中一张。安装或 smoke 不通过时不会继续生成。前台运行期间保持 SSH/VPN。
输出在 /home/qq/yiyu/rind3d_v3_benchmark_256，耗时报告 TIMING_SUMMARY.json/.txt。已有数据根不会覆盖；
复测可给 run_256.sh 加 --root 新路径。

生成完成后的服务器检查与回传：

```bash
python RIND3D_Dataset100K/scripts/verify_root.py "/home/qq/yiyu/rind3d_v3_benchmark_256" --labels --workers 8 --physics-every 8 --deep-every 32
python RIND3D_Dataset100K/scripts/coverage_report.py "/home/qq/yiyu/rind3d_v3_benchmark_256"
bash pack_256_view.sh
```

本地 Mac：

```bash
cd ~/Desktop/G2-02/Phase4_Multi_Source_3D
mkdir -p data
scp -P "$RIND_SSH_PORT" "$RIND_SSH_HOST":/home/qq/yiyu/rind3d_256_view.tar.gz data/
tar -xzf data/rind3d_256_view.tar.gz -C data
bash run_browser_100k.sh --root data/rind3d_v3_benchmark_256 --port 8793 --open
```

旧 .venv 不参与这次安装，也不删除。运行使用 r3d_env.sh 指向的 .runtime/bin/python。
离线依赖已核对哈希、Python/平台标签与依赖闭包；Mac 上无法执行 Linux 原生编译和 H20 smoke，
必须以服务器实际安装及检查结果为准。
'''

REUSE_README = '''# RIND3D：先前台 256，再单独启动全量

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
bash run_all.sh canary --gpus 0-7 \\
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
rsync -avP -e "ssh -p $RIND_SSH_PORT" \\
  RIND3D_Path_Update.py RIND3D_Path_Update.py.sha256 \\
  "$RIND_SSH_HOST":/home/qq/yiyu/
```

服务器执行：

```bash
cd /home/qq/yiyu
sha256sum -c RIND3D_Path_Update.py.sha256 && \\
python3 RIND3D_Path_Update.py && \\
cd RIND3D_Server && \\
bash run_all.sh canary --gpus 0-7
```

补丁验证已上传的 tar（可在工作目录或 /home/test），必要时移到工作目录，再在目标位置解压。
它只更新部署入口和清单，复用大包里的离线依赖。旧 home 安装目录不搬动、不删除。
检测到旧/新位置有任务运行时停止部署；已有目标数据保留，旧 home 下的数据不自动搬迁。
路径表保存在 SERVER_PATHS.json。

首次使用新完整包时，直接传到 `/home/qq/yiyu/`，校验和解压后运行同一 canary 命令：

```bash
cd /home/qq/yiyu
sha256sum -c RIND3D_Update.tar.gz.sha256 && \\
tar -xzf RIND3D_Update.tar.gz && \\
cd RIND3D_Server && \\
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
bash run_all.sh canary --gpus 0-7 \\
  --phys-per-gpu 1 --label-gpu-per-gpu 2 --label-cpu auto \\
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
rsync -avP -e "ssh -p $RIND_SSH_PORT" \\
  "$RIND_SSH_HOST":/home/qq/yiyu/rind3d_256_view.tar.gz data/
tar -xzf data/rind3d_256_view.tar.gz -C data
bash run_browser_100k.sh --root data/rind3d_v3_benchmark_256 --port 8793 --open
```

本地检查不替代服务器 Linux 原生构建、GPU 数值检查及八卡吞吐实测。
'''


def file_digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--offline-assets", type=Path, help="Verified Linux assets from prepare_rind3d_offline.py")
    parser.add_argument("--delivery-update", action="store_true",
                        help="Only package the v3 window supervision update for an installed v3 server")
    args = parser.parse_args()
    if args.out is None:
        package_dir = PHASE1/"output" if args.delivery_update else REPO/"Phase4_Multi_Source_3D/data/packages"
        args.out = package_dir/"RIND3D_Update.tar.gz"
    delivery = {"run_3d_delivery.sh": PHASE1/"scripts/run_3d_delivery.sh",
                "rind_storage_handoff.py": PHASE1/"tools/rind_storage_handoff.py"}
    for name in ("fields.py","generate.py","extreme_probe.py","v3_windows.py","README.zh-CN.md"):
        delivery["all_sources/"+name] = PHASE1/"tools/rind3d_delivery"/name
    delivery["run_3d_locator.sh"] = PHASE1 / "scripts/run_3d_locator.sh"
    delivery["run_3d_ablation.sh"] = PHASE1 / "scripts/run_3d_ablation.sh"
    for name in ("locator_data.py", "train.py", "benchmark.py", "metrics.py", "window_data.py", "window_ablation.py",
                 "ablation_model.py", "ablation_metrics.py", "README.zh-CN.md"):
        delivery["locator/" + name] = PHASE1 / "tools/rind3d_locator" / name
    delivery["run_3d_budget.sh"] = PHASE1 / "scripts/run_3d_budget.sh"
    delivery["run_3d_rl.sh"] = PHASE1 / "scripts/run_3d_rl.sh"
    delivery["locator/rds.py"] = REPO / "Phase2_Multi_Source/src/rind_phase2/rds.py"
    for source in (PHASE1 / "tools/rind3d_locator/budget").iterdir():
        if source.suffix in (".py", ".md"):
            delivery["locator/budget/" + source.name] = source
    delivery["run_3d_decomposition.sh"] = PHASE1 / "scripts/run_3d_decomposition.sh"
    for source in (PHASE1 / "tools/rind3d_locator/decomposition").iterdir():
        if source.suffix in (".py", ".md"):
            delivery["locator/decomposition/" + source.name] = source
    student = Path("RIND3D_StudentResearch/pilot/student.py")
    delivery[str(student)] = REPO / "Phase4_Multi_Source_3D" / student
    if args.delivery_update:
        if args.offline_assets:
            parser.error("--delivery-update uses the existing server environment")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temp = args.out.with_name(args.out.name+".tmp")
        with tarfile.open(temp, "w:gz", format=tarfile.USTAR_FORMAT) as output:
            for name, source in sorted(delivery.items()):
                data = source.read_bytes()
                member = tarfile.TarInfo(f"{TOP}/{name}")
                member.mode = 0o755 if name.endswith(".sh") else 0o644
                member.size = len(data)
                output.addfile(member, io.BytesIO(data))
        temp.replace(args.out)
        checksum = file_digest(args.out)
        args.out.with_name(args.out.name+".sha256").write_text(f"{checksum}  {args.out.name}\n")
        print(f"{args.out}  {args.out.stat().st_size} bytes  sha256={checksum}")
        return
    reuse = bool(args.offline_assets and (args.offline_assets / "SERVER_REUSE.json").is_file())
    commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    raw = subprocess.check_output(["git", "-C", str(REPO), "archive", "--format=tar", "HEAD:Phase4_Multi_Source_3D", "--", *PATHS])
    files, modes = {}, {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as source:
        for member in source:
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported archive member: {member.name}")
            files[member.name] = source.extractfile(member).read()
            modes[member.name] = member.mode
    setup = "setup_rind3d_reuse.sh" if reuse else ("setup_rind3d_offline.sh" if args.offline_assets else "setup_rind3d_server.sh")
    for name, content in {"setup.sh": (PHASE1 / "scripts" / setup).read_bytes(),
                          "benchmark_rind3d_256.sh": (PHASE1 / "scripts/benchmark_rind3d_256.sh").read_bytes(),
                          "verify_package.py": VERIFY.encode(), "run_256.sh": RUN.encode(),
                          "run_all.sh": (PHASE1 / "scripts/run_rind3d_all.sh").read_bytes(),
                          "pipeline_100k.py": (PHASE1 / "tools/rind3d_pipeline.py").read_bytes(),
                          "pipeline_checks.py": (PHASE1 / "tools/rind3d_pipeline_checks.py").read_bytes(),
                          "performance_monitor.py": (PHASE1 / "tools/performance_monitor.py").read_bytes(),
                          "H20_8GPU_AUDIT.zh-CN.md": (PHASE1 / "docs/RIND3D_H20_8GPU_AUDIT.zh-CN.md").read_bytes(),
                          "H20_NUMERICS_VALIDATION.json": (PHASE1 / "docs/RIND3D_H20_NUMERICS_VALIDATION.json").read_bytes(),
                          "pack_256_view.sh": PACK_VIEW.encode(), "SERVER_README.zh-CN.md": (REUSE_README if reuse else (OFFLINE_README if args.offline_assets else README)).encode()}.items():
        files[name] = content
        modes[name] = 0o755 if name.endswith((".sh", ".py")) else 0o644
    if reuse:
        files['reuse_server_deps.py']=(PHASE1/'tools/reuse_rind3d_dependencies.py').read_bytes()
        modes['reuse_server_deps.py']=0o755
    for name, source in delivery.items():
        files[name] = source.read_bytes()
        modes[name] = 0o755 if name.endswith(".sh") else 0o644
    local_files = {}
    inventory = {name:dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)) for name,data in sorted(files.items())}
    offline = None
    if args.offline_assets:
        base = args.offline_assets.resolve()
        offline = json.loads((base / "COMPLETE.json").read_text())
        for path in sorted(base.rglob('*')):
            if not path.is_file() or 'solver-cache' in path.parts or path.name.endswith('.part'):
                continue
            name = 'offline/' + str(path.relative_to(base))
            local_files[name] = path
            inventory[name] = dict(sha256=file_digest(path), bytes=path.stat().st_size)
            modes[name] = 0o755 if name == 'offline/bin/micromamba' else 0o644
        packages = json.loads((base / "conda-packages.json").read_text())
        files['offline/conda-explicit.tsv'] = ''.join(f"{row['fn']}\t{row['md5']}\n" for row in packages).encode()
        bootstrap = ['offline/bin/micromamba'] + ['offline/conda/' + row['fn'] for row in packages]
        files['offline/bootstrap.sha256'] = ''.join(f"{inventory[name]['sha256']}  {name}\n" for name in bootstrap).encode()
        for name in ['offline/conda-explicit.tsv', 'offline/bootstrap.sha256']:
            modes[name] = 0o644
            inventory[name] = dict(sha256=hashlib.sha256(files[name]).hexdigest(), bytes=len(files[name]))
    manifest = dict(commit=commit, created_unix=time.time(), contract="rind3d-100k-contract-v3", offline=offline, files=inventory)
    files["PACKAGE_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    modes["PACKAGE_MANIFEST.json"] = 0o644
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(args.out.name + ".tmp")
    with tarfile.open(temporary, "w:gz", format=tarfile.USTAR_FORMAT, compresslevel=1 if offline else 9) as output:
        for name in sorted(set(files) | set(local_files)):
            member = tarfile.TarInfo(f"{TOP}/{name}")
            member.mode, member.mtime = modes[name], int(manifest["created_unix"])
            if name in local_files:
                member.size = local_files[name].stat().st_size
                with local_files[name].open('rb') as stream: output.addfile(member, stream)
            else:
                data = files[name]
                member.size = len(data)
                output.addfile(member, io.BytesIO(data))
    temporary.replace(args.out)
    checksum = file_digest(args.out)
    args.out.with_name(args.out.name + ".sha256").write_text(f"{checksum}  {args.out.name}\n")
    print(json.dumps(dict(path=str(args.out), sha256=checksum, bytes=args.out.stat().st_size, files=len(files)+len(local_files), commit=commit, offline=bool(offline))))


if __name__ == "__main__":
    main()
