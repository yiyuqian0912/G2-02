"""Inventory a RIND server and optionally archive installed 2D scene data, without deleting inputs."""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


def emit(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=False), flush=True)


def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def files_under(root):
    def raise_error(exc):
        raise exc

    files = {}
    for parent, dirs, names in os.walk(root, onerror=raise_error):
        for name in dirs + names:
            path = Path(parent, name)
            if path.is_symlink():
                raise ValueError("contains a symlink; inspect its backing data before archiving: " + str(path))
        for name in names:
            path = Path(parent, name)
            if not path.is_file():
                raise ValueError("not a regular file: " + str(path))
            files[path.relative_to(root).as_posix()] = path
    return files


def verify(archive, folder):
    files = files_under(folder)
    with zipfile.ZipFile(archive) as z:
        if len(z.infolist()) != len(files) or set(z.namelist()) != set(files):
            raise ValueError("archive file list differs from source: " + str(folder))
        for name, path in files.items():
            with path.open("rb") as src, z.open(name) as restored:
                if digest(src) != digest(restored):
                    raise ValueError("SHA-256 mismatch: " + str(path))
    return len(files)


def archive_folder(folder, base, destination):
    path = destination / folder.relative_to(base).parent / (folder.name + ".zip")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        count = verify(path, folder)
    else:
        files = files_under(folder)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", suffix=".zip") as tmp:
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3,
                                 allowZip64=True) as z:
                for name, src in sorted(files.items()):
                    with src.open("rb") as inp, z.open(name, "w", force_zip64=True) as out:
                        for chunk in iter(lambda: inp.read(8 << 20), b""):
                            if shutil.disk_usage(path.parent).free < 1 << 30:
                                raise OSError("less than 1 GiB free on archive filesystem")
                            out.write(chunk)
            tmp.flush()
            os.fsync(tmp.fileno())
            count = verify(tmp.name, folder)
            os.link(tmp.name, path)  # publish only after verification; never replace another run
    emit("archive_verified", source=str(folder), archive=str(path), files=count,
         zip_bytes=path.stat().st_size)


def inventory(base, destination):
    roots, experiments = [], []
    skip = {".git", ".venv", ".runtime_reuse", "__pycache__", "node_modules"}
    def inaccessible(exc):
        emit("unreadable_directory", detail=str(exc))
    for parent, dirs, names in os.walk(base, onerror=inaccessible):
        path = Path(parent)
        dirs[:] = sorted(d for d in dirs if d not in skip and path / d != destination
                         and "rind3d" not in d.lower() and d not in {"Phase3_Single_Source_3D", "Phase4_Multi_Source_3D"})
        if path.name in {"outputs", "runtime_cache", "experiments", "results"}:
            experiments.append(path)
        for d in dirs:
            if (path / d).is_symlink():
                emit("linked_directory", path=str(path / d), target=os.readlink(path / d))
        if "manifest.json" in names and ("visibility_bits.npy" in names or "driver_strengths.npy" in names
                                         or "scene_splits.json" in names):
            manifest = json.loads((path / "manifest.json").read_text())
            if "visibility_bits.npy" in names or manifest.get("dataset_layout") in {
                    "rind-strength-overlay-v1", "rind-virtual-union-v1"}:
                roots.append(path)
                emit("2d_scene_directory", path=str(path), scenes=manifest.get("num_scenes"),
                     layout=manifest.get("dataset_layout", "arrays"), base=manifest.get("base_root"),
                     components=manifest.get("components"))
                dirs[:] = []
        for name in names:
            if name.lower().startswith("rind") and name.lower().endswith((".zip", ".tar.gz")):
                file = path / name
                emit("existing_package", path=str(file), bytes=file.lstat().st_size)
    return roots, experiments


def last_records(path, accepted_only=False):
    records = {}
    if not path.exists():
        return records
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                emit("uncommitted_tail_excluded", path=str(path))
                break
            r = json.loads(line)
            if not accepted_only or r.get("status") == "accepted":
                records[int(r["slot"])] = r.get("statuses", {}) if not accepted_only else (
                    int(r["k"]), [int(w[1]) for w in r["windows"]])
    return records


def report_3d(root):
    if not root.is_dir():
        return
    physical = last_records(root / "manifest/physical.jsonl", accepted_only=True)
    labels = last_records(root / "labels/consolidated.jsonl")
    total = sum(k * len(masks) for k, masks in physical.values())
    informative = sum(bin(mask).count("1") for _, masks in physical.values() for mask in masks)
    status = collections.Counter()
    for slot in physical.keys() & labels.keys():
        status.update(labels[slot])
    emit("3d_manifest_counts", root=str(root), accepted=len(physical),
         windows=sum(len(masks) for _, masks in physical.values()), all_source_windows=total,
         interface_source_windows=informative, no_interface_source_windows=total-informative,
         scenes_without_consolidated_entry=len(physical.keys()-labels.keys()), consolidated_status=status,
         completion_report=(root / "GENERATION_COMPLETE.json").is_file())
    for name in ("CONTRACT.json", "CODE.json"):
        if (root / name).exists():
            with (root / name).open("rb") as stream:
                emit("3d_identity", path=str(root / name), sha256=digest(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--archive-2d", action="store_true")
    args = parser.parse_args()
    base = args.base.resolve(strict=True)
    destination = base / "rind_2d_preserved"
    for path in (base, Path("/data1"), Path("/data2")):
        if path.exists():
            space = shutil.disk_usage(path)
            emit("filesystem", path=str(path), device=path.stat().st_dev, free_GiB=round(space.free/2**30, 2),
                 available_inodes=os.statvfs(path).f_favail)
    roots, experiments = inventory(base, destination)
    for folder in [base] + sorted(set(experiments)) + roots:
        if sys.platform.startswith("linux"):
            result = subprocess.run(["du", "-x", "-k", "--max-depth=1", "--", str(folder)],
                                    stdout=subprocess.PIPE, text=True)
            lines = sorted(result.stdout.splitlines(), key=lambda s:int(s.split("\t", 1)[0]), reverse=True)[:12]
            emit("allocated_KiB", folder=str(folder), lines=lines, complete=result.returncode==0)
    for name in ("rind3d_v3_benchmark_256", "rind3d_100k_v3"):
        report_3d(base / name)
    latest = base / "RIND3D_Server/pipeline_runs/latest.json"
    if latest.is_file():
        state = json.loads(latest.read_text())
        emit("last_recorded_pipeline_state", **{k: state.get(k) for k in
             ("status", "stage", "exit_code", "full_root", "gpus", "log")})
    if args.archive_2d:
        if not roots:
            raise SystemExit("No installed 2D scene data found under " + str(base))
        errors = 0
        for root in roots:
            emit("verifying_or_archiving", path=str(root))
            try:
                archive_folder(root, base, destination)
            except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
                emit("archive_error", path=str(root), detail=str(exc))
                errors += 1
        emit("finished", verified_2d_folders=len(roots)-errors, archive_errors=errors, archive_root=str(destination),
             removed_files=0)
        if errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
