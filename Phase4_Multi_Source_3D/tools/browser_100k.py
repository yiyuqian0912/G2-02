#!/usr/bin/env python3
"""Read-only v3 100K viewer. Uses stored crops/labels; no CUDA or native renderer.

ZYX response volumes and XYZ-flat posterior cells intentionally have different
axis layouts. Sources are evaluation annotations, never posterior inputs.
"""
import argparse
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
import threading
from urllib.parse import parse_qs, urlsplit
import webbrowser

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection

PHASE4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE4 / "RIND3D_Dataset100K"))
from rind3d_100k.storage import SceneFile, labels_path, read_jsonl, scene_path, task_key

GRID = 128
WEB = Path(__file__).with_name("web_100k")
VENDOR = PHASE4.parent / "Phase3_Single_Source_3D/src/rind_phase3/web/vendor"


def mesh_bodies(P, K, resolution):
    """Float64 DISPLAY meshes from stored a.x+d<=0 rows. Never physical truth."""
    bodies, warnings = [], []
    for body, count in enumerate(K):
        try:
            rows = np.asarray(P[body, :int(count)], dtype=float)
            norms = np.linalg.norm(rows[:, :3], axis=1)
            if not len(rows) or np.any(norms == 0):
                raise ValueError("invalid halfspace normals")
            rows = rows / norms[:, None]
            fit = linprog([0., 0., 0., -1.], A_ub=np.column_stack((rows[:, :3], np.ones(len(rows)))),
                          b_ub=-rows[:, 3], bounds=[(None, None)] * 3 + [(0, None)], method="highs")
            if not fit.success or fit.x[3] <= 0:
                raise ValueError("no strict display interior")
            vertices = HalfspaceIntersection(rows, fit.x[:3]).intersections
            hull = ConvexHull(vertices)
            bodies.append(dict(id=body, vertices=(vertices * resolution).tolist(), faces=hull.simplices.tolist()))
        except (ValueError, RuntimeError) as exc:
            warnings.append(f"Obstacle {body}: display mesh unavailable: {exc}")
    return bodies, warnings


def plane_zyx(volume, axis, index):
    """Rows/cols: XY->Y/X, XZ->Z/X, YZ->Z/Y; displayed coordinates increase up/right."""
    if axis == "xy":
        return volume[index, :, :]
    if axis == "xz":
        return volume[:, index, :]
    if axis == "yz":
        return volume[:, :, index]
    raise ValueError("axis must be xy, xz or yz")


def posterior_display(cells, lo, resolution, max_points=40000, mass=0.90):
    """Full-mass projections; 3D points alone are display-limited. No fallback truth."""
    if not 0 < mass <= 1 or not 1 <= max_points <= 100000:
        raise ValueError("mass must be in (0, 1]; max_points must be in [1, 100000]")
    cells = np.asarray(cells, np.int64)
    lo = np.asarray(lo, np.float64)
    if cells.shape != lo.shape or cells.ndim != 1 or np.any(cells < 0) or np.any(cells >= GRID**3):
        raise ValueError("invalid sparse teacher cell indices")
    if not len(cells) or not np.isfinite(lo).all() or np.any(lo < 0) or lo.sum() <= 0:
        raise ValueError("teacher volumes must be finite, nonnegative and have positive sum")
    # Consolidated records are per-cell sums; duplicate cells would invalidate HPD statistics.
    if len(np.unique(cells)) != len(cells):
        raise ValueError("duplicate teacher cell indices")
    q = lo / lo.sum()              # Canonical loader normalization: lo / sum(lo).
    xyz = np.column_stack((cells // (GRID * GRID), cells // GRID % GRID, cells % GRID))
    dense = np.zeros((GRID, GRID, GRID), np.float64)
    dense[xyz[:, 0], xyz[:, 1], xyz[:, 2]] = q
    projections = {"xy": dense.sum(axis=2).T, "xz": dense.sum(axis=1).T, "yz": dense.sum(axis=0).T}
    positive = q > 0
    order = np.flatnonzero(positive)[np.argsort(-q[positive], kind="stable")]
    needed = min(int(np.searchsorted(np.cumsum(q[order]), mass, side="left")) + 1, len(order))
    selected = order[:min(needed, max_points)]
    return dict(grid=GRID, entropy=float(-(q[positive] * np.log(q[positive])).sum()),
                support_cells=int(positive.sum()), total_mass=float(q.sum()),
                projections={key: value.tolist() for key, value in projections.items()},
                points=((xyz[selected] + .5) * resolution / GRID).tolist(), q=q[selected].tolist(),
                displayed_mass=float(q[selected].sum()), point_limit=max_points, requested_mass=mass)


def response_volume(solid, response, origin, max_side=48):
    """Block averages of STORED voxels, with exact counts and world-coordinate edges.

    This is display aggregation, not a new render or a low-resolution physical field.
    Arrays stay Z/Y/X; each block covers its actual (possibly shorter) last interval.
    """
    solid = np.asarray(solid, dtype=bool)
    response = np.asarray(response)
    origin = np.asarray(origin, dtype=float)
    if (solid.ndim != 3 or solid.shape != response.shape or not all(solid.shape)
            or origin.shape != (3,) or not np.isfinite(origin).all()
            or not np.isfinite(response).all() or np.any(response < 0)):
        raise ValueError("invalid stored response volume")
    if not isinstance(max_side, (int, np.integer)) or not 8 <= max_side <= 64:
        raise ValueError("max_side must be an integer in [8, 64]")
    step = max(1, int(np.ceil(max(solid.shape) / max_side)))
    starts = [np.arange(0, length, step) for length in solid.shape]

    def sums(array):
        dtype = np.float64 if np.issubdtype(array.dtype, np.floating) else np.int64
        for axis, indices in enumerate(starts):
            array = np.add.reduceat(array, indices, axis=axis, dtype=dtype)
        return array

    lengths = [np.diff(np.r_[indices, length]) for indices, length in zip(starts, solid.shape)]
    counts = lengths[0][:, None, None] * lengths[1][None, :, None] * lengths[2][None, None, :]
    solid_counts = sums(solid)
    free_counts = counts - solid_counts
    lit_counts = sums((response > 0) & ~solid)
    totals = sums(np.where(solid, 0, response))
    mean = np.divide(totals, free_counts, out=np.zeros_like(totals, dtype=float), where=free_counts > 0)
    lit = np.divide(lit_counts, free_counts, out=np.zeros_like(totals, dtype=float), where=free_counts > 0)
    edges = {axis: (np.r_[starts[2-i], solid.shape[2-i]] + origin[i]).tolist()
             for i, axis in enumerate("xyz")}
    return dict(shape_zyx=list(solid.shape), grid_shape_zyx=list(counts.shape), step=step, edges=edges,
                mean_response=mean.ravel().tolist(), lit_fraction=lit.ravel().tolist(),
                solid_fraction=(solid_counts / counts).ravel().tolist(),
                counts=dict(voxels=int(solid.size), solid=int(solid_counts.sum()),
                            free=int(free_counts.sum()), lit=int(lit_counts.sum()),
                            dark=int((free_counts-lit_counts).sum())),
                display_note="按保存体素分块显示：颜色为块内自由体素平均响应；混合块可能出现中间值。障碍物采用块内多数占据，细结构请对照原始切片。")


def strength_values(strengths, k):
    """Explicit viewer overrides, never inferred dataset truth or posterior inputs."""
    if strengths is None:
        return (1.,) * k
    if isinstance(strengths, str):
        strengths = strengths.split(',')
    values = tuple(float(v) for v in strengths)
    if len(values) != k or not all(np.isfinite(v) and 0 < v < 1 for v in values):
        raise ValueError("Provide exactly K finite viewer strengths, each strictly between 0 and 1")
    return values


class Store:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        if not (self.root / "manifest/physical.jsonl").is_file():
            raise ValueError(f"Missing {self.root / 'manifest/physical.jsonl'}; transfer the dataset root, not only JSON reports.")
        self.records = {}
        for record in read_jsonl(self.root / "manifest/physical.jsonl"):
            if record.get("status") == "accepted":
                self.records[int(record["slot"])] = record
        if not self.records:
            raise ValueError("No accepted scenes in manifest")
        self.lock = threading.RLock()
        self.current = None
        self.slot = None
        self.mesh = None
        self.window_cache = {}
        self.volume_cache = {}

    def catalog(self):
        rows = [dict(slot=slot, scene_id=row["scene_id"], k=int(row["k"]), family=row.get("family", "unknown"),
                     windows=len(row.get("windows", [])),
                     scene_available=scene_path(self.root, slot).is_file(),
                     labels_available=labels_path(self.root, slot).is_file())
                for slot, row in sorted(self.records.items())]
        timing = self.root / "TIMING_SUMMARY.json"
        return dict(root=str(self.root), scenes=rows, timing=json.loads(timing.read_text()) if timing.exists() else None)

    def scene(self, slot):
        if slot not in self.records:
            raise KeyError("Unknown scene slot")
        if self.slot != slot:
            self.current = SceneFile(scene_path(self.root, slot))
            self.slot = slot
            self.mesh = None
            self.window_cache.clear()
            self.volume_cache.clear()
        return self.current

    def scene_info(self, slot):
        with self.lock:
            scene = self.scene(slot)
            N = int(scene.meta["resolution"])
            if self.mesh is None:
                self.mesh = mesh_bodies(scene.P, scene.K, N)
            windows = [dict(window=int(row["window"]), origin=[int(row[c]) for c in ("x", "y", "z")],
                            L=int(row["L"]), informative=[bool(int(row["mask"]) >> j & 1) for j in range(scene.k)])
                       for row in scene.W]
            return dict(slot=slot, scene_id=scene.meta["scene_id"], family=scene.meta.get("family", "unknown"),
                        resolution=N, k=scene.k, sources=(scene.sources() * N).tolist(), windows=windows,
                        obstacles=self.mesh[0], warnings=self.mesh[1],
                        response_note="Stored source channels are binary. Sum view counts visible sources; no random intensity is inferred.")

    def window(self, slot, window, source, strengths=None):
        scene = self.scene(slot)
        if not 0 <= window < len(scene.W) or source not in range(-1, scene.k):
            raise ValueError("window/source index outside scene")
        weights = strength_values(strengths, scene.k)
        key = (window, source, weights)
        if key not in self.window_cache:
            solid = scene.crop(window, -1)
            response = np.zeros(solid.shape, np.float64)
            if source == -1:
                for j in range(scene.k):
                    response += weights[j] * scene.crop(window, j)
            else:
                response = weights[source] * scene.crop(window, source).astype(np.float64)
            response[solid] = 0
            self.window_cache = {key: (solid, response)}    # bounded to one window/channel
            self.volume_cache.clear()
        return self.window_cache[key]

    def slice(self, slot, window, source, axis, index, strengths=None):
        with self.lock:
            scene = self.scene(slot)
            solid, response = self.window(slot, window, source, strengths)
            L = solid.shape[0]
            if not 0 <= index < L:
                raise ValueError("slice index outside window")
            values = plane_zyx(response, axis, index).astype(np.float64)
            values[plane_zyx(solid, axis, index)] = -1
            axes = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
            col, row, fixed = axes[axis]
            origin = scene.origin(window)
            weights = strength_values(strengths, scene.k)
            return dict(axis=axis, index=index, L=L, values=values.tolist(),
                        vmax=sum(weights) if source == -1 else weights[source],
                        binary_channel=source >= 0, weighted=strengths is not None, strengths=list(weights),
                        labels=["XYZ"[col], "XYZ"[row]], origin=[int(origin[col]), int(origin[row])],
                        fixed_coordinate=float(origin[fixed] + index + .5))

    def volume(self, slot, window, source, max_side=48, strengths=None):
        with self.lock:
            scene = self.scene(slot)
            solid, response = self.window(slot, window, source, strengths)
            weights = strength_values(strengths, scene.k)
            key = (window, source, max_side, weights)
            if key not in self.volume_cache:
                display = response_volume(solid, response, scene.origin(window), max_side)
                display.update(origin=scene.origin(window).tolist(), L=int(solid.shape[0]),
                               resolution=int(scene.meta["resolution"]),
                               vmax=sum(weights) if source == -1 else weights[source],
                               binary_channel=source >= 0, weighted=strengths is not None, strengths=list(weights))
                self.volume_cache = {key: display}
            return self.volume_cache[key]

    def components(self, slot, window, index, strengths=None):
        """One common XY plane: each original V_j and its weighted contribution."""
        with self.lock:
            scene = self.scene(slot)
            if not 0 <= window < len(scene.W):
                raise ValueError("window index outside scene")
            L = int(scene.W[window]['L'])
            if not 0 <= index < L:
                raise ValueError("slice index outside window")
            weights = strength_values(strengths, scene.k)
            solid = scene.crop(window, -1)[index]
            total = np.zeros(solid.shape, dtype=np.float64)
            components = []
            for j, weight in enumerate(weights):
                mask = scene.crop(window, j)[index] & ~solid
                values = weight * mask.astype(np.float64)
                total += values
                values[solid] = -1
                raw = mask.astype(np.int8); raw[solid] = -1
                components.append(dict(source=j, strength=weight, values=values.tolist(), mask=raw.tolist()))
            total[solid] = -1
            return dict(axis='xy', index=index, L=L, strengths=list(weights), vmax=sum(weights),
                        weighted=strengths is not None, components=components, total=total.tolist())

    def posterior(self, slot, window, source, max_points=40000, mass=0.90):
        with self.lock:
            scene = self.scene(slot)
            if not 0 <= window < len(scene.W) or not 0 <= source < scene.k:
                raise ValueError("window/source index outside scene")
            informative = bool(int(scene.W[window]["mask"]) >> source & 1)
            if not informative:
                return dict(status="not_computed", note="该通道没有直接自由空间响应边界，数据协议未生成标签。")
            path = labels_path(self.root, slot)
            if not path.is_file():
                return dict(status="unavailable", note="缺少该场景的汇总标签；请拷贝 labels/scenes。不会用真源位置替代标签。")
            key = task_key(slot, window, source)
            with np.load(path, allow_pickle=False) as z:
                status = json.loads(z["status"].tobytes()).get(key, "unavailable")
                metas = json.loads(z["metas"].tobytes())
                idx = next((i for i, meta in enumerate(metas) if meta["key"] == key), None)
                if idx is None:
                    return dict(status=status, note="该通道没有可用的教师概率场。")
                meta = metas[idx]
                offsets = z["offsets"]
                a, b = int(offsets[idx]), int(offsets[idx + 1])
                display = posterior_display(z["cell"][a:b], z["lo"][a:b], int(scene.meta["resolution"]), max_points, mass)
            display.update(status=meta["status"], tv_bound=meta.get("tv_bound"), engine=meta.get("engine"),
                           wall_s=meta.get("wall"), certificate=meta.get("certificate"), source=source,
                           certified=meta["status"] in ("certified", "certified_stat"))
            return display


def make_handler(store, vendor=VENDOR):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlsplit(self.path)
            query = parse_qs(parsed.query)
            try:
                if parsed.path.startswith("/api/"):
                    def number(name):
                        return int(query[name][0])
                    if parsed.path == "/api/catalog":
                        value = store.catalog()
                    elif parsed.path == "/api/scene":
                        value = store.scene_info(number("slot"))
                    elif parsed.path == "/api/slice":
                        value = store.slice(number("slot"), number("window"), number("source"), query["axis"][0], number("index"),
                                            query.get("strengths", [None])[0])
                    elif parsed.path == "/api/posterior":
                        value = store.posterior(number("slot"), number("window"), number("source"),
                                                int(query.get("max_points", [40000])[0]),
                                                float(query.get("mass", [.90])[0]))
                    elif parsed.path == "/api/volume":
                        value = store.volume(number("slot"), number("window"), number("source"),
                                             int(query.get("max_side", [48])[0]), query.get("strengths", [None])[0])
                    elif parsed.path == "/api/components":
                        value = store.components(number("slot"), number("window"), number("index"),
                                                 query.get("strengths", [None])[0])
                    else:
                        self.send_error(404); return
                    self.respond(json.dumps(value, allow_nan=False).encode(), "application/json; charset=utf-8")
                    return
                files = {"/": WEB / "index.html", "/app.js": WEB / "app.js", "/style.css": WEB / "style.css",
                         "/response_settings.js": WEB / "response_settings.js",
                         "/vendor/three.module.js": vendor / "three.module.js",
                         "/vendor/OrbitControls.js": vendor / "OrbitControls.js"}
                file = files.get(parsed.path)
                if file is None:
                    self.send_error(404); return
                mime = "text/javascript" if file.suffix == ".js" else (mimetypes.guess_type(file.name)[0] or "application/octet-stream")
                self.respond(file.read_bytes(), mime)
            except (ValueError, KeyError, IndexError) as exc:
                self.respond(json.dumps(dict(error=str(exc))).encode(), "application/json", 400)
            except FileNotFoundError as exc:
                self.respond(json.dumps(dict(error=f"Missing data/asset: {exc.filename}")).encode(), "application/json", 404)
            except Exception as exc:
                self.log_error("%s", exc)
                self.respond(json.dumps(dict(error=str(exc))).encode(), "application/json", 500)

        def respond(self, body, content_type, status=200):
            compressed = "gzip" in self.headers.get("Accept-Encoding", "") and len(body) > 4096
            if compressed:
                body = gzip.compress(body, compresslevel=1)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PHASE4 / "data/rind3d_v3_benchmark_256")
    parser.add_argument("--port", type=int, default=8793)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    for name in ("three.module.js", "OrbitControls.js"):
        if not (VENDOR / name).is_file():
            parser.error(f"Missing offline viewer asset {VENDOR / name}; use the full local G2-02 checkout.")
    try:
        store = Store(args.root)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store))
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"RIND3D v3 | {len(store.records)} scenes | {store.root}\n{address}\nCtrl+C to stop", flush=True)
    if args.open:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
