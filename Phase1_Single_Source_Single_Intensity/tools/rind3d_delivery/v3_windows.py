"""Read native v3 labels and combine their scene's source masks using fixed positive strengths."""
import json
from pathlib import Path

import numpy as np

from fields import check_certificate, normalized, strengths

STRENGTH_SEED = 11


class WindowScene:
    """Load one scene once for repeated window queries. Source IDs are original scene indices."""

    def __init__(self, root, slot):
        from rind3d_100k.storage import SceneFile, labels_path, scene_path
        root = Path(root)
        self.scene = SceneFile(scene_path(root, slot))
        self.slot = int(slot)
        if int(self.scene.meta["slot"]) != self.slot:
            raise ValueError("scene slot mismatch")
        self.strengths = strengths(STRENGTH_SEED, self.slot, self.scene.k)
        with np.load(labels_path(root, slot), allow_pickle=False) as labels:
            self.cells, self.volumes, self.offsets = labels["cell"], labels["lo"], labels["offsets"]
            self.status = json.loads(labels["status"].tobytes())
            metas = json.loads(labels["metas"].tobytes())
            self.by_key = {meta["key"]: (i, meta) for i, meta in enumerate(metas)}

    def window(self, w):
        from rind3d_100k.storage import task_key
        sc = self.scene
        if not 0 <= w < len(sc.W):
            raise IndexError(w)
        flags = int(sc.W[w]["mask"])
        if not 0 < flags < 1 << sc.k:
            raise ValueError(f"invalid v3 interface mask at {self.slot}/{w}")
        solid = sc.crop(w, -1)
        masks = np.stack([sc.crop(w, j) for j in range(sc.k)])
        masks[:, solid] = False
        responding = np.flatnonzero(masks.any(axis=(1, 2, 3)))
        ids = [j for j in range(sc.k) if flags & (1 << j)]
        if not np.isin(ids, responding).all():
            raise ValueError("interface flag on an invisible source")
        a, masks = self.strengths[responding], masks[responding]
        parts = masks * a[:, None, None, None]
        fields = {}
        for j in ids:
            key = task_key(self.slot, w, j)
            i, meta = self.by_key[key]
            check_certificate(meta, key)
            if self.status[key] != meta["status"]:
                raise ValueError(f"inconsistent label status {key}")
            start, end = self.offsets[i:i+2]
            fields[j] = normalized(self.cells[start:end], self.volumes[start:end])
        return dict(scene_id=sc.meta["scene_id"], window=w, origin_xyz=sc.origin(w),
                    solid=solid, source_ids=responding, strengths=a, visibility=masks,
                    source_xyz=sc.sources()[responding], source_response=parts, response=parts.sum(axis=0),
                    label_source_ids=np.asarray(ids, dtype=np.int64), source_fields=fields)


def read_window(root, slot, window):
    return WindowScene(root, slot).window(window)
