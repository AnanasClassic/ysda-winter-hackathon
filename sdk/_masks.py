"""Lazy local training labels using the shared visual meshes and camera model."""
from collections.abc import Mapping
from functools import cached_property, lru_cache
from pathlib import Path
import ctypes
import subprocess
import sys
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _rasterizer():
    # Build outside the package, which can live in a read-only installation.
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory(prefix="winter-labels-") as directory:
        lib = Path(directory) / "labels.so"
        link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", link, str(source),
                        "-o", str(lib)], check=True)
        draw = ctypes.CDLL(str(lib)).draw_labels
    draw.restype = None
    ptr = np.ctypeslib.ndpointer
    draw.argtypes = [
        ptr(np.float32, ndim=2, flags="C_CONTIGUOUS"), ctypes.c_size_t,
        ptr(np.float64, shape=(3, 4), flags="C_CONTIGUOUS"), ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint16,
        ptr(np.float32, ndim=2, flags="C_CONTIGUOUS"),
        ptr(np.uint16, ndim=2, flags="C_CONTIGUOUS"),
    ]
    return draw


def _render(meshes, poses, T_base_camera, rig, warp):
    """Render nearest opaque triangles, then apply the sensor's lens map."""
    w, h = rig["size"]
    ids = np.zeros((h, w), np.uint16)
    z = np.zeros((h, w), np.float32)
    projection = np.asarray(rig["K"]) @ np.linalg.inv(T_base_camera)[:3]
    draw = _rasterizer()
    for owner, label, vertices in meshes:
        transform = projection @ poses[owner] if owner else projection
        if vertices.shape[1] != 3 or len(vertices) % 3:
            raise ValueError("Expected triangle soup")
        draw(vertices, len(vertices) // 3, np.ascontiguousarray(transform, np.float64),
             rig.get("near", .012), w, h, label, z, ids)
    if warp is not None:
        import cv2
        ids = cv2.remap(ids, warp, None, cv2.INTER_NEAREST)
    ids.flags.writeable = False
    return ids


class Geometry:
    """One mesh cache per local episode, independent of the physics engine."""

    def __init__(self, cfg, specs, renderer):
        self.cfg = cfg
        self.specs = specs
        self.ids = {key: i for i, key in enumerate(sorted(specs), 1)}
        # Match the RGB pipeline's edge clipping and inverse lens distortion.
        # Keep labels usable after close without retaining the live renderer.
        self.warps = {}
        for key in cfg.cameras:
            xy = renderer.responses[key].xy
            self.warps[key] = xy.copy() if xy.size else None

    @cached_property
    def meshes(self):
        from sorbonne.visual import records
        meshes = []
        for record in records(self.cfg, self.specs):
            # Thin transparent panels should not obscure the entire scene.
            if record["material"] in ("Clear_PMMA___inner_sheet", "Acrylic_guards"):
                continue
            owner = record["owner"]
            vertices = np.ascontiguousarray(record["data"][:, :3], np.float32)
            if not np.isfinite(vertices).all():
                raise ValueError("Non-finite visual geometry")
            meshes.append((owner, self.ids.get(owner, 0), vertices))
        return meshes


class InstanceMasks(Mapping):
    """Expose just the requested views. Each mask refers to its RGB exposure."""

    def __init__(self, geometry, transforms, camera_info):
        self._geometry = geometry
        self._poses = transforms
        self._cameras = {key: np.array(info["T_base_camera"], dtype=float)
                         for key, info in camera_info.items()}
        self._images = {}

    def __len__(self):
        return len(self._cameras)

    def __iter__(self):
        return iter(self._cameras)

    def __getitem__(self, key):
        if key not in self._images:
            transform = self._cameras[key]
            from sorbonne.model import RIG
            self._images[key] = _render(self._geometry.meshes, self._poses,
                                        transform, RIG[key], self._geometry.warps[key])
        return self._images[key]
