"""Local training labels and unchanged Gym observations. No hardware or images required."""
from types import SimpleNamespace
import unittest

import numpy as np

import sdk
from sdk._masks import _render


class TrainingTests(unittest.TestCase):
    def test_local_only_and_detached(self):
        for task in ("tree", "snowmen", "ornaments"):
            with self.subTest(task=task):
                options = dict(engine="mujoco", quality="off", limit=1.5)
                with sdk.make(task, **options) as plain:
                    first, info = plain.reset(seed=7)
                    self.assertNotIn("privileged", info)
                    self.assertNotIn("privileged", first)
                    self.assertNotIn("privileged", plain.step({"finish": True})[-1])
                with sdk.make(task, training=True, **options) as env:
                    obs, info = env.reset(seed=7)
                    self.assertEqual(obs.keys(), first.keys())
                    np.testing.assert_array_equal(obs["q"], first["q"])
                    labels = info["privileged"]
                    self.assertEqual(labels["time"], obs["time"])
                    self.assertEqual(labels["task"]["name"], task)
                    self.assertEqual(labels["task"]["seed"], 7)
                    self.assertEqual(labels["object_ids"].keys(), labels["objects"].keys())
                    self.assertFalse(labels["masks"])
                    self.assertFalse(labels["poses_at_capture"])
                    self.assertIsNone(labels["capture_s"])
                    name = next(iter(labels["objects"]))
                    labels["objects"][name]["pose"][:] = np.nan
                    obs, _, _, _, info = env.step((obs["q"], obs["gripper_width"]))
                    self.assertEqual(obs.keys(), first.keys())
                    next_labels = info["privileged"]
                    self.assertEqual(next_labels["time"], obs["time"])
                    self.assertTrue(np.isfinite(next_labels["objects"][name]["pose"]).all())
                    self.assertIsInstance(next_labels["contacts"], list)
                    obs, _, end, truncated, info = env.step({"finish": True})
                    self.assertTrue(end or truncated)
                    self.assertEqual(info["privileged"]["time"], obs["time"])
                    self.assertNotIn("privileged", env.result)

    def test_camera_latency(self):
        from sdk.training import TrainingSimulation
        from sorbonne_control.control import DT

        owner = object.__new__(TrainingSimulation)
        owner.task, owner.log = "fixture", None
        owner.cameras = {"left": dict(K=np.eye(3), D=[])}
        owner.game = SimpleNamespace(mode="fixture", seed=1, terminal=False, reasons={})
        pose = np.eye(4)
        scene = SimpleNamespace(cfg=SimpleNamespace(cameras=["left"]), specs={"item": {}},
                                renderer=SimpleNamespace(responses={"left": SimpleNamespace(xy=np.empty(0))}),
                                truth=dict(objects={"item": dict(pose=pose)}, contacts=[]))
        e = SimpleNamespace(scene=scene, controller=SimpleNamespace(frames={}), tick=0,
                            camera_hz=5, capture_index=1, latest=(-25, None, {}))
        e.observe = lambda: dict(time=e.tick * DT, image_age=.2, q_image=np.zeros(6),
                                 images={"left": None},
                                 camera_info={"left":dict(T_base_camera=np.eye(4))})
        owner._state(e)
        first = owner._view(e).privileged
        self.assertAlmostEqual(first["capture_s"], -.2)
        e.tick, e.latest = 25, (0, None, {})
        pose[0, 3] = 0.1
        owner._state(e)
        second = owner._view(e).privileged
        self.assertEqual(second["objects"]["item"]["pose"][0, 3], 0.1)
        self.assertEqual(second["poses_at_capture"]["item"][0, 3], 0.0)
        self.assertEqual(first["objects"]["item"]["pose"][0, 3], 0.0)
        self.assertEqual(list(second["masks"]), ["left"])
        e.tick, e.capture_index, e.latest = 50, 2, (25, None, {})
        pose[0, 3] = 0.2
        owner._state(e)
        self.assertEqual(owner._view(e).privileged["poses_at_capture"]["item"][0, 3], 0.1)

    def test_frontmost_labels_and_occlusion(self):
        rig = dict(size=(9, 7), near=.1, K=np.eye(3))
        triangle = np.array([[0, 0, 1], [8, 0, 1], [0, 6, 1]], dtype=np.float32)
        far = ("", 1, triangle * 2)
        near = ("", 2, triangle)
        hidden = ("", 3, -triangle)
        blank = ("", 0, triangle * .5)
        for meshes in ([far, near, hidden], [near, far]):
            mask = _render(meshes, {}, np.eye(4), rig, None)
            self.assertEqual(mask.dtype, np.uint16)
            self.assertEqual(mask.shape, (7, 9))
            self.assertFalse(mask.flags.writeable)
            self.assertEqual(mask[1, 1], 2)
            self.assertEqual(mask[6, 8], 0)
        self.assertFalse(_render([near, blank], {}, np.eye(4), rig, None).any())

    def test_transform_distortion_and_clipping(self):
        rig = dict(size=(9, 7), near=.1, K=np.eye(3))
        triangle = np.array([[0, 0, -1], [4, 0, 1], [0, 4, 1]], dtype=np.float32)
        transform = np.eye(4)
        transform[:3, 3] = [.5, 1, 2]
        meshes = [("object", 9, triangle)]
        poses = {"object": transform}
        mask = _render(meshes, poses, transform, rig, None)
        self.assertTrue((mask == 9).any())
        self.assertTrue((mask == 0).any())
        warp = np.indices(mask.shape, dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
        flip = _render(meshes, poses, transform, rig, warp[:, ::-1].copy())
        np.testing.assert_array_equal(flip, mask[:, ::-1])


if __name__ == "__main__":
    unittest.main()
