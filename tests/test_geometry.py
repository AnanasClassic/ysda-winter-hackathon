"""Numerical checks using generated input, without scenes or hardware."""
import unittest

import cv2
import numpy as np

from sdk.geometry import ik, point_cloud
from sorbonne.envelope import HIGH, LOW
from sorbonne.model import Q0, RIG, fk


class GeometryTests(unittest.TestCase):
    def test_ik_round_trip(self):
        for scale in (0., -.08, .08):
            tcp = fk(Q0 + scale, 0)["tcp"][0]
            q = ik(position=tcp[:3, 3], rotation=tcp[:3, :3], q_init=Q0)
            self.assertTrue(((q >= LOW) & (q <= HIGH)).all())
            np.testing.assert_allclose(fk(q, 0)["tcp"][0], tcp, atol=1e-5)

    def test_ik_errors(self):
        for xyz, rot, seed in [([0, 0, 0], -np.eye(3), Q0), ([0, 0, 0], np.eye(3), HIGH + 1),
                               ([np.nan, 0, 0], np.eye(3), Q0), ([20, 20, 20], np.eye(3), Q0)]:
            with self.assertRaises(ValueError):
                ik(xyz, rot, seed)

    @staticmethod
    def observation():
        color = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
        depth = np.array([[1, 0, np.nan], [0, 2, np.inf], [2, -1, 0]], dtype=np.float32)
        depth.flags.writeable = color.flags.writeable = False
        info = dict(K=[[2, 0, 1], [0, 2, 1], [0, 0, 1]], D=[0]*5, depth_aligned_to_rgb=True,
                    T_base_camera=[[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
        return dict(camera_info={"wrist": info}, depth={"wrist": depth}, images={"wrist": color})

    def test_depth_projection_and_color(self):
        obs = self.observation()
        xyz, rgb = point_cloud(obs, with_rgb=True)
        self.assertEqual(xyz.dtype, np.float32)
        np.testing.assert_allclose(xyz, [[1.5, 1.5, 4], [1, 2, 5], [0, 1, 5]])
        np.testing.assert_array_equal(rgb, obs["images"]["wrist"].reshape(-1, 3)[[0, 4, 6]])
        obs["camera_info"]["wrist"]["T_base_camera"][0][3] += 1
        np.testing.assert_allclose(point_cloud(obs, stride=2), xyz[[0, 2]] + [1, 0, 0])

    def test_empty_depth_and_bad_inputs(self):
        obs = self.observation()
        obs["depth"]["wrist"] = np.zeros((3, 3), dtype=np.float32)
        self.assertEqual(point_cloud(obs).shape, (0, 3))
        with self.assertRaises(ValueError):
            point_cloud(obs, stride=0)
        with self.assertRaises(ValueError):
            point_cloud(obs, camera="missing")
        obs["depth"]["wrist"] = np.ones((3, 3), dtype=np.uint16)
        with self.assertRaises(ValueError):
            point_cloud(obs)

    def test_distorted_reprojection(self):
        for camera in ("wrist", "left", "right", "shoulder_down"):
            info = RIG[camera]
            w, h = info["size"]
            obs = dict(images={camera: np.zeros((h, w, 3), np.uint8)},
                       depth={camera: np.ones((h, w), np.float32)},
                       camera_info={camera: dict(info, T_base_camera=np.eye(4), depth_aligned_to_rgb=True)})
            xyz = point_cloud(obs, camera, stride=128)
            uv, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3),
                                      np.asarray(info["K"]), np.asarray(info["D"], float))
            y, x = np.mgrid[0:h:128, 0:w:128]
            np.testing.assert_allclose(uv[:, 0], np.c_[x.ravel(), y.ravel()], atol=.01)


if __name__ == "__main__":
    unittest.main()
