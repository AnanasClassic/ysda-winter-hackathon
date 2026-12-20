"""Verify the shipped Winter sources and exercise the public API without a GPU."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

import sdk
from sorbonne import festive, model, winter
from sorbonne_control import api
from sorbonne_control.control import DT, HOME, PROFILE
from sorbonne_control.environment import HZ
from sorbonne_control.gifts import TREE_SCORE_RADIUS


ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_upstream(self):
        manifest = json.loads((ROOT / "upstream.json").read_text())
        self.assertEqual(manifest["commit"], "52e8c36aadd9d3cad14eb2ce655d9b578e40f34a")
        files = manifest["files"]
        required = {
            "sdk/spec.json", "sdk/gymnasium_env.py", "runtime/episode.py",
            "rig/__init__.py", "scenarios/__init__.py", "service/projects.py",
            "scene/sorbonne/model.py", "scene/sorbonne/envelope.py",
            "scene/sorbonne/mj.py", "scene/sorbonne/physx.py",
            "sorbonne_control/api.py", "sorbonne_control/control.py",
            "sorbonne_control/environment.py", "sorbonne_control/guard.cpp",
            "sorbonne_control/scene.py", "sorbonne_control/tasks.py",
            "sorbonne_control/scoring.py", "sorbonne_control/gifts.py",
            "sorbonne_control/layout.py", "sorbonne_control/winter.py",
            "sorbonne_control/winter_layout.py",
        }
        self.assertFalse(required - files.keys(), "Missing hashes: " + str(required - files.keys()))
        for name, expected in files.items():
            with self.subTest(path=name):
                path = (ROOT / name).resolve()
                self.assertTrue(path.is_relative_to(ROOT))
                with path.open("rb") as stream:
                    self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), expected)

    def test_public_spec(self):
        spec = sdk.specification()
        self.assertEqual(api.API_VERSION, "winter-control-v1")
        self.assertEqual(api.CAMERA_NAMES, ("wrist", "shoulder_down", "left", "right"))
        self.assertEqual(set(spec["cameras"]), set(api.CAMERA_NAMES))
        self.assertEqual(spec["tasks"], ["tree", "ornaments", "snowmen"])
        self.assertEqual(spec["clock"], dict(controller_hz=HZ, physics_hz=500,
                                              observation_hz=5, deadline_s=.25, limit_s=420))
        self.assertEqual(HZ * DT, 1)
        self.assertEqual(spec["motion"], asdict(PROFILE))
        self.assertEqual(tuple(spec["joints"]), tuple(model.JOINTS))
        np.testing.assert_array_equal(spec["home"], HOME[:6])
        self.assertEqual(winter.DIAMETERS, (50, 55, 60, 65, 70, 75, 80))
        self.assertEqual(spec["variable"]["ornament_diameter_m"], [.05, .08])
        self.assertEqual(spec["variable"]["ornament_step_m"], .005)
        rules = spec["rules"]
        self.assertEqual(rules["gift_radius_m"], TREE_SCORE_RADIUS)
        self.assertEqual(rules["gift_height_m"], [0, festive.CLEARANCE])
        self.assertEqual(rules["star_tilt_deg"], winter.STAR_MAX_TILT_DEG)
        self.assertEqual(rules["snow_pin_test_depth_m"], winter.BORE_DEPTH_MM / 1000)
        lo, hi = spec["gripper"]["opening_m"]
        for width in (lo, hi):
            command = api.action(sdk.action(spec["home"], width))
            self.assertEqual(command.gripper_width, width)
            np.testing.assert_array_equal(command.q_target, spec["home"])
        for width in (lo - .001, hi + .001):
            with self.assertRaises(ValueError):
                api.action(sdk.action(spec["home"], width))

    def test_make_rejects_overrides(self):
        for key in ("policy_hz", "camera_hz", "asynchronous_camera", "command_delay", "camera_delay"):
            with self.subTest(key=key), self.assertRaises(TypeError):
                sdk.make(engine="mujoco", **{key: 1})
        with self.assertRaises(TypeError):
            sdk.make(engine="mujoco", training="false")

    def test_policy_clock(self):
        from sorbonne_control.environment import next_policy_tick, next_policy_time
        clock = sdk.specification()["clock"]
        self.assertEqual(clock["observation_hz"], 5)
        epoch = 1234567.0
        for slot in range(5 * clock["limit_s"]):
            t = epoch + slot / 5
            tick = slot * 25
            self.assertEqual(next_policy_tick(tick), tick + 25)
            self.assertEqual(next_policy_tick(tick + 24), tick + 25)
            self.assertEqual(next_policy_time(epoch, t), epoch + (slot + 1) / 5)
            self.assertEqual(next_policy_time(epoch, t + .24), epoch + (slot + 2) / 5)

    def test_mujoco_without_cameras(self):
        spec = sdk.specification()
        clock = spec["clock"]
        with sdk.make("tree", engine="mujoco", quality="off", limit=2) as env:
            start, initial = env.reset(seed=7)
            step, reward, ended, truncated, info = env.step(sdk.action(start["q"], start["gripper_width"]))
            last, score, finished, timeout, report = env.step({"finish": True})
            self.assertEqual(env.env.scene.cfg.physics_hz, clock["physics_hz"])
            self.assertEqual(env.env.policy_hz, clock["observation_hz"])
            self.assertEqual(env.env.camera_hz, clock["observation_hz"])
            self.assertEqual(score, env.result["score"])
        self.assertEqual(initial, {"task": "tree"})
        self.assertEqual((start["tick"], start["time"]), (0, 0))
        np.testing.assert_array_equal(start["q"], spec["home"])
        np.testing.assert_array_equal(start["dq"], np.zeros(6))
        self.assertAlmostEqual(start["gripper_width"], spec["gripper"]["opening_m"][1])
        self.assertEqual((reward, ended, truncated), (0, False, False))
        self.assertGreater(step["tick"], 0)
        self.assertEqual(step["tick"] % (HZ // clock["observation_hz"]), 0)
        self.assertTrue(finished or timeout)
        self.assertEqual(score, report["score"])
        for obs in (start, step, last):
            self.assertIs(type(obs), dict)
            self.assertEqual(set(obs), set(api.OBSERVATION_FIELDS) | {"tick", "frames"})
            api.validate_observation({key: obs[key] for key in api.OBSERVATION_FIELDS}, cameras=())
            self.assertEqual(obs["time"], obs["tick"] * DT)
            for key in ("images", "depth", "camera_info", "frames"):
                self.assertEqual(obs[key], {})
            for key in ("image", "q_image", "image_age"):
                self.assertIsNone(obs[key])
        labels = {"privileged", "object_ids", "objects", "contacts", "masks", "poses_at_capture"}
        for data in (initial, info, report, env.result):
            self.assertFalse(labels.intersection(data))


if __name__ == "__main__":
    unittest.main()
