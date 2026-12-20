"""One local, stationary reset/step/finish check per task, with four RGB-D streams."""
import argparse
import numpy as np
import sdk
from service.projects import CAMS
from sorbonne_control.api import OBSERVATION_FIELDS, validate_observation


def check(task, engine, training):
    cfg = sdk.specification()
    with sdk.make(task, engine=engine, views=CAMS, training=training, limit=8) as env:
        obs, info = env.reset(seed=7)
        nxt, _, ended, expired, _ = env.step(sdk.action(obs["q"], obs["gripper_width"]))
        if ended or expired:
            raise RuntimeError("Unexpected early termination")
        _, _, done, _, result = env.step({"finish": True})
        assert done and result["status"] == "finished"
    np.testing.assert_allclose(obs["q"], cfg["home"], atol=1e-8)
    np.testing.assert_allclose(obs["gripper_width"], .14, atol=1e-8)
    assert ("privileged" in info) == training
    for sample in (obs, nxt):
        assert set(sample) == {*OBSERVATION_FIELDS, "frames", "tick"}
        validate_observation({k: sample[k] for k in OBSERVATION_FIELDS}, CAMS)
        assert sorted(sample["frames"]) == sorted(CAMS)
    for name in CAMS:
        rgb, z = obs["images"][name], obs["depth"][name]
        assert rgb.dtype == np.uint8 and z.dtype == np.float32
        assert np.isfinite(z).all() and (z >= 0).all() and z.any()
        assert rgb.std() > 0 and rgb.shape[:2] == z.shape
        if training:
            mask = info["privileged"]["masks"][name]
            assert mask.dtype == np.uint16 and mask.shape == z.shape and mask.any()
        print(task, name, z.shape, f"{(z > 0).mean():.1%} valid depth")
    print("PASS", engine, task, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=("mujoco", "isaac"), default="mujoco")
    p.add_argument("--training", action="store_true")
    args = p.parse_args()
    for task in sdk.specification()["tasks"]:
        check(task, args.engine, args.training)
