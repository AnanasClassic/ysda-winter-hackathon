"""Connectivity check. Keep the requested pose and opening, then finish."""
import sdk


def run(env):
    obs, _ = env.reset()
    hold = sdk.action(obs["q"], obs["gripper_width"])
    for _ in range(5):
        obs, _, terminated, truncated, _ = env.step(hold)
        if terminated or truncated:
            return
    env.step({"finish": True})
