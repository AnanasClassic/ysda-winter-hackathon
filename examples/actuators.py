"""Local MuJoCo only. Inspect a single joint and the gripper at HOME without objects in hand."""
import sdk


def main():
    with sdk.make("tree", engine="mujoco", quality="off", limit=8) as env:
        obs, _ = env.reset(seed=7)
        home = obs["q"].copy()
        for offset, width in ((0.04, 0.14), (0., 0.14), (0., 0.), (0., 0.14)):
            q = home.copy()
            q[-1] += offset
            for _ in range(6):
                obs, _, terminal, timeout, info = env.step(sdk.action(q, width))
                print(f"t={obs['time']:.2f} s   J6={obs['q'][-1]:.4f} rad   jaw={obs['gripper_width']:.4f} m")
                if terminal or timeout:
                    return
                if obs["motion_blocked"]:
                    print("Blocked", info.get("reason", ""))
                    return
        env.step({"finish": True})


if __name__ == "__main__":
    main()
