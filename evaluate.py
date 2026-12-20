"""Run a trusted local project in one simulator episode."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import sdk
from package import DEFAULT, TASKS
from service.projects import CAMS


class Episode:
    """Expose the same one-reset Gym entry point as the submission worker."""
    def __init__(self, simulation, seed):
        self.simulation, self.seed = simulation, seed
        self.started = self.done = False

    def reset(self, *, seed=None, options=None):
        if self.started or seed is not None or options:
            raise RuntimeError("One organizer-supplied episode")
        self.started = True
        self.obs, info = self.simulation.reset(seed=self.seed)
        return self.obs, info

    def step(self, action):
        if not self.started or self.done:
            raise RuntimeError("No active episode")
        obs, reward, term, trunc, info = self.simulation.step(action)
        self.obs = obs
        self.done = term or trunc
        fields = ("accepted", "reason", "latency", "motion_blocked", "status", "score", "maximum")
        return obs, reward, term, trunc, {k: info[k] for k in fields if k in info}

    def render(self):
        return self.obs["image"]

    def close(self):
        self.done = True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--engine", choices=("mujoco", "isaac"), default="mujoco")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--project", type=Path, default=DEFAULT)
    p.add_argument("--limit", type=float, default=420)
    p.add_argument("--no-cameras", action="store_true")
    args = p.parse_args()
    project = args.project.resolve()
    sys.path.insert(0, str(project))
    run = runpy.run_path(str(project / "agent.py"))["run"]
    with sdk.make(args.task, engine=args.engine, limit=args.limit,
                  views=[] if args.no_cameras else CAMS) as sim:
        episode = Episode(sim, args.seed)
        run(episode)
        if not episode.started:
            p.error("run(env) must call env.reset()")
    print(json.dumps(sim.result, default=lambda x: x.tolist(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
