"""Privileged labels only for opt-in local simulations, never the project worker."""
from copy import deepcopy

from runtime.episode import Simulation
from sorbonne_control.control import DT
from sorbonne_control.environment import due

from ._masks import Geometry, InstanceMasks


class _Frame(dict):
    # The envelope travels with a single published observation, including the
    # final observation. Its attachment is absent from dict items and archives.
    __slots__ = ("privileged",)


class TrainingSimulation(Simulation):
    """Reuse the original simulation clock, scoring, action and observation paths."""

    def _state(self, e):
        super()._state(e)
        if e.tick == 0:
            self._geometry = Geometry(deepcopy(e.scene.cfg), deepcopy(e.scene.specs), e.scene.renderer)
            self._exposures = {}
        # The owner calls on_tick immediately before _camera. A slow camera may
        # skip an exposure, so keep frames indexed by tick, never by arrival.
        if not e.scene.cfg.cameras or (e.tick and e.tick < due(e.capture_index, e.camera_hz)):
            return
        if e.latest:
            for tick in list(self._exposures):
                if tick < e.latest[0]:
                    del self._exposures[tick]
        poses = {name: state["pose"].copy() for name, state in e.scene.truth["objects"].items()}
        links = {name: pose.copy() for name, pose in e.controller.frames.items()}
        self._exposures[e.tick] = (poses, links)

    def _view(self, e):
        frame = _Frame(super()._view(e))
        truth = e.scene.truth
        stamp = None
        poses, links = {}, {}
        if e.latest:
            stamp = e.latest[0]
            # Pre-roll exposures share the static reset scene.
            poses, links = self._exposures[max(0, stamp)]
        game = self.game
        frame.privileged = {
            "time": frame["time"],
            "objects": deepcopy(truth["objects"]),
            "contacts": deepcopy(truth["contacts"]),
            "task": {
                "name": self.task,
                "mode": game.mode,
                "seed": game.seed,
                "terminal": bool(game.terminal),
                "active": tuple(sorted(getattr(game, "active", {}))),
                "reasons": {k: sorted(v) for k, v in game.reasons.items()},
            },
            "capture_s": None if stamp is None else stamp * DT,
            "poses_at_capture": deepcopy(poses),
            "object_ids": self._geometry.ids.copy(),
            "masks": InstanceMasks(self._geometry, {**links, **poses}, frame["camera_info"]),
        }
        return frame

    def _read(self):
        # The terminal view can replace the last regular one while it is copied.
        # Pair the labels with exactly the observation read by the base class.
        while True:
            frame = self.obs
            obs = super()._read()
            if frame is self.obs:
                return obs, frame.privileged

    def reset(self, *, seed=None, options=None):
        (obs, labels), info = super().reset(seed=seed, options=options)
        return obs, dict(info, privileged=labels)

    def step(self, action):
        (obs, labels), reward, terminal, truncated, info = super().step(action)
        return obs, reward, terminal, truncated, dict(info, privileged=labels)
