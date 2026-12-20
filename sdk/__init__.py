"""Public Winter interface. The organizer, never a project, chooses the backend."""
import json
from pathlib import Path
import numpy as np
from sorbonne_control.api import Action
from .geometry import ik, point_cloud


def make(task='snowmen', **kwargs):
    """Create the synchronous local simulator with the fixed contest clock."""
    forbidden = {"policy_hz", "camera_hz", "command_delay", "camera_delay",
                 "asynchronous_camera"}
    supplied = forbidden.intersection(kwargs)
    if supplied:
        raise TypeError("timing controls are organizer-owned: " + ", ".join(sorted(supplied)))
    training = kwargs.pop("training", False)
    if type(training) is not bool:
        raise TypeError("training must be bool")
    engine = kwargs.get("engine", "isaac")
    if task not in ("tree", "ornaments", "snowmen"):
        raise ValueError("Unknown competition task")
    if engine not in ("mujoco", "isaac"):
        raise ValueError("Local simulation requires mujoco or isaac")
    if engine == "mujoco":
        kwargs.setdefault("quality", "mj")
    modes = ("mj", "mj-low", "off") if engine == "mujoco" else ("rtx-speed", "off")
    if kwargs.get("quality", modes[0]) not in modes:
        raise ValueError(f"Supported camera modes for {engine}: {modes}")
    if training:
        from .training import TrainingSimulation as Simulation
    else:
        from runtime.episode import Simulation
    kwargs["policy_hz"] = kwargs["camera_hz"] = 5
    return Simulation(task, **kwargs)


def action(q_target, gripper_width):
    return Action(np.asarray(q_target, dtype=float), float(gripper_width))


def specification():
    """Public SI units. No object poses, counts, seed or judge state."""
    from sorbonne.model import RIG, Q0, table_pose, JOINTS
    from sorbonne.envelope import LOW,HIGH
    from sorbonne_control.control import PROFILE
    from dataclasses import asdict
    doc=json.loads(Path(__file__).with_name('spec.json').read_text())
    return dict(doc,home=Q0.copy(),low=LOW.copy(),high=HIGH.copy(),joints=JOINTS,
                T_base_table=table_pose().copy(),motion=asdict(PROFILE),
                cameras={k:{f:v[f] for f in ('size','K','D','parent','T_parent_optical')} for k,v in RIG.items()})


def snow_mesh(name):
    """Local CAD vertices in metres and triangle indices."""
    from sorbonne.paths import ROOT
    if name not in ('base','scarf','hat','pompom','earmuffs'):raise ValueError(name)
    with np.load(ROOT/'winter'/(name+'.npz'),allow_pickle=False) as data:
        return data['v'].astype(float),data['f']
