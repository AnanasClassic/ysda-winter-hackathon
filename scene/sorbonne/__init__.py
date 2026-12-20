import os, sys
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")
from .model import Config, block, sphere, at_table, table_pose, qualities, CAMERAS, JOINTS, Q0, mat
from .workspace import workspace, inside_limits, WALL_HEIGHT
