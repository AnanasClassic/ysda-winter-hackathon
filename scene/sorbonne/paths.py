from pathlib import Path
import json, os

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def write(p, x):
    Path(p).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False))


SRC = ROOT / "source"
USD = SRC / "Isaac"
ART = ROOT / "artifacts"
APP = (
    Path(
        os.environ.get(
            "SORBONNE_ISAAC_PYTHON", Path.home() / ".local/opt/isaac-sim-6.2.0/app/python.sh"
        )
    )
    .expanduser()
    .resolve()
)
BLENDER = (
    Path(os.environ.get("SORBONNE_BLENDER", ROOT / "cache/blender-4.5.3-linux-x64/blender"))
    .expanduser()
    .resolve()
)
RESULT = ROOT / "results"
