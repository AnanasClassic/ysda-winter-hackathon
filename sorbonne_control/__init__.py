from pathlib import Path
import json
import subprocess
import sys


def _prepare_once():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "assets.json"
    if not manifest.is_file():
        raise RuntimeError("Install in the original checkout using pip install -e .")
    binaries = ("sorbonne_control/guard.so", "scene/artifacts/optics.so",
                "scene/artifacts/rgb.so", "scene/mix.so")
    if not all((root / p).is_file() for p in (*binaries, *json.loads(manifest.read_text()))):
        subprocess.run([sys.executable, str(root / "setup_winter.py")], check=True)


_prepare_once()
from .api import Action, API_VERSION
from .environment import Env
