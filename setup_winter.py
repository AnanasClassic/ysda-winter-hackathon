"""Verify the offline bundle, join the large files and compile local C++ helpers."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    os.chdir(ROOT)
    for line in Path("checksums.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name.startswith(("examples/", "docs/")) or name.endswith(".md"):
            continue
        if digest(Path(name)) != expected:
            raise SystemExit(f"Changed release file: {name}")
    for name, entry in json.loads(Path("assets.json").read_text()).items():
        target = Path(name)
        if target.is_file() and digest(target) == entry["sha256"]:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            assembled = Path(temp) / "joined"
            with assembled.open("wb") as stream:
                for piece in entry["pieces"]:
                    stream.write((Path("assets") / piece).read_bytes())
            if digest(assembled) != entry["sha256"]:
                raise SystemExit(f"Corrupt asset: {name}")
            assembled.replace(target)

    import importlib.util
    mujoco_dir = Path(importlib.util.find_spec("mujoco").origin).parent
    darwin = sys.platform == "darwin"
    binary = next(mujoco_dir.glob("libmujoco.*.dylib" if darwin else "libmujoco.so.*"))
    base = [os.getenv("CXX", "c++"), "-std=c++17", "-O3", "-fPIC",
            "-dynamiclib" if darwin else "-shared"]
    for source, output in (
        ("sorbonne_control/guard.cpp", "sorbonne_control/guard.so"),
        ("scene/sorbonne/optics.cpp", "scene/artifacts/optics.so"),
        ("scene/artifacts/rgb.cpp", "scene/artifacts/rgb.so"),
        ("mix.cc", "scene/mix.so"),
    ):
        extra = (["-I" + str(mujoco_dir / "include"), str(binary), "-Wl,-rpath," + str(mujoco_dir)]
                 if source.endswith("guard.cpp") else ([] if darwin else ["-fopenmp"]))
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            dll = Path(temp) / Path(output).name
            subprocess.run([*base, source, *extra, "-o", str(dll)], check=True)
            dll.replace(output)
    print("Winter ready", json.loads(Path("upstream.json").read_text())["commit"][:12])


if __name__ == "__main__":
    prepare()
