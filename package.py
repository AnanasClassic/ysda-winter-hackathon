"""Build or validate a team ZIP locally, without running team code."""
import argparse
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile

from service.projects import CAMS, LIMIT, project_bytes, sha, validate

BASE = Path(__file__).resolve().parent
DEFAULT = BASE / "examples" / "gym"
TASKS = ("tree", "ornaments", "snowmen")


def make_zip(folder, task, team):
    if task not in TASKS:
        raise ValueError("Choose a competition task")
    if folder.is_symlink() or not folder.is_dir() or not (folder / "agent.py").is_file():
        raise ValueError("Provide a separate directory containing agent.py")
    folder = folder.resolve()
    if BASE.is_relative_to(folder):
        raise ValueError("Place your project in a separate directory")
    total = 0
    files = []
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder)
        if any(s.startswith(".") or s == "__pycache__" for s in name.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Remove project symlink: {name}")
        if path.is_dir() or path.suffix == ".pyc":
            continue
        if not path.is_file() or path.suffix.lower() in {".zip", ".key", ".pem"}:
            raise ValueError(f"Unexpected file: {name}")
        if name.as_posix() in ("winter.json", "winter_geometry.py"):
            raise ValueError(f"Reserved project filename: {name}")
        total += path.stat().st_size
        if total > 2 * LIMIT or len(files) >= 1498:
            raise ValueError("Project too large")
        files.append(name)
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        for name in files:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / name, stage / name)
        shutil.copyfile(BASE / "sdk" / "geometry.py", stage / "winter_geometry.py")
        return project_bytes(stage, task, team, "agent.py:run", "gym", CAMS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--team")
    parser.add_argument("--output", type=Path, default=Path("solution.zip"))
    parser.add_argument("--check", type=Path, metavar="ZIP")
    args = parser.parse_args()
    try:
        if args.check:
            path = args.check
            if path.stat().st_size > LIMIT:
                raise ValueError("128 MiB compressed limit")
            blob = path.read_bytes()
            meta = validate(blob)
            if meta["task"] not in TASKS:
                raise ValueError("Not a competition task")
        else:
            if not args.task or not args.team:
                parser.error("--task and --team are required")
            path = args.output
            if path.resolve().is_relative_to(args.project.resolve()):
                parser.error("Choose an output outside the project")
            blob = make_zip(args.project, args.task, args.team)
            meta = validate(blob)
            with path.open("xb") as f:
                f.write(blob)
    except FileExistsError:
        parser.error("Output exists. Choose a new name with --output")
    except (ValueError, KeyError, TypeError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    print(path, meta["team"], meta["task"], meta["entry"], len(blob), "bytes")
    print("SHA256", sha(blob))
    print(*meta["files"], sep="\n")


if __name__ == "__main__":
    main()
