"""Build Orbit Studio's GitHub Release assets using Python's standard library."""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
MODELS_TAG = "v1.0.0"
MODELS_ASSET = "my_filter-models.zip"
MODEL_EXTENSIONS = {".pt", ".json", ".jsonl", ".log", ".md", ".txt", ".png"}
TAG = re.compile(r"v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def write_entry(archive, name, contents):
    # Fixed timestamps, mode and ordering give identical archives from identical inputs.
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, contents, compress_type=ZIP_DEFLATED, compresslevel=6)


def reference_inputs():
    paths = {ROOT / "data/beacon/bee1012_bcn_receipts_20261125.csv"}
    catalog = json.loads((ROOT / "config/tle_histories.json").read_bytes())
    for history in catalog["histories"]:
        tle = ROOT / history["path"]
        if tle.parent != ROOT / "data/tle" or tle.suffix != ".tle":
            raise ValueError(f"Unexpected TLE history path: {tle}")
        paths.update((tle, tle.with_suffix(".json")))
    return paths


def app_files():
    files = reference_inputs()
    for pattern in ("*.md", "*.cmd", "*.ps1", "requirements.txt", "config/*.json",
                    "stage2_web/*.py", "stage2_web/cluster/*.py", "stage2_web/*.md", "stage2_web/static/**/*",
                    "env_check/*.py", "checks/*.py", "scripts/*.py", "scripts/*.ps1", "scripts/*.md",
                    "scripts/*.cmd", "scripts/gracefo/*.py", "scripts/gracefo/tools/*.py",
                    "scripts/gracefo/config/analysis.json", "scripts/gracefo/filter_noise_GF*.json",
                    "orbit_update/**/*.py", "srcs/**/*.py",
                    "srcs/**/*.md", "srcs/**/*.jsonc", "srcs/**/*.json"):
        files.update(path for path in ROOT.glob(pattern) if path.is_file())
    required = {"requirements.txt", "stage2_web/__main__.py", "stage2_web/static/index.html",
                "orbit_update/__init__.py", "orbit_update/client.py", "orbit_update/launcher.py",
                "scripts/install_orbit.py", "config/tle_histories.json"}
    missing = required - {p.relative_to(ROOT).as_posix() for p in files}
    if missing:
        raise FileNotFoundError(f"Missing release files: {sorted(missing)}")
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def build_app(output, release):
    with ZipFile(output / "my_filter-release.zip", "w") as archive:
        for path in app_files():
            if path.resolve() != path:
                raise ValueError(f"Expected a regular project file: {path}")
            write_entry(archive, "my_filter/" + path.relative_to(ROOT).as_posix(), path.read_bytes())
        write_entry(archive, "my_filter/release.json", json_bytes(release))


def build_installer(output, repo, tag):
    files = {"__main__.py": ROOT / "scripts/install_orbit.py"}
    for module in ("__init__.py", "client.py", "launcher.py", "deployment.py"):
        files["orbit_update/" + module] = ROOT / "orbit_update" / module
    with ZipFile(output / "Install-OrbitStudio.pyz", "w") as archive:
        for name, path in sorted(files.items()):
            write_entry(archive, name, path.read_bytes())
        write_entry(archive, "bootstrap.json", json_bytes({"repository": repo, "tag": tag}))


def stage_source(checkout):
    """Overlay the initial source onto a clean clone without replacing existing content."""
    checkout = checkout.resolve(strict=True)
    if not (checkout / ".git").is_dir():
        raise ValueError("The source destination must be the root of the publication clone.")
    files = [*app_files(), ROOT / ".gitignore", ROOT / ".gitattributes",
             ROOT / "stage2_web/.gitignore", *ROOT.glob(".github/workflows/*.yml")]
    additions = []
    collisions = []
    for path in files:
        destination = checkout / path.relative_to(ROOT)
        if destination.resolve() != destination:
            raise ValueError(f"Unexpected linked destination: {destination}")
        if destination.is_file() and destination.read_bytes() == path.read_bytes():
            continue
        if destination.exists():
            collisions.append(path.relative_to(ROOT).as_posix())
        else:
            additions.append((path, destination))
    if collisions:
        raise ValueError(f"Existing remote files differ. Merge them first: {', '.join(collisions)}")
    for path, destination in additions:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)


def model_manifest():
    runs = ROOT / "runs"
    if not runs.is_dir():
        raise FileNotFoundError("The baseline requires a local runs/ directory or --models-from.")
    result = {}
    for path in runs.rglob("*"):
        if path.suffix.lower() in MODEL_EXTENSIONS and path.is_file():
            if path.resolve() != path:
                raise ValueError(f"Expected a regular model file: {path}")
            info = path.stat()
            result[path] = info.st_size, info.st_mtime_ns, info.st_ino
    return result


def read_local_models():
    # Capture the source before compression, including checkpoints of active jobs.
    for _ in range(5):
        try:
            manifest = model_manifest()
            files = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in manifest}
            if manifest == model_manifest():
                return files
        except (FileNotFoundError, PermissionError):
            if not (ROOT / "runs").is_dir():
                raise
    raise RuntimeError("Training files are changing. Retry, or specify a snapshot with --models-from.")


def read_archived_models(source):
    prefix = "my_filter/"
    files = {}
    with ZipFile(source) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or not entry.filename.startswith(prefix + "runs/"):
                continue
            name = entry.filename.removeprefix(prefix)
            if Path(name).suffix.lower() not in MODEL_EXTENSIONS:
                continue
            if (name in files or "\\" in name or ":" in name
                    or any(part in ("", ".", "..") for part in name.split("/"))):
                raise ValueError(f"Invalid snapshot entry: {name}")
            files[name] = archive.read(entry)
    return files


def build_models(output, source):
    files = read_archived_models(source) if source else read_local_models()
    if not any(name.endswith(".pt") for name in files):
        raise ValueError("The baseline must contain trained .pt checkpoints under runs/.")
    with ZipFile(output / MODELS_ASSET, "w") as archive:
        for name, contents in sorted(files.items()):
            write_entry(archive, name, contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, metavar="OWNER/REPO")
    parser.add_argument("--tag", required=True, metavar="v1.0.0")
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    parser.add_argument("--models", action="store_true", help="Build the initial model baseline")
    parser.add_argument("--models-from", type=Path, metavar="PORTABLE_ZIP",
                        help="Use this portable ZIP's runs snapshot as the initial model baseline")
    parser.add_argument("--stage-source", type=Path, metavar="CHECKOUT",
                        help="Stage initial source files in a clean clone, preserving existing files")
    args = parser.parse_args()
    if not TAG.fullmatch(args.tag) or not REPO.fullmatch(args.repo) or args.repo.split("/")[1] in {".", ".."}:
        parser.error("Use a stable vMAJOR.MINOR.PATCH tag and a GitHub OWNER/REPO.")
    if (args.models or args.models_from) and args.tag != MODELS_TAG:
        parser.error(f"The baseline belongs to {MODELS_TAG}.")

    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage_source:
        stage_source(args.stage_source)
    with tempfile.TemporaryDirectory(dir=args.output, prefix=".building-") as work:
        output = Path(work)
        release = {"repository": args.repo, "tag": args.tag, "models_tag": MODELS_TAG, "models_asset": MODELS_ASSET}
        build_app(output, release)
        build_installer(output, args.repo, args.tag)
        if args.models or args.models_from:
            build_models(output, args.models_from)
        assets = sorted(output.iterdir())
        for asset in assets:
            with ZipFile(asset) as archive:
                if archive.testzip() is not None:
                    raise RuntimeError(f"Archive failed verification: {asset.name}")
        for asset in assets:
            target = asset.replace(args.output / asset.name)
            print(f"{target.name} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
