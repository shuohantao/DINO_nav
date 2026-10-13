"""Download and extract Habitat's public Matterport3D example, without credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile


URL = "https://dl.fbaipublicfiles.com/habitat/mp3d/mp3d_example_v1.1.zip"
# SHA-256 of the official v1.1 archive used for the checked-in benchmark config.
SHA256 = "5a628b32c7c9f0bb84d46c76130c9f01fabf471a8dc28cb6d2089f87a9aacf2c"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "mp3d_example"
REQUIRED_FILES = (
    "17DRP5sb8fy/17DRP5sb8fy.glb",
    "17DRP5sb8fy/17DRP5sb8fy.navmesh",
    "17DRP5sb8fy/17DRP5sb8fy.house",
    "17DRP5sb8fy/17DRP5sb8fy_semantic.ply",
    "mp3d.scene_dataset_config.json",
    "MP_TOS.pdf",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_scene(output=DEFAULT_OUTPUT, archive=None):
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = Path(archive).expanduser().resolve() if archive else root / "mp3d_example_v1.1.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix(archive.suffix + ".part")
        print(f"Downloading 67.8 MB from {URL}", flush=True)
        with urllib.request.urlopen(URL, timeout=60) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if sha256(temporary) != SHA256:
            raise ValueError(f"Archive checksum mismatch: {temporary}")
        temporary.replace(archive)
    if sha256(archive) != SHA256:
        raise ValueError(f"Archive checksum mismatch: {archive}. Remove it and retry.")
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            target = (root / entry.filename).resolve()
            if target != root and root not in target.parents:
                raise ValueError("Archive path outside destination")
        # The archive contains its Habitat dataset config, orientation, navmesh,
        # room annotations, textures, and Matterport terms; no manual edits needed.
        zipped.extractall(root)
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if missing:
        raise RuntimeError(f"Incomplete scene archive: {missing}")
    (root / "source.json").write_text(json.dumps({
        "url": URL, "sha256": SHA256,
        "description": "Official Habitat Matterport3D example scene, v1.1",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Scene ready: {root}", flush=True)
    print(f"Dataset terms: {root / 'MP_TOS.pdf'}", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Destination (default: repository data/mp3d_example)")
    parser.add_argument("--archive", type=Path,
                        help="Reuse a local v1.1 ZIP; downloads it if missing")
    args = parser.parse_args()
    download_scene(args.output, args.archive)


if __name__ == "__main__":
    main()
