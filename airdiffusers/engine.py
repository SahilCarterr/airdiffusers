"""Install a pinned stable-diffusion.cpp build into a private, reusable cache."""

import hashlib
import os
import platform
import shutil
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

import requests
from filelock import FileLock

TAG = "master-1352-400a530"
BUILDS = {
    "Linux-Ubuntu-24.04-x86_64-cuda12": "371de58a09cde25469771796e8d7fdd49d81d902bd8c722ec7bf110aa2abb4ef",
    "Linux-Ubuntu-24.04-x86_64": "d4ea6a1a1e3d98ae55efb136ea62c1e86406547896766fc14dd75cc75e9393dd",
    "Darwin-macOS-26.7.3-arm64": "102e391f5a3cebfba1c31aa78d00bf3f26a6f5fcb013e5100797234af396a904",
}


def _build():
    host = platform.system(), platform.machine()
    if host == ("Darwin", "arm64"):
        return "Darwin-macOS-26.7.3-arm64"
    if host == ("Linux", "x86_64"):
        cuda = shutil.which("nvidia-smi") and subprocess.run(
            ["nvidia-smi", "-L"], check=False, capture_output=True, timeout=15
        ).stdout.startswith(b"GPU ")
        return "Linux-Ubuntu-24.04-x86_64" + ("-cuda12" if cuda else "")
    raise RuntimeError(
        f"No automatic sd-cli build for {host}. Supply sd_cli explicitly."
    )


def engine_env(binary):
    env = os.environ.copy()
    if platform.system() == "Linux":
        paths = [str(Path(binary).parent), env.get("LD_LIBRARY_PATH")]
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, paths))
    return env


def _download(build, archive):
    url = f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{TAG}/sd-master-400a530-bin-{build}.zip"
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(15, 120)) as response:
        response.raise_for_status()
        with archive.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                digest.update(chunk)
                stream.write(chunk)
    if digest.hexdigest() != BUILDS[build]:
        raise RuntimeError("sd-cli archive SHA-256 mismatch. Refusing to install.")


def _extract(archive, root):
    # ZipFile.extract would turn versioned CUDA library symlinks into text files.
    links = []
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            path = Path(entry.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe sd-cli archive path")
            if stat.S_ISLNK(entry.external_attr >> 16):
                target = Path(source.read(entry).decode())
                if target.is_absolute() or ".." in target.parts:
                    raise ValueError("Unsafe sd-cli library link")
                links.append((root / path, target))
            else:
                source.extract(entry, root)
    for path, target in links:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target)
    (binary,) = root.rglob("sd-cli")
    binary.chmod(0o755)
    return binary


def resolve_engine(sd_cli=None, local_files_only=False):
    if sd_cli is not None:
        binary = shutil.which(str(sd_cli))
        if not binary:
            raise FileNotFoundError(f"Cannot find sd-cli executable: {sd_cli}")
        return Path(binary).absolute()
    build = _build()
    cache = (
        Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache").absolute()
        / "airdiffusers"
        / TAG
    )
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = cache / build
    with FileLock(str(dest) + ".lock"):
        if dest.exists():
            (binary,) = dest.rglob("sd-cli")
            return binary
        if local_files_only or os.getenv("HF_HUB_OFFLINE", "").upper() in {
            "1",
            "YES",
            "TRUE",
            "ON",
        }:
            raise FileNotFoundError(
                "sd-cli is not cached. Run once online or supply sd_cli."
            )
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            archive = Path(tmp) / "engine.zip"
            root = Path(tmp) / "engine"
            _download(build, archive)
            binary = _extract(archive, root)
            try:
                subprocess.run(
                    [str(binary), "--help"],
                    env=engine_env(binary),
                    check=True,
                    stdout=subprocess.DEVNULL,
                    timeout=60,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError(
                    f"Cannot start {build}. Supply a compatible sd_cli."
                ) from exc
            root.rename(dest)
            return dest / binary.relative_to(root)
