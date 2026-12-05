"""Stage a flat, immutable mounted checkpoint for local vLLM loading."""

import errno
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory


INDEX = "model.safetensors.index.json"
MARKER = ".staged-checkpoint.json"
REQUIRED = {"config.json", INDEX, "tokenizer.json", "tokenizer_config.json"}
COPY_BUFFER = 8 * 1024 * 1024


def _stamp(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected a regular checkpoint file: {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _checkpoint_files(source):
    return {p.name: _stamp(p) for p in sorted(source.iterdir()) if not p.name.startswith(".")}


def _read_object(path):
    try:
        value = json.loads(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"Invalid checkpoint JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _check_shard(path, size, names):
    # Inspect the safetensors header without reading the tensor payload.
    try:
        with path.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            if not 0 < header_size <= min(100_000_000, size - 8):
                raise ValueError("invalid header size")
            header = json.loads(stream.read(header_size))
        header.pop("__metadata__", None)
        if set(header) != names:
            raise ValueError("tensor names differ from the index")
        payload_end = max(tensor["data_offsets"][1] for tensor in header.values())
        if 8 + header_size + payload_end != size:
            raise ValueError("file size differs from the header")
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid or truncated shard {path}: {exc}") from exc


def _validate_checkpoint(source, files):
    config = _read_object(source / "config.json")
    if not isinstance(config.get("model_type"), str) or not config["model_type"]:
        raise ValueError(f"Missing model_type in {source / 'config.json'}")
    weights = _read_object(source / INDEX).get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"Missing weight_map in {source / INDEX}")
    shards = {}
    for name, shard in weights.items():
        if not isinstance(shard, str) or shard not in files or not shard.endswith(".safetensors"):
            raise ValueError(f"Missing or invalid indexed shard {shard!r} in {source}")
        shards.setdefault(shard, set()).add(name)
    if set(shards) != {name for name in files if name.endswith(".safetensors")}:
        raise ValueError(f"Unindexed safetensors files in {source}")
    for shard, names in shards.items():
        _check_shard(source / shard, files[shard][2], names)


def _ready(destination, local, files):
    try:
        return (
            isinstance(local, dict) and set(local) == set(files)
            and {p.name for p in destination.iterdir()} == {*files, MARKER}
            and all(_stamp(destination / name) == local[name] and local[name][2] == files[name][2]
                    for name in files)
        )
    except (FileNotFoundError, ValueError):
        return False


def stage_checkpoint(source, destination, *, checksums=None):
    """Return the local checkpoint. Verify any pinned hashes during the copy."""
    source = Path(source).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Mounted checkpoint directory is missing: {source}")
    destination = Path(destination)
    destination = destination.parent.resolve() / destination.name
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("The local and mounted checkpoint paths must be separate")

    key = hashlib.sha256(destination.name.encode()).hexdigest()[:16]
    prefix = f".stage-{key}-"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (destination.parent / f".stage-{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _stage(source, destination, prefix, checksums or {})
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            raise OSError(exc.errno, f"Insufficient local disk space: {exc.strerror}", destination) from exc
        raise


def _stage(source, destination, prefix, checksums):
    files = _checkpoint_files(source)
    missing = {name for name in REQUIRED.union(checksums) if name not in files or not files[name][2]}
    if missing:
        raise ValueError(f"Missing or empty checkpoint files in {source}: {', '.join(sorted(missing))}")
    identity = {"source": str(source), "files": files}
    if checksums:
        identity["sha256"] = checksums

    # Under the per-destination lock, any previous temporary directory is abandoned.
    for abandoned in destination.parent.glob(prefix + "*"):
        shutil.rmtree(abandoned)

    previous = None
    if destination.exists() or destination.is_symlink():
        marker = destination / MARKER
        if destination.is_symlink() or marker.is_symlink() or not marker.is_file():
            raise FileExistsError(f"Staging destination is already in use: {destination}")
        previous = _read_object(marker)
        if previous.get("version") != 1:
            raise ValueError(f"Unknown staging manifest: {marker}")
        if previous.get("identity") == identity and _ready(destination, previous.get("local"), files):
            return destination

    _validate_checkpoint(source, files)
    with TemporaryDirectory(dir=destination.parent, prefix=prefix) as work:
        work = Path(work)
        if previous is not None:
            # Move stale output away before deleting it so interruption cannot expose a partial directory.
            destination.rename(work / "stale")
            shutil.rmtree(work / "stale")
        needed = sum(file[2] for file in files.values())
        free = shutil.disk_usage(work).free
        if needed > free:
            raise OSError(errno.ENOSPC, f"Need {needed} bytes and have {free} free", work)

        staged = work / "checkpoint"
        staged.mkdir()
        for name in files:
            with (source / name).open("rb") as original, (staged / name).open("wb") as copy:
                if name in checksums:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: original.read(COPY_BUFFER), b""):
                        digest.update(chunk)
                        copy.write(chunk)
                    if digest.hexdigest() != checksums[name]:
                        raise ValueError(f"Unexpected SHA-256 for {source / name}")
                else:
                    shutil.copyfileobj(original, copy, COPY_BUFFER)

        local = {name: _stamp(staged / name) for name in files}
        if _checkpoint_files(source) != files:
            raise OSError(f"Mounted checkpoint changed while staging: {source}")
        if any(local[name][2] != files[name][2] for name in files):
            raise OSError(f"Checkpoint copy was short: {source}")
        (staged / MARKER).write_text(json.dumps({"version": 1, "identity": identity, "local": local}))
        staged.rename(destination)
    return destination
