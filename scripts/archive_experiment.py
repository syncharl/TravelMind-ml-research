"""Package, verify and restore the original experiment commit without rerunning ML."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import tarfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect_archive(path):
    files = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            name = PurePosixPath(member.name)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in member.name
                or ":" in member.name
                or not name.parts
                or any(
                    part.endswith((".", " "))
                    or PureWindowsPath(part).is_reserved()
                    or any(character in '<>"|?*' or ord(character) < 32 for character in part)
                    for part in name.parts
                )
                or not (member.isfile() or member.isdir())
            ):
                raise ValueError(f"Unsafe archive entry: {member.name}")
            if member.isfile():
                if name.as_posix() in files:
                    raise ValueError(f"Duplicate archive entry: {member.name}")
                files[name.as_posix()] = digest(archive.extractfile(member).read())
    if not files:
        raise ValueError("Empty experiment archive")
    return files


def package(revision, directory, manifest_path):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"], text=True
    ).strip()
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / f"travelmind-v1-source-{commit[:12]}.tar.gz"
    subprocess.run(["git", "archive", "--format=tar.gz", f"--output={archive}", commit], check=True)
    files = inspect_archive(archive)
    frozen_archive, frozen_files, transformations = package_frozen(archive, directory, commit)
    manifest = {
        "format": "travelmind-experiment-archive-v1",
        "experiment": "v1",
        "source_commit": commit,
        "source_ref": revision,
        "test_status": "consumed; preserved historical observation, no rerun",
        "artifact": {
            "filename": archive.name,
            "sha256": digest(archive.read_bytes()),
            "size_bytes": archive.stat().st_size,
        },
        "files_sha256": files,
        "frozen_artifact": {
            "filename": frozen_archive.name,
            "sha256": digest(frozen_archive.read_bytes()),
            "size_bytes": frozen_archive.stat().st_size,
        },
        "frozen_files_sha256": frozen_files,
        "byte_reconstruction": transformations,
        "scope": "All tracked files at source_commit, including v1 data, embeddings, labels, backups, reports and source code.",
        "limitations": "Ignored raw ingestion caches and Hugging Face weights are not in this Git archive. Enrichment provenance is not certified.",
        "distribution": "Local archive prepared for release; not uploaded by this command.",
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (directory / "SHA256SUMS").write_text(
        "".join(
            f"{manifest[key]['sha256']}  {manifest[key]['filename']}\n"
            for key in ("artifact", "frozen_artifact")
        ),
        encoding="utf-8",
        newline="\n",
    )
    (directory / "manifest.json").write_bytes(manifest_path.read_bytes())
    return manifest


def package_frozen(source, directory, commit):
    """Recover only bytes certified by original SHA256; never replace recorded hashes."""
    with tarfile.open(source, "r:gz") as archive:
        original = {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
    prefix = "data/benchmarks/v1/"
    snapshot = json.loads(original[prefix + "manifest.json"])
    freeze_path = "reports/v1_freeze.json"
    freeze = json.loads(original[freeze_path])
    expected = {prefix + k: v for k, v in snapshot["files_sha256"].items()}
    for name, checksum in freeze["fingerprint"].items():
        name = name.replace("\\", "/")
        if name in expected and expected[name] != checksum:
            raise ValueError(f"Historical manifests disagree: {name}")
        expected[name] = checksum
    payload = {name: content for name, content in original.items() if name.startswith(prefix)}
    for name in [*expected, freeze_path, "reports/v1_freeze.test-access.json"]:
        payload[name] = original[name]
    changes = []
    for name, checksum in expected.items():
        data = payload[name]
        if digest(data) != checksum:
            crlf = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            if digest(crlf) != checksum:
                raise ValueError(f"Cannot reconstruct frozen bytes: {name}")
            payload[name] = crlf
            changes.append(
                {
                    "path": name,
                    "transformation": "LF to CRLF",
                    "git_sha256": digest(data),
                    "frozen_sha256": checksum,
                }
            )
    embedding = json.loads(payload[prefix + "embeddings/manifest.json"])
    for name, key in [
        ("pois.csv", "dataset_sha256"),
        ("embeddings/embeddings.npy", "embeddings_sha256"),
        ("embeddings/poi_ids.json", "poi_ids_sha256"),
    ]:
        if digest(payload[prefix + name]) != embedding[key]:
            raise ValueError(f"Frozen embedding integrity failed: {name}")
    target = directory / f"travelmind-v1-frozen-{commit[:12]}.tar.gz"
    with target.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, data in sorted(payload.items()):
                    member = tarfile.TarInfo(name)
                    member.size = len(data)
                    member.mode = 0o644
                    archive.addfile(member, io.BytesIO(data))
    return target, inspect_archive(target), changes


def verify_artifact(directory, artifact, files):
    filename = artifact["filename"]
    if (
        not filename
        or PurePosixPath(filename).name != filename
        or filename in {".", ".."}
        or "\\" in filename
        or ":" in filename
    ):
        raise ValueError("Invalid artifact filename")
    archive = directory / filename
    if archive.stat().st_size != artifact["size_bytes"]:
        raise ValueError("Archive size mismatch")
    if digest(archive.read_bytes()) != artifact["sha256"]:
        raise ValueError("Archive checksum mismatch")
    if inspect_archive(archive) != files:
        raise ValueError("Archive contents differ from manifest")
    return archive


def verify(directory, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "travelmind-experiment-archive-v1":
        raise ValueError("Unsupported experiment archive manifest")
    verify_artifact(directory, manifest["artifact"], manifest["files_sha256"])
    verify_artifact(directory, manifest["frozen_artifact"], manifest["frozen_files_sha256"])
    return manifest


def restore(directory, manifest_path, destination, kind="frozen"):
    if kind not in {"source", "frozen"}:
        raise ValueError("Restore kind must be source or frozen")
    if destination.is_symlink() or destination.is_junction():
        raise ValueError("Restore destination must not be a symlink or junction")
    manifest = verify(directory, manifest_path)
    artifact_key, files_key = (
        ("artifact", "files_sha256") if kind == "source" else ("frozen_artifact", "frozen_files_sha256")
    )
    archive = directory / manifest[artifact_key]["filename"]
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Restore destination must be empty; existing experiments must not be overwritten")
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(destination, filter="data")
    for name, expected in manifest[files_key].items():
        if digest((destination / name).read_bytes()) != expected:
            raise ValueError(f"Restored file mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["package", "verify", "restore"])
    parser.add_argument("--revision", default="experiment_v1_results")
    parser.add_argument("--directory", type=Path, default=Path("artifacts/v1"))
    parser.add_argument("--manifest", type=Path, default=Path("experiments/v1/manifest.json"))
    parser.add_argument("--destination", type=Path, default=Path("artifacts/v1/restored"))
    parser.add_argument("--kind", choices=["frozen", "source"], default="frozen")
    args = parser.parse_args()
    if args.action == "package":
        package(args.revision, args.directory, args.manifest)
    elif args.action == "verify":
        verify(args.directory, args.manifest)
    else:
        restore(args.directory, args.manifest, args.destination, args.kind)
    print(f"Experiment archive: {args.action} OK")


if __name__ == "__main__":
    main()
