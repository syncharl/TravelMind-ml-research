import argparse
from pathlib import Path
import tarfile
from travelmind_ml.artifacts import sha256


def restore(directory, destination, verify_only=False):
    directory = Path(directory)
    destination = Path(destination).resolve()
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        if Path(name).name != name:
            raise ValueError("Invalid artifact filename")
        archive = directory / name
        if sha256(archive) != expected:
            raise ValueError(f"Hash mismatch: {name}")
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle.getmembers():
                path = Path(member.name)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or path.parts[0] != "data"
                    or member.issym()
                    or member.islnk()
                ):
                    raise ValueError("Unsafe artifact entry")
                if len(path.parts) > 1 and path.parts[1] not in {
                    "raw",
                    "processed",
                    "final",
                    "embeddings",
                    "annotation",
                    "DATA_SOURCES.md",
                }:
                    raise ValueError("Artifact must not overwrite benchmark or events")
            if not verify_only:
                bundle.extractall(destination, filter="data")
        print("Verified:", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--directory", default="artifacts")
    p.add_argument("--destination", default=".")
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    restore(a.directory, a.destination, a.verify_only)
