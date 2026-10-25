import gzip
import io
import json
from pathlib import Path
import tarfile
from travelmind_ml.artifacts import sha256, write_json


def main():
    output = Path("artifacts")
    output.mkdir(exist_ok=True)
    bundles = {
        "travelmind-data-2026-09-17.tar.gz": ["raw", "processed", "final", "embeddings"],
        "travelmind-annotation-2026-09-17.tar.gz": ["annotation"],
    }
    rows = []
    for name, directories in bundles.items():
        files = sorted(p for d in directories for p in (Path("data") / d).rglob("*") if p.is_file())
        # Runtime data dirs belong to this project; never traverse links into other trees.
        if any(p.is_symlink() for p in files):
            raise ValueError("Symlinks not allowed in data bundles")
        with (output / name).open("wb") as raw:
            with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w") as archive:
                    for path in files:
                        data = path.read_bytes()
                        info = tarfile.TarInfo(str(path))
                        info.size = len(data)
                        info.mode = 0o644
                        archive.addfile(info, io.BytesIO(data))
                    license_bytes = Path("DATA_SOURCES.md").read_bytes()
                    info = tarfile.TarInfo("data/DATA_SOURCES.md")
                    info.size = len(license_bytes)
                    info.mode = 0o644
                    archive.addfile(info, io.BytesIO(license_bytes))
        rows.append(
            {"filename": name, "sha256": sha256(output / name), "size_bytes": (output / name).stat().st_size}
        )
    (output / "SHA256SUMS").write_text(
        "".join(r["sha256"] + "  " + r["filename"] + "\n" for r in rows), encoding="utf-8"
    )
    write_json(
        "reports/artifact_manifest.json",
        {
            "release_tag": "prototype-data-2026-09-17",
            "artifacts": rows,
            "dataset": json.loads(Path("data/final/manifest.json").read_text(encoding="utf-8")),
            "embedding": json.loads(Path("data/embeddings/manifest.json").read_text(encoding="utf-8")),
        },
    )
    print(rows)


if __name__ == "__main__":
    main()
