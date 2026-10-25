"""Archive checks use tiny local payloads, never the consumed v1 benchmark."""

import importlib.util
import io
import json
from pathlib import Path
import tarfile

import pytest


spec = importlib.util.spec_from_file_location("experiment_archive", Path("scripts/archive_experiment.py"))
archiver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archiver)


def test_metadata_writer_uses_utf8_lf_bytes(tmp_path):
    from travelmind_ml.artifacts import write_json

    target = tmp_path / "manifest.json"
    write_json(target, {"city": "Москва"})
    raw = target.read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"\n")
    assert "Москва".encode("utf-8") in raw
    assert json.loads(raw) == {"city": "Москва"}


def write_archive(path, files):
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def write_manifest(directory, archive):
    metadata = {
        "filename": archive.name,
        "sha256": archiver.digest(archive.read_bytes()),
        "size_bytes": archive.stat().st_size,
    }
    files = archiver.inspect_archive(archive)
    path = directory / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "format": "travelmind-experiment-archive-v1",
                "artifact": metadata,
                "files_sha256": files,
                "frozen_artifact": metadata,
                "frozen_files_sha256": files,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("kind", ["source", "frozen"])
def test_restore_preserves_bytes_and_never_overwrites_existing(tmp_path, kind):
    archive = tmp_path / "payload.tar.gz"
    files = {
        "reports/freeze.test-access.json": b'{"consumed": true}\r\n',
        "data/russian.txt": "Москва".encode(),
    }
    write_archive(archive, files)
    manifest = write_manifest(tmp_path, archive)
    destination = tmp_path / "restored"
    archiver.restore(tmp_path, manifest, destination, kind)
    assert {name: (destination / name).read_bytes() for name in files} == files
    marker = destination / "reports/freeze.test-access.json"
    marker.write_bytes(b"existing experiment")
    with pytest.raises(ValueError, match="must be empty"):
        archiver.restore(tmp_path, manifest, destination, kind)
    assert marker.read_bytes() == b"existing experiment"


def test_archive_tampering_fails_before_destination_is_created(tmp_path):
    archive = tmp_path / "payload.tar.gz"
    write_archive(archive, {"result.json": b"{}"})
    manifest = write_manifest(tmp_path, archive)
    data = bytearray(archive.read_bytes())
    data[len(data) // 2] ^= 1
    archive.write_bytes(data)
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="checksum mismatch"):
        archiver.restore(tmp_path, manifest, destination)
    assert not destination.exists()


@pytest.mark.parametrize(
    "name", ["../escaped", "/absolute", "C:/escaped", "dir\\escaped", "NUL", "dir/file."]
)
def test_unsafe_archive_paths_are_rejected(tmp_path, name):
    archive = tmp_path / "unsafe.tar.gz"
    write_archive(archive, {name: b"unsafe"})
    with pytest.raises(ValueError, match="Unsafe archive entry"):
        archiver.inspect_archive(archive)


@pytest.mark.parametrize("entry_type", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def test_archive_links_are_rejected(tmp_path, entry_type):
    path = tmp_path / "link.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        member = tarfile.TarInfo("link")
        member.type = entry_type
        member.linkname = "../outside"
        archive.addfile(member)
    with pytest.raises(ValueError, match="Unsafe archive entry"):
        archiver.inspect_archive(path)


def test_duplicate_members_are_rejected(tmp_path):
    path = tmp_path / "duplicate.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for _ in range(2):
            archive.addfile(tarfile.TarInfo("duplicate.txt"), io.BytesIO(b""))
    with pytest.raises(ValueError, match="Duplicate archive entry"):
        archiver.inspect_archive(path)


@pytest.mark.parametrize(
    "field,value,error", [("format", "other-format", "Unsupported"), ("size_bytes", 1, "size mismatch")]
)
def test_manifest_format_and_size_are_checked(tmp_path, field, value, error):
    archive = tmp_path / "payload.tar.gz"
    write_archive(archive, {"result.json": b"{}"})
    path = write_manifest(tmp_path, archive)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if field == "format":
        manifest[field] = value
    else:
        manifest["artifact"][field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        archiver.verify(tmp_path, path)


def frozen_source(path, *, bad_digest=False):
    prefix = "data/benchmarks/v1/"
    frozen_pois = b"poi_id,name\r\np1,museum\r\n"
    matrix = b"binary embedding payload"
    ids = b'["p1"]\n'
    files = {
        prefix + "pois.csv": frozen_pois.replace(b"\r\n", b"\n"),
        prefix + "embeddings/embeddings.npy": matrix,
        prefix + "embeddings/poi_ids.json": ids,
        prefix + "embeddings/manifest.json": json.dumps(
            {
                "dataset_sha256": archiver.digest(frozen_pois),
                "embeddings_sha256": archiver.digest(matrix),
                "poi_ids_sha256": archiver.digest(ids),
            }
        ).encode(),
    }
    expected = {name.removeprefix(prefix): archiver.digest(data) for name, data in files.items()}
    expected["pois.csv"] = "0" * 64 if bad_digest else archiver.digest(frozen_pois)
    files[prefix + "manifest.json"] = json.dumps({"files_sha256": expected}).encode()
    files["reports/v1_freeze.json"] = json.dumps(
        {"fingerprint": {prefix + "pois.csv": expected["pois.csv"]}}
    ).encode()
    files["reports/v1_freeze.test-access.json"] = b'{"used":true}\n'
    write_archive(path, files)
    return frozen_pois, files


def test_frozen_reconstruction_requires_exact_historical_hashes(tmp_path):
    source = tmp_path / "source.tar.gz"
    frozen_pois, source_files = frozen_source(source)
    archive, hashes, changes = archiver.package_frozen(source, tmp_path, "a" * 40)
    assert hashes["data/benchmarks/v1/pois.csv"] == archiver.digest(frozen_pois)
    assert len(changes) == 1
    assert changes[0]["transformation"] == "LF to CRLF"
    with tarfile.open(archive, "r:gz") as bundle:
        assert bundle.extractfile("data/benchmarks/v1/pois.csv").read() == frozen_pois
        marker = "reports/v1_freeze.test-access.json"
        assert bundle.extractfile(marker).read() == source_files[marker]
    assert archiver.inspect_archive(source)["data/benchmarks/v1/pois.csv"] == archiver.digest(
        source_files["data/benchmarks/v1/pois.csv"]
    )


def test_frozen_reconstruction_rejects_unknown_bytes(tmp_path):
    source = tmp_path / "source.tar.gz"
    frozen_source(source, bad_digest=True)
    with pytest.raises(ValueError, match="Cannot reconstruct frozen bytes"):
        archiver.package_frozen(source, tmp_path, "b" * 40)
    assert not (tmp_path / f"travelmind-v1-frozen-{'b' * 12}.tar.gz").exists()
