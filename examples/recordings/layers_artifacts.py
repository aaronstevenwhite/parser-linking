"""Pin local file bytes in a Layers media record."""

from hashlib import file_digest
from pathlib import Path


def _inside(root: Path, artifact: Path) -> tuple[Path, Path]:
    root, path = root.resolve(), artifact.resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("The Layers artifact must be a file inside its local dataset.")
    return root, path


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def artifact_fields(root: Path, artifact: Path) -> dict:
    """Return the digest and relative path fields to include in a media record."""
    root, path = _inside(root, artifact)
    return {
        "contentDigest": {"algorithm": "sha256", "value": _sha256(path)},
        "features": {
            "entries": [
                {"key": "artifact_path", "value": path.relative_to(root).as_posix()}
            ]
        },
    }


def verify_artifact(root: Path, record: dict) -> Path:
    """Resolve a committed artifact relative to its dataset and verify its bytes."""
    entries = record["features"]["entries"]
    relative = next(
        (entry["value"] for entry in entries if entry["key"] == "artifact_path"), None
    )
    if relative is None or Path(relative).is_absolute():
        raise ValueError("A local media record requires a relative artifact path.")
    _, path = _inside(root, root / relative)
    digest = record["contentDigest"]
    if digest["algorithm"] != "sha256" or _sha256(path) != digest["value"]:
        raise ValueError("A recording artifact differs from its committed SHA-256.")
    return path
