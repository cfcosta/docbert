"""Model identity shared by the offline MCP and indexing benchmarks."""

import gzip
import hashlib
import json

DEFAULT_MODEL = "lightonai/GTE-ModernColBERT-v1"
DEFAULT_REVISION = "25f6f7bb8237b7ae25ae1d9b805ce17c0d1cc639"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_report(path):
    """Accept raw benchmark output and the losslessly compressed release data."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def model_files(model):
    return {
        str(path.relative_to(model)): digest(path)
        for ext in ("json", "safetensors")
        for path in sorted(model.rglob("*." + ext))
    }


def check_default(directory, fixture, model):
    if (
        fixture.get("model_id") != DEFAULT_MODEL
        or fixture["model"] != DEFAULT_REVISION
        or model.name != DEFAULT_REVISION
        or not (directory / DEFAULT_MODEL).samefile(model)
        or fixture["model_files"] != model_files(model)
    ):
        raise ValueError("expected the pinned GTE model under its default name")
