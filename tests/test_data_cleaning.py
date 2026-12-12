"""Tests for data validation, deduplication, group splitting, and class mappings."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from ml.model import load_labels_config, load_model_config
from ml.prepare_data import (
    SampleRecord,
    assign_group_splits,
    compute_dhash,
    hamming_distance_hex,
    validate_and_decode_image,
)


def test_validate_and_decode_rejects_corrupt_and_tiny(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"\xff\xd8\xff\xe0not_a_real_jpeg")
    img, _sha, err = validate_and_decode_image(corrupt)
    assert img is None
    assert err is not None and "corrupt" in err

    bad_sig = tmp_path / "text.jpg"
    bad_sig.write_bytes(b"hello world this is plain text")
    img, _sha, err = validate_and_decode_image(bad_sig)
    assert img is None
    assert err == "unsupported_file_signature"

    tiny_path = tmp_path / "tiny.png"
    Image.new("RGB", (16, 16), color=(0, 128, 0)).save(tiny_path)
    img, _sha, err = validate_and_decode_image(tiny_path, min_side=32)
    assert img is None
    assert err is not None and err.startswith("tiny_image")


def test_validate_and_decode_accepts_valid_rgb(tmp_path: Path) -> None:
    valid_path = tmp_path / "leaf.jpg"
    Image.new("RGBA", (128, 128), color=(40, 150, 50, 255)).convert("RGB").save(valid_path, format="JPEG")
    img, sha, err = validate_and_decode_image(valid_path)
    assert err is None
    assert img is not None
    assert img.mode == "RGB"
    assert len(sha) == 64


def test_dhash_similarity_for_identical_images() -> None:
    im1 = Image.new("RGB", (64, 64), color=(30, 120, 40))
    im2 = Image.new("RGB", (96, 96), color=(30, 120, 40))
    h1 = compute_dhash(im1)
    h2 = compute_dhash(im2)
    assert hamming_distance_hex(h1, h2) == 0


def test_group_splitting_prevents_leakage() -> None:
    records = []
    for g in range(20):
        for i in range(2):
            records.append(
                SampleRecord(
                    sample_id=f"s_{g}_{i}",
                    path=f"p_{g}_{i}.jpg",
                    raw_path=f"r_{g}_{i}.jpg",
                    source="test",
                    source_revision="1",
                    source_label="Tomato___healthy",
                    canonical_label="tomato_healthy",
                    leaf_label=1,
                    disease_label=0,
                    group_id=f"grp_{g}",
                    split="pending",
                    review_status="ok",
                    sha256=f"{g}_{i}",
                    phash="0" * 16,
                    width=100,
                    height=100,
                )
            )
    assign_group_splits(records, seed=42)
    grp_splits: dict[str, set[str]] = {}
    for r in records:
        grp_splits.setdefault(r.group_id, set()).add(r.split)
    assert all(len(s) == 1 for s in grp_splits.values())
    all_splits = {r.split for r in records}
    assert all_splits == {"train", "val", "cal", "test_controlled"}


def test_labels_config_mapping_integrity() -> None:
    cfg = load_labels_config()
    mcfg = load_model_config()
    classes = cfg["disease_classes"]
    assert len(classes) == mcfg["num_disease_classes"]
    canon_set = {c["canonical_label"] for c in classes}
    for mapped in cfg["source_mappings"]["plantvillage"].values():
        assert mapped in canon_set
    for mapped in cfg["source_mappings"]["plantdoc"].values():
        assert mapped in canon_set
