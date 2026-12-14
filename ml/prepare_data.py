"""Selective dataset download, cleaning, deduplication, leakage audit, and group splitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageFile, ImageOps

from ml.model import ROOT_DIR, load_labels_config

Image.MAX_IMAGE_PIXELS = 20_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = False

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLEANED_DIR = DATA_DIR / "cleaned"
MANIFESTS_DIR = DATA_DIR / "manifests"
REPORTS_DIR = ROOT_DIR / "reports"

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class SampleRecord:
    sample_id: str
    path: str
    raw_path: str
    source: str
    source_revision: str
    source_label: str
    canonical_label: str
    leaf_label: int
    disease_label: int | None
    group_id: str
    split: str
    review_status: str
    sha256: str
    phash: str
    width: int
    height: int
    is_hard_negative: bool = False


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit difference hash (dHash) as 16-char hex string."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Hamming distance between two equal-length hex hashes."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


class _UnionFind:
    """Disjoint-set structure for transitive near-duplicate group clustering."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def cluster_near_duplicates(records: list[SampleRecord], threshold: int = 4) -> int:
    """Merge transitive near-duplicates (dHash Hamming <= threshold) and shared group_ids."""
    n = len(records)
    if n < 2:
        return 0
    uf = _UnionFind(n)
    gid_first: dict[str, int] = {}
    for i, rec in enumerate(records):
        if rec.group_id in gid_first:
            uf.union(gid_first[rec.group_id], i)
        else:
            gid_first[rec.group_id] = i

    hashes = [int(r.phash, 16) for r in records]
    merged = 0
    for i in range(n):
        hi = hashes[i]
        for j in range(i + 1, n):
            if (hi ^ hashes[j]).bit_count() <= threshold:
                if uf.find(i) != uf.find(j):
                    uf.union(i, j)
                    merged += 1

    for i, rec in enumerate(records):
        root = uf.find(i)
        if root != i:
            rec.group_id = records[root].group_id
    return merged


def validate_and_decode_image(path: Path, min_side: int = 32) -> tuple[Image.Image | None, str, str | None]:
    """Validate file signature, decode fully, EXIF-transpose, convert to RGB, and return (img, sha256, error)."""
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        return None, "", f"read_error:{exc}"

    if len(raw_bytes) < 16:
        return None, "", "empty_or_too_small_bytes"

    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # Check magic bytes for JPEG, PNG, WEBP
    is_jpeg = raw_bytes[:3] == b"\xff\xd8\xff"
    is_png = raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    is_webp = raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP"
    if not (is_jpeg or is_png or is_webp):
        return None, sha256, "unsupported_file_signature"

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            im = ImageOps.exif_transpose(im)
            rgb = im.convert("RGB")
    except Image.DecompressionBombError:
        return None, sha256, "decompression_bomb"
    except Exception as exc:
        return None, sha256, f"corrupt_decode:{type(exc).__name__}"

    w, h = rgb.size
    if min(w, h) < min_side:
        return None, sha256, f"tiny_image:{w}x{h}"
    if max(w, h) / max(1, min(w, h)) > 10.0:
        return None, sha256, f"extreme_aspect_ratio:{w}x{h}"

    return rgb, sha256, None


def extract_plantvillage_group_id(filename: str, source_label: str) -> str:
    """Extract PlantVillage leaf/capture group ID from filename when available."""
    stem = Path(filename).stem
    if "___" in stem:
        prefix = stem.split("___", 1)[0]
        return f"pv_{source_label}_{prefix}"
    return f"pv_{source_label}_{stem}"


def download_file_resumable(url: str, dest: Path, timeout: int = 30) -> bool:
    """Download a file if it does not already exist and is non-empty."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        tmp.replace(dest)
        return True
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False


def download_plantvillage_selective(
    raw_pv_dir: Path,
    supported_classes: list[str],
    ood_classes: list[str],
    max_per_supported: int,
    max_per_ood: int,
    seed: int,
) -> dict[str, int]:
    """Selectively download PlantVillage color images from official spMohanty GitHub repo."""
    stats = {"downloaded": 0, "skipped_existing": 0, "failed": 0}
    rng = random.Random(seed)
    classes_to_fetch = [(c, max_per_supported) for c in supported_classes] + [(c, max_per_ood) for c in ood_classes]

    for cls_name, limit in classes_to_fetch:
        cls_dir = raw_pv_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing = [p for p in cls_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS and p.stat().st_size > 0]
        if len(existing) >= limit:
            stats["skipped_existing"] += len(existing)
            continue

        api_url = f"https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color/{cls_name}"
        try:
            resp = requests.get(api_url, timeout=30, headers={"Accept": "application/vnd.github.v3+json"})
            resp.raise_for_status()
            items = resp.json()
        except Exception as exc:
            print(f"[WARN] Failed listing PlantVillage {cls_name}: {exc}")
            stats["failed"] += 1
            continue

        image_items = [
            it for it in items
            if isinstance(it, dict) and it.get("type") == "file" and Path(it["name"]).suffix.lower() in SUPPORTED_EXTS
        ]
        image_items.sort(key=lambda x: x["name"])
        rng.shuffle(image_items)
        selected = image_items[:limit]
        to_download = []
        for it in selected:
            dest = cls_dir / it["name"]
            if dest.exists() and dest.stat().st_size > 0:
                stats["skipped_existing"] += 1
            elif it.get("download_url"):
                to_download.append((it["download_url"], dest))

        if to_download:
            with ThreadPoolExecutor(max_workers=12) as pool:
                futs = [pool.submit(download_file_resumable, url, dest, 25) for url, dest in to_download]
                for fut in as_completed(futs):
                    if fut.result():
                        stats["downloaded"] += 1
                    else:
                        stats["failed"] += 1
        print(f"  [PV] {cls_name}: {len(selected)} target ({stats['downloaded']} dl, {stats['skipped_existing']} cached)", flush=True)
    return stats


def download_plantdoc(raw_pd_dir: Path) -> bool:
    """Download and extract official PlantDoc-Dataset from GitHub."""
    train_dir = raw_pd_dir / "train"
    test_dir = raw_pd_dir / "test"
    if train_dir.exists() and test_dir.exists():
        return True

    zip_path = raw_pd_dir / "PlantDoc-Dataset-master.zip"
    url = "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"
    if not download_file_resumable(url, zip_path, timeout=60):
        print("[WARN] Failed downloading PlantDoc-Dataset.")
        return False

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if "/train/" in member or "/test/" in member:
                    parts = Path(member).parts
                    # Strip leading PlantDoc-Dataset-master/
                    if len(parts) >= 3 and parts[1] in {"train", "test"}:
                        split_part = parts[1]
                        cls_part = parts[2].replace("?", "_").replace(":", "_").replace("*", "_")
                        if member.endswith("/"):
                            target = raw_pd_dir / split_part / cls_part
                            target.mkdir(parents=True, exist_ok=True)
                        elif len(parts) >= 4:
                            orig_name = parts[-1]
                            ext = Path(orig_name).suffix.lower() or ".jpg"
                            stem_short = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in Path(orig_name).stem)[:32]
                            digest = hashlib.md5(member.encode("utf-8")).hexdigest()[:8]
                            target = raw_pd_dir / split_part / cls_part / f"{stem_short}_{digest}{ext}"
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with zf.open(member) as src, target.open("wb") as dst:
                                dst.write(src.read())
        return train_dir.exists() and test_dir.exists()
    except Exception as exc:
        print(f"[WARN] Failed extracting PlantDoc-Dataset: {exc}")
        return False


def download_coco_negatives(
    raw_coco_dir: Path,
    ordinary_limit: int,
    hard_limit: int,
    seed: int,
) -> dict[str, int]:
    """Selectively download verified non-leaf COCO val2017 images using instances_val2017.json."""
    stats = {"ordinary": 0, "hard": 0, "failed": 0}
    ord_dir = raw_coco_dir / "ordinary"
    hard_dir = raw_coco_dir / "hard_negatives"
    ord_dir.mkdir(parents=True, exist_ok=True)
    hard_dir.mkdir(parents=True, exist_ok=True)

    existing_ord = list(ord_dir.glob("*.jpg"))
    existing_hard = list(hard_dir.glob("*.jpg"))
    if len(existing_ord) >= ordinary_limit and len(existing_hard) >= hard_limit:
        stats["ordinary"] = len(existing_ord)
        stats["hard"] = len(existing_hard)
        return stats

    ann_zip = raw_coco_dir / "annotations_trainval2017.zip"
    ann_json = raw_coco_dir / "instances_val2017.json"
    if not ann_json.exists():
        url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
        if not download_file_resumable(url, ann_zip, timeout=120):
            print("[WARN] Failed downloading COCO annotations.")
            return stats
        with zipfile.ZipFile(ann_zip, "r") as zf:
            with zf.open("annotations/instances_val2017.json") as src, ann_json.open("wb") as dst:
                dst.write(src.read())

    with ann_json.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    # Category IDs in COCO:
    # Exclude potted plant (64) from all negatives to avoid leaf contamination.
    # Hard negatives: green/botanical-adjacent non-leaf objects (apple=53, orange=55, broccoli=56, carrot=57, vase=86, umbrella=28)
    # Ordinary negatives: indoor/urban/animals/vehicles (person=1, bicycle=2, car=3, cat=17, dog=18, chair=62, laptop=73, book=84, cup=47, bottle=44)
    excluded_cats = {64}
    hard_cats = {53, 55, 56, 57, 86, 28}
    ordinary_cats = {1, 2, 3, 17, 18, 44, 47, 62, 73, 74, 75, 76, 77, 84, 85}
    plain_bg_cats = {44, 47, 53, 56, 73, 74, 75, 76, 77, 84, 85}

    img_cats: dict[int, set[int]] = defaultdict(set)
    for ann in coco["annotations"]:
        img_cats[ann["image_id"]].add(ann["category_id"])

    id_to_info = {img["id"]: img for img in coco["images"]}
    hard_candidates = []
    ord_candidates = []
    for img_id, cats in img_cats.items():
        if cats & excluded_cats:
            continue
        info = id_to_info.get(img_id)
        if not info:
            continue
        if cats & hard_cats:
            hard_candidates.append(info)
        elif cats & ordinary_cats:
            ord_candidates.append(info)

    rng = random.Random(seed)
    rng.shuffle(hard_candidates)
    rng.shuffle(ord_candidates)

    coco_tasks: list[tuple[str, str, Path]] = []
    for kind, cands, out_dir in [
        ("hard", hard_candidates[:hard_limit], hard_dir),
        ("ordinary", ord_candidates[:ordinary_limit], ord_dir),
    ]:
        for info in cands:
            dest = out_dir / info["file_name"]
            if dest.exists() and dest.stat().st_size > 0:
                stats[kind] += 1
            else:
                coco_tasks.append((kind, info["coco_url"], dest))

    if coco_tasks:
        with ThreadPoolExecutor(max_workers=12) as pool:
            fut_map = {pool.submit(download_file_resumable, url, dest, 20): kind for kind, url, dest in coco_tasks}
            for fut in as_completed(fut_map):
                kind = fut_map[fut]
                if fut.result():
                    stats[kind] += 1
                else:
                    stats["failed"] += 1

    # Create plain-background object negatives from disjoint COCO val2017 images (prevents plain-bg = leaf shortcut)
    plain_dir = raw_coco_dir / "plain_bg_objects"
    plain_dir.mkdir(parents=True, exist_ok=True)
    used_ids = {info["id"] for info in hard_candidates[:hard_limit]} | {info["id"] for info in ord_candidates[:ordinary_limit]}
    plain_anns = [
        ann for ann in coco["annotations"]
        if ann["image_id"] not in used_ids
        and ann["category_id"] in plain_bg_cats
        and not (img_cats[ann["image_id"]] & excluded_cats)
        and ann["bbox"][2] >= 48 and ann["bbox"][3] >= 48
    ]
    rng.shuffle(plain_anns)
    seen_plain_imgs: set[int] = set()
    plain_selected = []
    for ann in plain_anns:
        if ann["image_id"] in seen_plain_imgs:
            continue
        seen_plain_imgs.add(ann["image_id"])
        plain_selected.append(ann)
        if len(plain_selected) >= 260:
            break

    plain_tmp_dir = raw_coco_dir / "_plain_tmp"
    plain_tmp_dir.mkdir(parents=True, exist_ok=True)
    plain_dl = []
    for ann in plain_selected:
        out_crop = plain_dir / f"plain_{ann['image_id']}_{ann['id']}.jpg"
        if out_crop.exists() and out_crop.stat().st_size > 0:
            continue
        info = id_to_info.get(ann["image_id"])
        if info:
            plain_dl.append((ann, info["coco_url"], plain_tmp_dir / info["file_name"], out_crop))

    if plain_dl:
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(download_file_resumable, url, tmp_p, 20) for _, url, tmp_p, _ in plain_dl]
            for _ in as_completed(futs):
                pass
        bg_colors = [(196, 196, 194), (210, 204, 194), (175, 175, 173), (225, 224, 220)]
        for i, (ann, _, tmp_p, out_crop) in enumerate(plain_dl):
            if not tmp_p.exists():
                continue
            try:
                with Image.open(tmp_p) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    x, y, w, h = [int(round(v)) for v in ann["bbox"]]
                    crop = rgb.crop((max(0, x), max(0, y), min(rgb.width, x + w), min(rgb.height, y + h)))
                    crop.thumbnail((180, 180), Image.Resampling.BILINEAR)
                    canvas = Image.new("RGB", (256, 256), color=bg_colors[i % len(bg_colors)])
                    canvas.paste(crop, ((256 - crop.width) // 2, (256 - crop.height) // 2))
                    canvas.save(out_crop, format="JPEG", quality=92)
            except Exception:
                continue

    stats["plain_bg_objects"] = len(list(plain_dir.glob("*.jpg")))
    return stats


def assign_group_splits(
    records: list[SampleRecord],
    seed: int,
    ratios: tuple[float, float, float, float] = (0.70, 0.10, 0.10, 0.10),
) -> None:
    """Assign train/val/cal/test_controlled splits by group_id, stratified by (leaf_label, canonical_label)."""
    rng = random.Random(seed)
    # Group records by stratum -> group_id
    strata_groups: dict[tuple[int, str], dict[str, list[SampleRecord]]] = defaultdict(lambda: defaultdict(list))
    for rec in records:
        if rec.split != "pending":
            continue
        strata_groups[(rec.leaf_label, rec.canonical_label)][rec.group_id].append(rec)

    split_names = ["train", "val", "cal", "test_controlled"]
    for _stratum, grp_map in sorted(strata_groups.items()):
        grp_ids = sorted(grp_map.keys())
        rng.shuffle(grp_ids)
        n = len(grp_ids)
        if n < 4:
            # Put small strata into train/val safely
            for i, gid in enumerate(grp_ids):
                sp = split_names[i % len(split_names)]
                for r in grp_map[gid]:
                    r.split = sp
            continue

        n_train = max(1, int(round(n * ratios[0])))
        n_val = max(1, int(round(n * ratios[1])))
        n_cal = max(1, int(round(n * ratios[2])))
        # Ensure at least 1 in test_controlled
        while n_train + n_val + n_cal >= n:
            if n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                n_cal -= 1

        assignments = (
            ["train"] * n_train
            + ["val"] * n_val
            + ["cal"] * n_cal
            + ["test_controlled"] * (n - n_train - n_val - n_cal)
        )
        for gid, sp in zip(grp_ids, assignments):
            for r in grp_map[gid]:
                r.split = sp


def prepare_datasets(
    skip_download: bool = False,
    max_pv_per_class: int = 220,
    max_ood_per_class: int = 50,
    max_coco_ordinary: int = 450,
    max_coco_hard: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full download, cleaning, deduplication, leakage audit, and split pipeline."""
    labels_cfg = load_labels_config()
    label_to_id = {c["canonical_label"]: c["id"] for c in labels_cfg["disease_classes"]}
    pv_map = labels_cfg["source_mappings"]["plantvillage"]
    pd_map = labels_cfg["source_mappings"]["plantdoc"]
    ood_pv_classes = labels_cfg["ood_leaf_sources"]["plantvillage_unseen_crops"]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    download_summary: dict[str, Any] = {}
    if not skip_download:
        print("[1/4] Downloading selective PlantVillage color classes...")
        download_summary["plantvillage"] = download_plantvillage_selective(
            RAW_DIR / "plantvillage",
            list(pv_map.keys()),
            ood_pv_classes,
            max_per_supported=max_pv_per_class,
            max_per_ood=max_ood_per_class,
            seed=seed,
        )
        print("[2/4] Downloading PlantDoc-Dataset...")
        download_summary["plantdoc"] = download_plantdoc(RAW_DIR / "plantdoc")
        print("[3/4] Downloading selective COCO val2017 negatives & hard negatives...")
        download_summary["coco"] = download_coco_negatives(
            RAW_DIR / "coco",
            ordinary_limit=max_coco_ordinary,
            hard_limit=max_coco_hard,
            seed=seed,
        )

    print("[4/4] Cleaning, verifying, deduplicating, and splitting...")
    candidate_files: list[dict[str, Any]] = []

    # 1. PlantVillage supported + OOD
    pv_dir = RAW_DIR / "plantvillage"
    if pv_dir.exists():
        for cls_dir in sorted(pv_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            src_label = cls_dir.name
            if src_label in pv_map:
                canon = pv_map[src_label]
                dis_id = label_to_id[canon]
                initial_split = "pending"
            elif src_label in ood_pv_classes:
                canon = f"ood_leaf_{src_label}"
                dis_id = None
                initial_split = "pending_ood"
            else:
                continue
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in SUPPORTED_EXTS:
                    candidate_files.append(
                        {
                            "path": img_path,
                            "source": "plantvillage_color",
                            "source_revision": "spMohanty/PlantVillage-Dataset@master",
                            "source_label": src_label,
                            "canonical_label": canon,
                            "leaf_label": 1,
                            "disease_label": dis_id,
                            "group_id": extract_plantvillage_group_id(img_path.name, src_label),
                            "initial_split": initial_split,
                            "review_status": "verified_source_label",
                            "is_hard_negative": False,
                        }
                    )

    # 2. PlantDoc train and test
    pd_dir = RAW_DIR / "plantdoc"
    for pd_split_name in ["train", "test"]:
        split_root = pd_dir / pd_split_name
        if not split_root.exists():
            continue
        for cls_dir in sorted(split_root.iterdir()):
            if not cls_dir.is_dir():
                continue
            src_label = cls_dir.name
            if src_label in pd_map:
                canon = pd_map[src_label]
                dis_id = label_to_id[canon]
                init_split = "test_field" if pd_split_name == "test" else "pending_field_train"
            else:
                canon = f"ood_leaf_plantdoc_{src_label}"
                dis_id = None
                init_split = "test_ood" if pd_split_name == "test" else "pending_ood"
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in SUPPORTED_EXTS:
                    candidate_files.append(
                        {
                            "path": img_path,
                            "source": f"plantdoc_{pd_split_name}",
                            "source_revision": "pratikkayal/PlantDoc-Dataset@master",
                            "source_label": src_label,
                            "canonical_label": canon,
                            "leaf_label": 1,
                            "disease_label": dis_id,
                            "group_id": f"pd_{pd_split_name}_{src_label}_{img_path.stem}",
                            "initial_split": init_split,
                            "review_status": "source_label_field",
                            "is_hard_negative": False,
                        }
                    )

    # 3. COCO negatives
    coco_dir = RAW_DIR / "coco"
    for neg_type, is_hard in [("ordinary", False), ("hard_negatives", True), ("plain_bg_objects", True)]:
        ndir = coco_dir / neg_type
        if not ndir.exists():
            continue
        for img_path in sorted(ndir.iterdir()):
            if img_path.suffix.lower() in SUPPORTED_EXTS:
                candidate_files.append(
                    {
                        "path": img_path,
                        "source": f"coco_val2017_{neg_type}",
                        "source_revision": "coco_val2017_no_potted_plant",
                        "source_label": neg_type,
                        "canonical_label": f"non_leaf_{neg_type}",
                        "leaf_label": 0,
                        "disease_label": None,
                        "group_id": f"coco_{img_path.stem}",
                        "initial_split": "pending",
                        "review_status": "coco_category_filtered",
                        "is_hard_negative": is_hard,
                    }
                )

    quarantine: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    valid_records: list[SampleRecord] = []
    seen_sha: dict[str, SampleRecord] = {}
    seen_phash: list[tuple[str, SampleRecord]] = []

    corrupt_count = 0
    exact_dup_count = 0
    near_dup_count = 0
    label_conflict_count = 0

    for idx, item in enumerate(candidate_files):
        img, sha256, err = validate_and_decode_image(item["path"])
        if err is not None or img is None:
            corrupt_count += 1
            quarantine.append(
                {
                    "raw_path": str(item["path"]),
                    "source": item["source"],
                    "source_label": item["source_label"],
                    "reason": err or "unknown_decode_error",
                    "sha256": sha256,
                }
            )
            continue

        phash = compute_dhash(img)

        # Exact duplicate check
        if sha256 in seen_sha:
            existing = seen_sha[sha256]
            exact_dup_count += 1
            if existing.canonical_label != item["canonical_label"] or existing.leaf_label != item["leaf_label"]:
                label_conflict_count += 1
                review_queue.append(
                    {
                        "raw_path": str(item["path"]),
                        "conflict_with": existing.raw_path,
                        "reason": "exact_duplicate_label_conflict",
                        "sha256": sha256,
                    }
                )
            quarantine.append(
                {
                    "raw_path": str(item["path"]),
                    "source": item["source"],
                    "source_label": item["source_label"],
                    "reason": "exact_duplicate",
                    "sha256": sha256,
                }
            )
            continue

        # Near-duplicate check (dHash Hamming <= 4): merge group_id, or quarantine if cross-label conflict
        group_id = item["group_id"]
        review_status = item["review_status"]
        conflict_found = False
        for prev_ph, prev_rec in seen_phash:
            if hamming_distance_hex(phash, prev_ph) <= 4:
                near_dup_count += 1
                if prev_rec.leaf_label != item["leaf_label"] or (
                    prev_rec.disease_label is not None
                    and item["disease_label"] is not None
                    and prev_rec.disease_label != item["disease_label"]
                ):
                    label_conflict_count += 1
                    conflict_found = True
                    review_queue.append(
                        {
                            "raw_path": str(item["path"]),
                            "conflict_with": prev_rec.raw_path,
                            "reason": "near_duplicate_label_conflict",
                            "sha256": sha256,
                        }
                    )
                    break
                group_id = prev_rec.group_id
                review_status = "near_dup_grouped"
                break

        if conflict_found:
            quarantine.append(
                {
                    "raw_path": str(item["path"]),
                    "source": item["source"],
                    "source_label": item["source_label"],
                    "reason": "near_duplicate_label_conflict",
                    "sha256": sha256,
                }
            )
            continue

        sample_id = f"lg_{idx:06d}_{sha256[:8]}"
        clean_rel = Path(item["source"]) / f"{sample_id}.jpg"
        clean_abs = CLEANED_DIR / clean_rel
        clean_abs.parent.mkdir(parents=True, exist_ok=True)
        if not clean_abs.exists():
            img.save(clean_abs, format="JPEG", quality=95)

        rec = SampleRecord(
            sample_id=sample_id,
            path=str(clean_abs.relative_to(ROOT_DIR)).replace("\\", "/"),
            raw_path=str(item["path"].relative_to(ROOT_DIR)).replace("\\", "/")
            if item["path"].is_relative_to(ROOT_DIR)
            else str(item["path"]),
            source=item["source"],
            source_revision=item["source_revision"],
            source_label=item["source_label"],
            canonical_label=item["canonical_label"],
            leaf_label=item["leaf_label"],
            disease_label=item["disease_label"],
            group_id=group_id,
            split=item["initial_split"],
            review_status=review_status,
            sha256=sha256,
            phash=phash,
            width=img.width,
            height=img.height,
            is_hard_negative=item["is_hard_negative"],
        )
        seen_sha[sha256] = rec
        seen_phash.append((phash, rec))
        valid_records.append(rec)

    # Audit leakage against official PlantDoc test_field/test_ood: quarantine any non-test group overlapping test
    test_groups = {r.group_id for r in valid_records if r.split in {"test_field", "test_ood"}}
    leakage_quarantined = 0
    filtered_records: list[SampleRecord] = []
    for r in valid_records:
        if r.split not in {"test_field", "test_ood"} and r.group_id in test_groups:
            leakage_quarantined += 1
            quarantine.append(
                {
                    "raw_path": r.raw_path,
                    "source": r.source,
                    "source_label": r.source_label,
                    "reason": "cross_split_leakage_with_official_test",
                    "sha256": r.sha256,
                }
            )
        else:
            filtered_records.append(r)

    # Ensure transitive near-duplicate clusters share a single group_id before splitting
    cluster_near_duplicates(filtered_records, threshold=4)

    # Assign splits
    assign_group_splits(filtered_records, seed=seed)

    rng = random.Random(seed)
    # Assign pending_ood -> cal_ood (50%) / test_ood (50%) by group
    ood_groups = sorted({r.group_id for r in filtered_records if r.split == "pending_ood"})
    rng.shuffle(ood_groups)
    half_ood = len(ood_groups) // 2
    cal_ood_groups = set(ood_groups[:half_ood])
    for r in filtered_records:
        if r.split == "pending_ood":
            r.split = "cal_ood" if r.group_id in cal_ood_groups else "test_ood"

    # Assign pending_field_train -> train (70%) / val (15%) / cal (15%) by group
    # Including field samples in `cal` prevents studio-only threshold calibration bias.
    field_train_groups = sorted({r.group_id for r in filtered_records if r.split == "pending_field_train"})
    rng.shuffle(field_train_groups)
    cut_ft_train = int(round(0.70 * len(field_train_groups)))
    cut_ft_val = int(round(0.85 * len(field_train_groups)))
    ft_train_groups = set(field_train_groups[:cut_ft_train])
    ft_val_groups = set(field_train_groups[cut_ft_train:cut_ft_val])
    for r in filtered_records:
        if r.split == "pending_field_train":
            if r.group_id in ft_train_groups:
                r.split = "train"
            elif r.group_id in ft_val_groups:
                r.split = "val"
            else:
                r.split = "cal"

    # Write manifests
    manifest_csv = MANIFESTS_DIR / "manifest.csv"
    manifest_jsonl = MANIFESTS_DIR / "manifest.jsonl"
    fieldnames = list(SampleRecord.__dataclass_fields__.keys())
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in filtered_records:
            writer.writerow(asdict(r))

    with manifest_jsonl.open("w", encoding="utf-8") as f:
        for r in filtered_records:
            f.write(json.dumps(asdict(r)) + "\n")

    with (MANIFESTS_DIR / "quarantine.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["raw_path", "source", "source_label", "reason", "sha256"])
        writer.writeheader()
        writer.writerows(quarantine)

    with (MANIFESTS_DIR / "review_queue.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["raw_path", "conflict_with", "reason", "sha256"])
        writer.writeheader()
        writer.writerows(review_queue)

    # Summarize counts
    split_counts = Counter(r.split for r in filtered_records)
    class_by_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in filtered_records:
        class_by_split[r.split][r.canonical_label] += 1

    report = {
        "total_candidates": len(candidate_files),
        "total_clean_samples": len(filtered_records),
        "corrupt_or_invalid_quarantined": corrupt_count,
        "exact_duplicates_quarantined": exact_dup_count,
        "near_duplicates_grouped": near_dup_count,
        "label_conflicts_quarantined": label_conflict_count,
        "cross_split_leakage_quarantined": leakage_quarantined,
        "review_queue_count": len(review_queue),
        "split_counts": dict(split_counts),
        "class_by_split": {k: dict(v) for k, v in class_by_split.items()},
        "download_summary": download_summary,
    }
    (REPORTS_DIR / "data_cleaning_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# LeafGuard AI — Data Cleaning & Preparation Report",
        "",
        f"- **Total candidate files:** {report['total_candidates']}",
        f"- **Total clean samples:** {report['total_clean_samples']}",
        f"- **Corrupt / invalid quarantined:** {corrupt_count}",
        f"- **Exact duplicates quarantined:** {exact_dup_count}",
        f"- **Near duplicates grouped:** {near_dup_count}",
        f"- **Label conflicts quarantined:** {label_conflict_count}",
        f"- **Cross-split leakage quarantined:** {leakage_quarantined}",
        "",
        "## Split Counts",
    ]
    for sp, cnt in sorted(split_counts.items()):
        md_lines.append(f"- `{sp}`: {cnt}")
    md_lines.append("")
    md_lines.append("## Class Counts by Split")
    for sp, cmap in sorted(class_by_split.items()):
        md_lines.append(f"### `{sp}`")
        for cls_name, cnt in sorted(cmap.items()):
            md_lines.append(f"- `{cls_name}`: {cnt}")
    (REPORTS_DIR / "data_cleaning_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Clean samples: {len(filtered_records)}, Quarantined: {len(quarantine)}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and clean LeafGuard AI datasets.")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading and process existing raw data.")
    parser.add_argument("--max-pv-per-class", type=int, default=220)
    parser.add_argument("--max-ood-per-class", type=int, default=50)
    parser.add_argument("--max-coco-ordinary", type=int, default=450)
    parser.add_argument("--max-coco-hard", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_datasets(
        skip_download=args.skip_download,
        max_pv_per_class=args.max_pv_per_class,
        max_ood_per_class=args.max_ood_per_class,
        max_coco_ordinary=args.max_coco_ordinary,
        max_coco_hard=args.max_coco_hard,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
