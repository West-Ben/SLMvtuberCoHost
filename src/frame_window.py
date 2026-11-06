"""
frame_window.py — window frame selection for obs_bridge GET /window.

Split out of obs_bridge.py (which parses argv and opens audio devices at
import) so it can be unit-tested. Three steps, only the first under _lock:

  snapshot(ring, lock, seconds, now)   copy (ts, b64) refs under the lock, release
  select_frames(entries, min, max)     motion-driven thinning, outside the lock
  save_frames(selected, ...)           downscale + write JPEGs, outside the lock
  save_crops(selected, saved, ...)     vision-memory region crops + tiles from the
                                       FULL-RES ring frames (before downscale), outside the lock
"""

import base64
import io
import threading
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

MOTION_THRESHOLD = 8.0   # default; obs_bridge passes config.VISION_MOTION_THRESHOLD


def snapshot(ring, lock: threading.Lock, seconds: float, now: float) -> list[tuple[float, str]]:
    """[(ts, b64)] oldest-first for frames in the last `seconds`. Holds lock only to copy."""
    cutoff = now - seconds
    with lock:
        return [(s["timestamp"], s["b64"]) for s in ring if s.get("b64") and s["timestamp"] >= cutoff]


def signature(b64: str):
    """32×32 grayscale array for motion / near-duplicate checks; None if undecodable."""
    try:
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L").resize((32, 32))
        return np.asarray(img, dtype=np.float32)
    except Exception:
        return None


def _evenly(items: list, k: int) -> list:
    if k >= len(items):
        return list(items)
    if k <= 1:
        return [items[-1]]
    idx = sorted({round(i * (len(items) - 1) / (k - 1)) for i in range(k)})
    return [items[i] for i in idx]


def select_frames(
    entries: list[tuple[float, str]],
    min_frames: int,
    max_frames: int,
    threshold: float = MOTION_THRESHOLD,
) -> list[tuple[float, str]]:
    """
    Motion-driven thinning, oldest-first in and out. Keeps the oldest and newest
    frame plus every frame that changed > threshold from the last kept frame.
    A static scene thins toward min_frames; never fewer than min(min_frames, len).
    """
    if not entries:
        return []
    sigs = [signature(b) for _, b in entries]
    keep = [0]
    for i in range(1, len(entries)):
        a, b = sigs[keep[-1]], sigs[i]
        if a is None or b is None or float(np.abs(a - b).mean()) > threshold:
            keep.append(i)
    if keep[-1] != len(entries) - 1:
        keep.append(len(entries) - 1)

    if len(keep) < min_frames:
        extra = [i for i in _evenly(list(range(len(entries))), min_frames) if i not in keep]
        keep = sorted(set(keep) | set(extra[: min_frames - len(keep)]))
        if len(keep) < min(min_frames, len(entries)):
            keep = _evenly(list(range(len(entries))), min_frames)
    if len(keep) > max_frames:
        keep = _evenly(keep, max_frames)
    return [entries[i] for i in keep]


def downscale_jpeg(b64: str, width: int, quality: int = 80) -> bytes:
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def save_frames(
    selected: list[tuple[float, str]],
    imagelog_dir: Path,
    width: int,
    window_id: str | None = None,
    now: float | None = None,
) -> dict:
    """
    Downscale and write frames to imagelog/YYYY-MM-DD/w-<window_id>/fNN.jpg.
    Returns {"window_id", "frames": [{"id", "path", "t"}]} where path is
    relative to imagelog_dir's parent (the repo root), posix-style.
    """
    window_id = window_id or uuid.uuid4().hex[:12]
    day = datetime.fromtimestamp(now or (selected[-1][0] if selected else 0)).strftime("%Y-%m-%d")
    rel_dir = Path(imagelog_dir.name) / day / f"w-{window_id}"
    out_dir = imagelog_dir.parent / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, (ts, b64) in enumerate(selected, 1):
        name = f"f{i:02d}.jpg"
        (out_dir / name).write_bytes(downscale_jpeg(b64, width))
        frames.append({"id": f"{window_id}-{i:02d}", "path": (rel_dir / name).as_posix(), "t": ts})
    return {"window_id": window_id, "frames": frames}


def _decode(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def save_crops(
    selected: list[tuple[float, str]],
    saved: dict,
    imagelog_dir: Path,
    regions: dict | None = None,
    grid: str = "3x2",
    overlap: float = 0.15,
    which: str = "mid",
    sources: dict[str, str] | None = None,
    quality: int = 85,
) -> list[dict]:
    """
    Region crops + overlapping tiles of the full-res frames save_frames() just
    wrote, into <window dir>/crops/NN-<name>.jpg. which="mid" crops only the
    representative (middle) frame — vision_memory.mid_frame's rule — "all"
    every sampled frame. sources: {"avatar": b64} whole-source captures (an
    OBS source) that replace the same-named bbox region.

    Returns [{"id", "path", "frame_id", "frame_path", "region", "bbox", "t"}];
    bbox is (x0, y0, x1, y1) in source-frame pixels.
    """
    import vision_memory   # crop geometry (pure; heavy deps are lazy)

    frames = saved.get("frames") or []
    if not frames or len(frames) != len(selected):
        return []
    picks = range(len(frames)) if which == "all" else [len(frames) // 2]
    rel_dir = Path(frames[0]["path"]).parent / "crops"
    out_dir = imagelog_dir.parent / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    window_id = saved.get("window_id") or ""
    sources = sources or {}
    crops = []

    def _write(img: Image.Image, idx: int, spec: dict, frame: dict, ts: float):
        name = f"{idx + 1:02d}-{spec['name']}.jpg"
        img.save(out_dir / name, format="JPEG", quality=quality)
        crops.append({"id": f"{window_id}-{idx + 1:02d}-{spec['name']}", "path": (rel_dir / name).as_posix(),
                      "frame_id": frame["id"], "frame_path": frame["path"], "region": spec["region"],
                      "bbox": list(spec["bbox"]), "t": ts})

    for idx in picks:
        ts, b64 = selected[idx]
        img = _decode(b64)
        specs = vision_memory.crop_specs(img.width, img.height, regions, grid, overlap,
                                         skip_regions=tuple(sources))
        for spec in specs:
            _write(img.crop(spec["bbox"]), idx, spec, frames[idx], ts)
    mid = len(frames) // 2
    for name, b64 in sources.items():
        try:
            src = _decode(b64)
        except Exception:
            continue
        _write(src, mid, {"name": name, "region": name, "bbox": (0, 0, src.width, src.height)},
               frames[mid], selected[mid][0])
    return crops
