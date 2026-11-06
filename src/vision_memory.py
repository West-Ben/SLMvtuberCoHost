"""
vision_memory.py — image-similarity memory ("vision memory").

Rachel recalls visually similar past moments and named visual exemplars
("rachel_beret", a game character) by nearest-neighbour search over image
embeddings. Whole 1280×720 frames are too coarse, so REGIONS are embedded too:
named fixed crops from vision_regions.json plus overlapping tiles.

  crops       tile_boxes / load_regions / region_boxes / crop_specs   (pure)
  model       ensure_model (local first, else snapshot_download, fallback id),
              open_embedder → Embedder (SigLIP2, L2-normalised, fp16 on CUDA)
  store       Store — Chroma PersistentClient at VMEM_DB_PATH, cosine space,
              collections vmem_frames / vmem_crops / vmem_exemplars; model id +
              dim live in collection metadata and a mismatch DISABLES the
              collection (never mixes vectors) until `reindex`
  service     VisionMemoryService — hosted by server.py: background model
              load, bounded drop-oldest ingest queue, one worker, query
  dedupe      near_dupe_clusters (reviewer, behind VMEM_DEDUPE)

The only network I/O is ensure_model's weight download from the Hub (not the
inference endpoint). torch / transformers / chromadb are imported lazily so
obs_bridge (crop helpers via frame_window) stays light.

vmem_exemplars is only written by `promote` / `add-exemplar` (human approval,
like persona/ledger_pending.jsonl) — never automatically.

CLI (PYTHONPATH=src, from the repo root):
  python -m vision_memory fetch-model
  python -m vision_memory stats
  python -m vision_memory query <image> [--collection X] [--k N]
  python -m vision_memory promote <crop_id> --label rachel_beret [--notes ...] [--min-sim 0.85]
  python -m vision_memory add-exemplar <image_path> --label ... [--notes ...] [--min-sim ...]
  python -m vision_memory backfill --date YYYY-MM-DD
  python -m vision_memory reindex
Write commands (promote, add-exemplar, backfill, reindex) open the DB directly
and refuse while server.py's vision memory is running — stop server.py first.
"""

import argparse
import json
import logging
import shutil
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

from config import (
    HF_TOKEN, REPO_ROOT, IMAGELOG_DIR, ROWS_DIR, TTS_SPEAK_PORT,
    VMEM_MODEL, VMEM_MODEL_FALLBACK, VMEM_MODEL_DIR, VMEM_MODEL_REVISION, VMEM_DB_PATH,
    VMEM_REGIONS_PATH, VMEM_TILE_GRID, VMEM_TILE_OVERLAP, VMEM_TOP_K, VMEM_QUEUE_MAX,
)

log = logging.getLogger("vmem")

FRAMES, CROPS, EXEMPLARS = "vmem_frames", "vmem_crops", "vmem_exemplars"
COLLECTIONS = (FRAMES, CROPS, EXEMPLARS)
# Only what an image embedder needs (skips pytorch_model.bin / flax / tf copies).
MODEL_FILES = ["*.json", "*.safetensors"]
EMBED_BATCH = 8           # small batches: a /synth arriving mid-ingest waits at most one batch
GPU_WAIT_S = 0.05


# ─── Crops (pure) ─────────────────────────────────────────

def parse_grid(grid: str) -> tuple[int, int]:
    """'3x2' → (cols, rows)."""
    cols, rows = (int(v) for v in str(grid).lower().split("x"))
    if cols < 1 or rows < 1:
        raise ValueError(f"bad tile grid {grid!r}")
    return cols, rows


def _spans(length: int, n: int, overlap: float) -> list[tuple[int, int]]:
    """n spans covering [0, length) with `overlap` (fraction of a span) shared between neighbours."""
    if n == 1:
        return [(0, length)]
    size = length / (n - (n - 1) * overlap)
    stride = size * (1 - overlap)
    out = []
    for i in range(n):
        a = round(i * stride)
        b = length if i == n - 1 else min(length, round(i * stride + size))
        out.append((a, b))
    return out


def tile_boxes(width: int, height: int, cols: int = 3, rows: int = 2,
               overlap: float = 0.15) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles, row-major, as (x0, y0, x1, y1) in source-frame pixels; edge tiles end on the frame edge."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    xs, ys = _spans(width, cols, overlap), _spans(height, rows, overlap)
    return [(x0, y0, x1, y1) for (y0, y1) in ys for (x0, x1) in xs]


def load_regions(path: Path | str | None = None) -> dict[str, tuple[float, float, float, float]]:
    """
    vision_regions.json: {"avatar": {"x": .72, "y": .55, "w": .26, "h": .45}, ...}
    (normalised 0–1; a list [x, y, w, h] also works). Missing / empty / invalid
    file → {} (tiles only). Invalid entries are skipped with a warning.
    """
    p = Path(path or VMEM_REGIONS_PATH)
    try:
        raw = json.loads(p.read_text(encoding="utf-8")) if p.exists() and p.stat().st_size else {}
    except Exception as e:
        log.warning(f"[vmem] {p}: unreadable regions file ({e}) - tiles only")
        return {}
    out = {}
    for name, v in (raw.items() if isinstance(raw, dict) else []):
        if str(name).startswith("_"):
            continue      # "_comment" etc.
        try:
            x, y, w, h = (float(v[k]) for k in "xywh") if isinstance(v, dict) else (float(c) for c in v)
        except Exception:
            log.warning(f"[vmem] region {name!r}: expected x, y, w, h - skipped")
            continue
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1):
            log.warning(f"[vmem] region {name!r}: values must be normalised 0–1 - skipped")
            continue
        out[str(name)] = (x, y, w, h)
    return out


def region_boxes(regions: dict, width: int, height: int) -> dict[str, tuple[int, int, int, int]]:
    """Normalised (x, y, w, h) → pixel (x0, y0, x1, y1), clamped to the frame; empty boxes dropped."""
    out = {}
    for name, (x, y, w, h) in regions.items():
        x0, y0 = max(0, round(x * width)), max(0, round(y * height))
        x1, y1 = min(width, round((x + w) * width)), min(height, round((y + h) * height))
        if x1 > x0 and y1 > y0:
            out[name] = (x0, y0, x1, y1)
    return out


def crop_specs(width: int, height: int, regions: dict | None = None,
               grid: str = VMEM_TILE_GRID, overlap: float = VMEM_TILE_OVERLAP,
               skip_regions: tuple[str, ...] = ()) -> list[dict]:
    """[{"name", "region", "bbox"}]: named regions first, then tiles (region "tile", name "t<row><col>")."""
    specs = [{"name": n, "region": n, "bbox": b}
             for n, b in region_boxes(regions or {}, width, height).items() if n not in skip_regions]
    cols, rows = parse_grid(grid)
    for i, b in enumerate(tile_boxes(width, height, cols, rows, overlap)):
        specs.append({"name": f"t{i // cols}{i % cols}", "region": "tile", "bbox": b})
    return specs


def bbox_str(b) -> str:
    return ",".join(str(int(v)) for v in b)


# ─── Model provisioning ───────────────────────────────────

def _complete(p: Path) -> bool:
    return ((p / "config.json").exists() and (p / "preprocessor_config.json").exists()
            and any(p.glob("*.safetensors")))


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def _sd():
    from huggingface_hub import snapshot_download
    return snapshot_download


REVISION_MARKER = ".vmem_revision"


def local_dir_for(repo_id: str, model_dir: Path | str = VMEM_MODEL_DIR) -> Path:
    """
    Plain-file copy at VMEM_MODEL_DIR/<owner>--<name>. local_dir mode, not the
    HF cache layout: the cache links snapshot files with symlinks, which fail on
    Windows drives/accounts without symlink support (WinError 1).
    """
    return Path(model_dir) / repo_id.replace("/", "--")


def find_local(repo_id: str, model_dir: Path | str = VMEM_MODEL_DIR, revision: str | None = None,
               snapshot_download=None) -> Path | None:
    """A complete local copy in VMEM_MODEL_DIR, else the default HF cache — no network call."""
    p = local_dir_for(repo_id, model_dir)
    if _complete(p):
        pinned = (p / REVISION_MARKER).read_text().strip() if (p / REVISION_MARKER).exists() else None
        if revision is None or pinned == revision:
            return p
    try:
        sd = snapshot_download or _sd()
        p = Path(sd(repo_id, revision=revision, local_files_only=True, allow_patterns=MODEL_FILES))
        return p if _complete(p) else None
    except Exception:
        return None


def ensure_model(repo_id: str = VMEM_MODEL, model_dir: Path | str = VMEM_MODEL_DIR,
                 revision: str | None = VMEM_MODEL_REVISION, download: bool = True,
                 snapshot_download=None) -> dict | None:
    """
    {"model_id", "path", "downloaded", "size_bytes"} for a complete local copy
    of repo_id, downloading it into model_dir if absent (public model — HF_TOKEN
    only if set). None if absent and download=False. Raises on download failure.
    """
    sd = snapshot_download or _sd()
    p = find_local(repo_id, model_dir, revision, sd)
    if p is not None:
        return {"model_id": repo_id, "path": p, "downloaded": False, "size_bytes": dir_size(p)}
    if not download:
        return None
    p = local_dir_for(repo_id, model_dir)
    p.mkdir(parents=True, exist_ok=True)
    log.info(f"[vmem] downloading {repo_id}{'@' + revision if revision else ''} -> {p} ...")
    t0 = time.time()
    sd(repo_id, local_dir=str(p), revision=revision, token=HF_TOKEN or None, allow_patterns=MODEL_FILES)
    if revision:
        (p / REVISION_MARKER).write_text(revision)
    if not _complete(p):
        raise RuntimeError(f"{repo_id}: download incomplete (need config.json, preprocessor_config.json, *.safetensors)")
    size = dir_size(p)
    log.info(f"[vmem] downloaded {repo_id}: {size / 2**20:.0f} MiB in {time.time() - t0:.0f}s")
    return {"model_id": repo_id, "path": p, "downloaded": True, "size_bytes": size}


def model_downloadable(repo_id: str = VMEM_MODEL, revision: str | None = VMEM_MODEL_REVISION) -> bool:
    """HEAD request on config.json — no download."""
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url
        get_hf_file_metadata(hf_hub_url(repo_id, "config.json", revision=revision),
                             token=HF_TOKEN or None, timeout=5)
        return True
    except Exception:
        return False


class Embedder:
    """SigLIP / SigLIP2 image tower → np.float32 [N, dim], L2-normalised. fp16 on CUDA, fp32 on CPU."""

    def __init__(self, path: Path | str, model_id: str, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(str(path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(path), local_files_only=True).to(self.device, self.dtype).eval()
        self.dim = int(self.embed([Image.new("RGB", (64, 64))]).shape[1])

    def embed(self, images: list) -> np.ndarray:
        import torch
        out = []
        for i in range(0, len(images), EMBED_BATCH):
            batch = [im.convert("RGB") for im in images[i:i + EMBED_BATCH]]
            px = self.processor(images=batch, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
            with torch.inference_mode():
                f = self.model.get_image_features(pixel_values=px)
            if not isinstance(f, torch.Tensor):   # newer transformers return a ModelOutput
                f = f.image_embeds if getattr(f, "image_embeds", None) is not None else f.pooler_output
            out.append(f.float().cpu().numpy())
        return normalize(np.concatenate(out) if out else np.zeros((0, 0), np.float32))


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.size == 0:
        return v
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def open_embedder(primary: str = VMEM_MODEL, fallback: str = VMEM_MODEL_FALLBACK,
                  model_dir: Path | str = VMEM_MODEL_DIR, revision: str | None = VMEM_MODEL_REVISION,
                  download: bool = True, loader=Embedder, snapshot_download=None) -> tuple[object | None, dict]:
    """
    (embedder | None, status). Tries the primary id, then the fallback. Never
    raises: both failing → (None, {"state": "unavailable", "error": ...}).
    """
    errors = []
    for repo_id, rev in ((primary, revision), (fallback, None)):
        if not repo_id:
            continue
        try:
            info = ensure_model(repo_id, model_dir, rev, download, snapshot_download)
            if info is None:
                errors.append(f"{repo_id}: not on disk")
                continue
            emb = loader(info["path"], repo_id)
            return emb, {"state": "ready", "model_id": repo_id, "dim": emb.dim, "path": str(info["path"]),
                         "size_bytes": info["size_bytes"], "downloaded": info["downloaded"],
                         "fallback": repo_id != primary}
        except Exception as e:
            errors.append(f"{repo_id}: {e.__class__.__name__}: {e}")
    return None, {"state": "unavailable", "error": "; ".join(errors)}


# ─── Store (Chroma, cosine) ───────────────────────────────

def clean_meta(meta: dict) -> dict:
    """Chroma metadata: str/int/float/bool only — None dropped, bbox/sequences → 'x0,y0,x1,y1' / JSON."""
    out = {}
    for k, v in meta.items():
        if v is None:
            continue
        if k == "bbox" and isinstance(v, (list, tuple)):
            v = bbox_str(v)
        elif isinstance(v, (list, tuple, dict)):
            v = json.dumps(v)
        elif isinstance(v, np.generic):
            v = v.item()
        out[k] = v
    return out


def build_where(exclude_session: str | None = None, exclude_after_ts: float | None = None) -> dict | None:
    """
    Exclusion filter for frames/crops. Both → drop that session's records newer
    than exclude_after_ts; only a session → drop the whole session; only a ts →
    drop everything newer.
    """
    if exclude_session and exclude_after_ts is not None:
        return {"$or": [{"session_id": {"$ne": exclude_session}}, {"ts": {"$lte": float(exclude_after_ts)}}]}
    if exclude_session:
        return {"session_id": {"$ne": exclude_session}}
    if exclude_after_ts is not None:
        return {"ts": {"$lte": float(exclude_after_ts)}}
    return None


class Store:
    """
    Three Chroma collections at db_path (separate from memory.py's text memory).
    model_id/dim None = adopt whatever existing collections say (CLI ops that
    copy stored vectors). A collection created under another model/dim is
    disabled, never mixed into.
    """

    def __init__(self, db_path: Path | str = VMEM_DB_PATH, model_id: str | None = None,
                 dim: int | None = None, client=None):
        if client is None:
            import chromadb
            from chromadb.config import Settings
            client = chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))
        self.client, self.db_path = client, Path(db_path)
        self.cols: dict = {}
        self.disabled: dict[str, str] = {}
        if model_id is None:
            model_id, dim = self._existing_model()
        self.model_id, self.dim = model_id, dim
        for name in COLLECTIONS:
            self._open(name)

    def _get(self, name: str):
        # embedding_function=None: we always pass vectors; Chroma's default ONNX text
        # embedder would need onnxruntime and download a model.
        return self.client.get_collection(name, embedding_function=None)

    def _existing_model(self) -> tuple[str | None, int | None]:
        for name in COLLECTIONS:
            try:
                meta = self._get(name).metadata or {}
            except Exception:
                continue
            if meta.get("model_id"):
                return meta["model_id"], int(meta["dim"])
        return None, None

    def _open(self, name: str):
        try:
            col = self._get(name)
        except Exception:
            if self.model_id is None:
                self.disabled[name] = "no model loaded and the collection does not exist"
                return
            col = self.client.create_collection(
                name, metadata={"hnsw:space": "cosine", "model_id": self.model_id, "dim": int(self.dim)},
                embedding_function=None)
        meta = col.metadata or {}
        if meta.get("model_id") != self.model_id or int(meta.get("dim", -1)) != int(self.dim or -1):
            reason = (f"collection built with {meta.get('model_id')} (dim {meta.get('dim')}), "
                      f"loaded model is {self.model_id} (dim {self.dim})")
            log.error(f"[vmem] {name} disabled: {reason} - run `python -m vision_memory reindex`")
            self.disabled[name] = reason
            return
        self.cols[name] = col

    def available(self, name: str) -> bool:
        return name in self.cols

    def upsert(self, name: str, ids: list[str], vectors: np.ndarray, metadatas: list[dict]):
        if not self.available(name):
            raise RuntimeError(f"{name} unavailable: {self.disabled.get(name)}")
        if len(ids) == 0:
            return
        if vectors.shape[1] != self.dim:
            raise ValueError(f"vector dim {vectors.shape[1]} != collection dim {self.dim}")
        self.cols[name].upsert(ids=list(ids), embeddings=[v.tolist() for v in vectors],
                               metadatas=[clean_meta(m) for m in metadatas])

    def query(self, name: str, vector: np.ndarray, k: int, where: dict | None = None,
              min_sim: float = -1.0) -> list[dict]:
        """[{id, sim, metadata}] best first; sim = cosine similarity (1 − Chroma cosine distance)."""
        if not self.available(name):
            return []
        col = self.cols[name]
        n = col.count()
        if n == 0 or k <= 0:
            return []
        try:
            res = col.query(query_embeddings=[np.asarray(vector, np.float32).tolist()], n_results=min(k, n),
                            where=where, include=["metadatas", "distances"])
        except Exception as e:
            # Chroma 0.4 raises when a where-filter leaves fewer than n_results candidates
            if where is None:
                raise
            log.debug(f"[vmem] filtered query on {name} fell back to post-filtering: {e}")
            return self._query_post_filter(col, vector, k, where, min_sim, n)
        hits = [{"id": i, "sim": round(1.0 - float(d), 6), "metadata": m or {}}
                for i, d, m in zip(res["ids"][0], res["distances"][0], res["metadatas"][0])]
        return [h for h in hits if h["sim"] >= min_sim]

    def _query_post_filter(self, col, vector, k, where, min_sim, n) -> list[dict]:
        res = col.query(query_embeddings=[np.asarray(vector, np.float32).tolist()], n_results=n,
                        include=["metadatas", "distances"])
        hits = [{"id": i, "sim": round(1.0 - float(d), 6), "metadata": m or {}}
                for i, d, m in zip(res["ids"][0], res["distances"][0], res["metadatas"][0])]
        return [h for h in hits if h["sim"] >= min_sim and _matches(h["metadata"], where)][:k]

    def get(self, name: str, ids: list[str] | None = None, embeddings: bool = False) -> dict:
        col = self.cols.get(name) or self._get(name)
        include = ["metadatas", "embeddings"] if embeddings else ["metadatas"]
        return col.get(ids=ids, include=include)

    def count(self, name: str) -> int | None:
        try:
            return (self.cols.get(name) or self._get(name)).count()
        except Exception:
            return None

    def reset_collection(self, name: str):
        """Drop and recreate under the current model (reindex)."""
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
        self.disabled.pop(name, None)
        self.cols.pop(name, None)
        self._open(name)

    def stats(self) -> dict:
        return {"model_id": self.model_id, "dim": self.dim,
                "counts": {n: self.count(n) for n in COLLECTIONS}, "disabled": dict(self.disabled)}


def _matches(meta: dict, where: dict | None) -> bool:
    """Evaluate the subset of Chroma's where-grammar build_where produces."""
    if not where:
        return True
    if "$or" in where:
        return any(_matches(meta, w) for w in where["$or"])
    if "$and" in where:
        return all(_matches(meta, w) for w in where["$and"])
    (key, cond), = where.items()
    v = meta.get(key)
    if not isinstance(cond, dict):
        return v == cond
    (op, ref), = cond.items()
    if v is None:
        return False
    return {"$ne": v != ref, "$eq": v == ref, "$lt": v < ref, "$lte": v <= ref,
            "$gt": v > ref, "$gte": v >= ref}[op]


# ─── Paths ────────────────────────────────────────────────

def resolve(path: str | Path, root: Path = REPO_ROOT) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def rel(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def load_image(path: str | Path, root: Path = REPO_ROOT) -> Image.Image:
    with Image.open(resolve(path, root)) as im:
        return im.convert("RGB")


# ─── Records ──────────────────────────────────────────────

def mid_frame(frame_paths: list[str]) -> str | None:
    """The window's representative frame (the middle one) — same rule as frame_window.save_crops("mid")."""
    return frame_paths[len(frame_paths) // 2] if frame_paths else None


def window_records(payload: dict) -> tuple[list[tuple[str, str, dict]], list[tuple[str, str, dict]]]:
    """
    /vmem/ingest payload → ([(id, image_path, meta)] for vmem_frames, [...] for vmem_crops).
    Ids are the image's repo-relative path (stable across reindex).
    """
    meta = payload.get("meta") or {}
    base = {"window_id": payload.get("window_id") or "", "ts": float(meta.get("ts") or time.time()),
            "input_kind": meta.get("input_kind") or "", "game": meta.get("game") or "",
            "session_id": meta.get("session_id") or ""}
    frames = []
    fp = mid_frame(list(payload.get("frame_paths") or []))
    if fp:
        frames.append((fp, fp, {**base, "frame_path": fp, "region": "frame", "bbox": ""}))
    crops = []
    avatar = payload.get("avatar_state") or {}
    for c in payload.get("crop_paths") or []:
        c = c if isinstance(c, dict) else {"path": c}
        m = {**base, "frame_path": c.get("frame_path") or fp or "", "region": c.get("region") or "tile",
             "bbox": c.get("bbox") or ""}
        if m["region"] == "avatar":
            m.update({f"avatar_{k}": v for k, v in avatar.items() if v is not None})
        crops.append((c["path"], c["path"], m))
    return frames, crops


# ─── Service (hosted by server.py) ────────────────────────

class VisionMemoryService:
    """
    Background model load + one ingest worker + query. Never raises into the
    caller: while loading, ingest queues (bounded, drop-oldest) and query
    returns {"ready": False}; if the model can't be loaded, vision memory is
    "unavailable" and everything else keeps running.

      gpu_idle()      → False while TTS is generating; ingest waits (queries don't)
      avatar_state()  → current Warudo state, stamped on avatar crops at ingest time
    """

    def __init__(self, db_path: Path | str = VMEM_DB_PATH, queue_max: int = VMEM_QUEUE_MAX,
                 gpu_idle=lambda: True, avatar_state=lambda: {}, root: Path = REPO_ROOT,
                 open_embedder_fn=open_embedder, store_factory=Store):
        self.db_path, self.root = Path(db_path), root
        self.gpu_idle, self.avatar_state = gpu_idle, avatar_state
        self._open_embedder, self._store_factory = open_embedder_fn, store_factory
        self.state = "loading"
        self.status: dict = {"state": "loading"}
        self.embedder = None
        self.store: Store | None = None
        self._q: deque = deque()
        self._queue_max = queue_max
        self._cv = threading.Condition()
        self._embed_lock = threading.Lock()   # one forward pass at a time (worker batch vs. query)
        self.counters = {"queued": 0, "dropped": 0, "processed": 0, "records": 0, "errors": 0,
                         "rejected_unavailable": 0, "queries": 0}
        self._thread: threading.Thread | None = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="vmem-worker", daemon=True)
        self._thread.start()
        return self

    # ── load + worker ─────────────────────────────────────
    def _load(self):
        try:
            emb, status = self._open_embedder()
            if emb is None:
                log.warning(f"[vmem] vision memory unavailable - {status.get('error')}")
                self.state, self.status = "unavailable", status
                return
            self.store = self._store_factory(self.db_path, emb.model_id, emb.dim)
            self.embedder, self.status, self.state = emb, status, "ready"
            log.info(f"[vmem] ready: {emb.model_id} dim={emb.dim} db={self.db_path} "
                     f"{self.store.stats()['counts']}")
        except Exception as e:
            log.warning(f"[vmem] vision memory unavailable - {e.__class__.__name__}: {e}")
            self.state, self.status = "unavailable", {"state": "unavailable", "error": str(e)}

    def _run(self):
        self._load()
        if self.state != "ready":
            with self._cv:
                self._q.clear()
            return
        while True:
            with self._cv:
                while not self._q:
                    self._cv.wait()
                item = self._q.popleft()
            try:
                self.process(item)
                self.counters["processed"] += 1
            except Exception as e:
                self.counters["errors"] += 1
                log.warning(f"[vmem] ingest {item.get('window_id')} failed: {e}")

    def _wait_gpu(self):
        while not self.gpu_idle():
            time.sleep(GPU_WAIT_S)

    def _embed(self, images: list, wait_gpu: bool) -> np.ndarray:
        out = []
        for i in range(0, len(images), EMBED_BATCH):
            if wait_gpu:
                self._wait_gpu()
            with self._embed_lock:
                out.append(self.embedder.embed(images[i:i + EMBED_BATCH]))
        return np.concatenate(out) if out else np.zeros((0, self.embedder.dim), np.float32)

    def _add(self, name: str, records: list[tuple[str, str, dict]]):
        if not records or not self.store.available(name):
            return
        ok, imgs = [], []
        for rid, path, meta in records:
            try:
                imgs.append(load_image(path, self.root))
                ok.append((rid, meta))
            except Exception as e:
                log.debug(f"[vmem] skip {path}: {e}")
        if not ok:
            return
        vecs = self._embed(imgs, wait_gpu=True)
        self.store.upsert(name, [r for r, _ in ok], vecs, [m for _, m in ok])
        self.counters["records"] += len(ok)

    def process(self, item: dict):
        frames, crops = window_records(item)
        self._add(FRAMES, frames)
        self._add(CROPS, crops)

    # ── HTTP-facing API ───────────────────────────────────
    def ingest(self, payload: dict) -> dict:
        if self.state == "unavailable":
            self.counters["rejected_unavailable"] += 1
            return {"queued": False, "ready": False, "state": self.state}
        item = dict(payload)
        try:
            item["avatar_state"] = dict(self.avatar_state() or {})
        except Exception:
            item["avatar_state"] = {}
        with self._cv:
            if len(self._q) >= self._queue_max:
                self._q.popleft()
                self.counters["dropped"] += 1
            self._q.append(item)
            self.counters["queued"] += 1
            self._cv.notify()
            depth = len(self._q)
        return {"queued": True, "ready": self.state == "ready", "depth": depth}

    def query(self, body: dict) -> dict:
        if self.state != "ready":
            return {"ready": False, "state": self.state, "results": []}
        self.counters["queries"] += 1
        paths = list(body.get("image_paths") or [])
        for key in ("image_path", "crop_path"):
            if body.get(key):
                paths.append(body[key])
        if not paths:
            return {"ready": True, "results": [], "error": "image_path, crop_path or image_paths required"}
        collections = body.get("collections") or [body.get("collection") or FRAMES]
        k = int(body.get("k", VMEM_TOP_K))
        min_sim = float(body.get("min_sim", -1.0))
        where = build_where(body.get("exclude_session"), body.get("exclude_after_ts"))
        imgs, used = [], []
        for p in paths:
            try:
                imgs.append(load_image(p, self.root))
                used.append(p)
            except Exception:
                continue
        if not imgs:
            return {"ready": True, "results": [], "error": "no readable query image"}
        vecs = self._embed(imgs, wait_gpu=False)
        return {"ready": True, "results": search(self.store, vecs, used, collections, k, min_sim, where)}

    def stats(self) -> dict:
        with self._cv:
            depth = len(self._q)
        out = {"ready": self.state == "ready", "state": self.state, "model_id": self.status.get("model_id"),
               "dim": self.status.get("dim"), "fallback": self.status.get("fallback"),
               "error": self.status.get("error"), "queue_depth": depth, "queue_max": self._queue_max,
               **self.counters}
        if self.store is not None:
            s = self.store.stats()
            out.update(counts=s["counts"], disabled=s["disabled"])
        return out


def search(store: Store, vecs: np.ndarray, paths: list[str], collections: list[str], k: int,
           min_sim: float, where: dict | None) -> list[dict]:
    """
    Merge hits for several query images per collection (best sim per id), top k
    each. Exemplars ignore the session/ts filter and use their own min_sim when
    they have one.
    """
    results = []
    for name in collections:
        best: dict[str, dict] = {}
        for p, v in zip(paths, vecs):
            for h in store.query(name, v, k, None if name == EXEMPLARS else where):
                thr = float(h["metadata"].get("min_sim", min_sim)) if name == EXEMPLARS else min_sim
                if h["sim"] < thr:
                    continue
                if h["id"] not in best or h["sim"] > best[h["id"]]["sim"]:
                    best[h["id"]] = {**h, "collection": name, "query_path": p}
        results += sorted(best.values(), key=lambda h: -h["sim"])[:k]
    return results


# ─── Dedupe helper (reviewer, behind VMEM_DEDUPE) ─────────

def near_dupe_clusters(frame_paths: list[str], sim: float = 0.95, embedder=None,
                       root: Path = REPO_ROOT) -> list[int]:
    """
    Cluster id per path (greedy, first member is the cluster's representative):
    paths whose embeddings have cosine ≥ sim share an id. Unreadable images get
    their own cluster. Loads the embedder from disk/Hub if none is given.
    """
    if embedder is None:
        embedder, status = open_embedder()
        if embedder is None:
            raise RuntimeError(f"vision memory unavailable: {status.get('error')}")
    labels = [-1] * len(frame_paths)
    idx, imgs = [], []
    for i, p in enumerate(frame_paths):
        try:
            imgs.append(load_image(p, root))
            idx.append(i)
        except Exception:
            pass
    vecs = embedder.embed(imgs) if imgs else np.zeros((0, 1), np.float32)
    reps: list[tuple[int, np.ndarray]] = []
    next_id = 0
    for i, v in zip(idx, vecs):
        for cid, rv in reps:
            if float(v @ rv) >= sim:
                labels[i] = cid
                break
        else:
            reps.append((next_id, v))
            labels[i] = next_id
            next_id += 1
    for i, lab in enumerate(labels):
        if lab == -1:
            labels[i] = next_id
            next_id += 1
    return labels


# ─── CLI ──────────────────────────────────────────────────

VMEM_HTTP = f"http://localhost:{TTS_SPEAK_PORT}"


def _server_stats(timeout: float = 0.5) -> dict | None:
    try:
        import requests
        r = requests.get(f"{VMEM_HTTP}/vmem/stats", timeout=timeout)
        return r.json() if r.ok else None
    except Exception:
        return None


def _require_server_down():
    if _server_stats() is not None:
        raise SystemExit("server.py's vision memory is running and holds the DB - stop server.py, then rerun.")


def _local_embedder():
    emb, status = open_embedder()
    if emb is None:
        raise SystemExit(f"vision memory unavailable: {status.get('error')}")
    print(f"model {status['model_id']} dim={status['dim']}{' (fallback)' if status.get('fallback') else ''}")
    return emb


def _cmd_fetch_model(a):
    emb, status = open_embedder()
    if emb is None:
        raise SystemExit(f"FAILED: {status.get('error')}")
    print(json.dumps({k: status[k] for k in ("model_id", "dim", "path", "size_bytes", "downloaded", "fallback")},
                     indent=2))


def _cmd_stats(a):
    s = _server_stats(timeout=2)
    if s is not None:
        print(json.dumps(s, indent=2))
        return
    print("(server.py not running - reading the DB directly)")
    print(json.dumps(Store(VMEM_DB_PATH).stats(), indent=2))


def _cmd_query(a):
    path = str(Path(a.image).resolve())
    if _server_stats() is not None:
        import requests
        r = requests.post(f"{VMEM_HTTP}/vmem/query",
                          json={"image_path": path, "collection": a.collection, "k": a.k}, timeout=30)
        print(json.dumps(r.json(), indent=2))
        return
    emb = _local_embedder()
    store = Store(VMEM_DB_PATH, emb.model_id, emb.dim)
    print(json.dumps(search(store, emb.embed([load_image(path)]), [path], [a.collection], a.k, -1.0, None),
                     indent=2))


def _exemplar_dir() -> Path:
    d = Path(VMEM_DB_PATH) / "exemplars"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _exemplar_meta(label: str, image: Path, notes: str | None, min_sim: float | None, **extra) -> dict:
    return {"label": label, "notes": notes or "", "image_path": rel(image), "frame_path": rel(image),
            "region": "exemplar", "bbox": "", "ts": time.time(), "window_id": "", "input_kind": "",
            "game": "", "session_id": "", **({"min_sim": float(min_sim)} if min_sim is not None else {}), **extra}


def _cmd_promote(a):
    _require_server_down()
    store = Store(VMEM_DB_PATH)
    if not store.available(CROPS) or not store.available(EXEMPLARS):
        raise SystemExit(f"collections unavailable: {store.disabled}")
    got = store.get(CROPS, ids=[a.crop_id], embeddings=True)
    if not got["ids"]:
        raise SystemExit(f"no crop {a.crop_id!r} in {CROPS}")
    src_meta = got["metadatas"][0] or {}
    src = resolve(a.crop_id)
    xid = f"x-{a.label}-{uuid.uuid4().hex[:6]}"
    dst = _exemplar_dir() / f"{xid}{src.suffix or '.jpg'}"
    shutil.copy2(src, dst)   # exemplars keep their own copy — prune never touches them
    meta = _exemplar_meta(a.label, dst, a.notes, a.min_sim, source_id=a.crop_id,
                          source_frame=src_meta.get("frame_path", ""), source_region=src_meta.get("region", ""))
    store.upsert(EXEMPLARS, [xid], np.asarray([got["embeddings"][0]], np.float32), [meta])
    print(f"promoted {a.crop_id} -> {xid} ({a.label}) {rel(dst)}")


def _cmd_add_exemplar(a):
    _require_server_down()
    src = Path(a.image_path)
    if not src.exists():
        raise SystemExit(f"{src}: not found")
    emb = _local_embedder()
    store = Store(VMEM_DB_PATH, emb.model_id, emb.dim)
    if not store.available(EXEMPLARS):
        raise SystemExit(f"{EXEMPLARS} unavailable: {store.disabled.get(EXEMPLARS)}")
    xid = f"x-{a.label}-{uuid.uuid4().hex[:6]}"
    dst = _exemplar_dir() / f"{xid}{src.suffix or '.jpg'}"
    shutil.copy2(src, dst)
    store.upsert(EXEMPLARS, [xid], emb.embed([load_image(dst)]), [_exemplar_meta(a.label, dst, a.notes, a.min_sim)])
    print(f"added {xid} ({a.label}) {rel(dst)}")


def _cmd_backfill(a):
    """Embed the middle (downscaled) frame of every imagelog window of a date into vmem_frames. No crops."""
    _require_server_down()
    day_dir = IMAGELOG_DIR / a.date
    wins = sorted(d for d in day_dir.glob("w-*") if d.is_dir())
    if not wins:
        raise SystemExit(f"no windows under {day_dir}")
    from training import row_prompt, training_logger
    rows = list(training_logger.iter_rows(ROWS_DIR, [a.date]))
    by_window = {r["window_id"]: r for r in rows}
    sessions = row_prompt.session_ids(rows) if rows else {}
    emb = _local_embedder()
    store = Store(VMEM_DB_PATH, emb.model_id, emb.dim)
    n = 0
    for w in wins:
        frames = sorted(p for p in w.glob("*.jpg"))
        if not frames:
            continue
        fp = rel(mid_frame(frames))
        wid = w.name[2:]
        row = by_window.get(wid) or {}
        meta = {"frame_path": fp, "window_id": wid, "ts": row.get("ts") or w.stat().st_mtime,
                "region": "frame", "bbox": "", "input_kind": row.get("input_kind", ""), "game": "",
                "session_id": sessions.get(row.get("id"), "") if row else ""}
        store.upsert(FRAMES, [fp], emb.embed([load_image(fp)]), [meta])
        n += 1
    print(f"backfilled {n} window frame(s) from {a.date} into {FRAMES}")


def _cmd_reindex(a):
    """Re-embed every stored record into fresh collections for the current model."""
    _require_server_down()
    emb = _local_embedder()
    old = Store(VMEM_DB_PATH)          # adopt existing metadata; no mixing
    dump = {}
    for name in COLLECTIONS:
        try:
            got = old.get(name)
        except Exception:
            continue
        dump[name] = list(zip(got["ids"], got["metadatas"]))
    backup = Path(VMEM_DB_PATH) / f"reindex-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    with backup.open("w", encoding="utf-8") as f:
        for name, recs in dump.items():
            for rid, meta in recs:
                f.write(json.dumps({"collection": name, "id": rid, "metadata": meta}) + "\n")
    store = Store(VMEM_DB_PATH, emb.model_id, emb.dim)
    for name in COLLECTIONS:
        store.reset_collection(name)
        recs = dump.get(name, [])
        kept, missing = 0, 0
        for i in range(0, len(recs), EMBED_BATCH):
            ok, imgs = [], []
            for rid, meta in recs[i:i + EMBED_BATCH]:
                src = (meta or {}).get("image_path") if name == EXEMPLARS else rid
                try:
                    imgs.append(load_image(src))
                    ok.append((rid, meta or {}))
                except Exception:
                    missing += 1
            if ok:
                store.upsert(name, [r for r, _ in ok], emb.embed(imgs), [m for _, m in ok])
                kept += len(ok)
        print(f"{name}: {kept} re-embedded, {missing} skipped (image missing)")
    print(f"metadata backup: {backup}")


def main(argv: list[str] | None = None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)    # one line per Hub request otherwise
    ap = argparse.ArgumentParser(prog="python -m vision_memory", description="Rachel vision memory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch-model", help="download/verify the embedder; print id, dim, path, size")
    sub.add_parser("stats")
    q = sub.add_parser("query")
    q.add_argument("image")
    q.add_argument("--collection", default=FRAMES, choices=COLLECTIONS)
    q.add_argument("--k", type=int, default=5)
    p = sub.add_parser("promote", help="copy a vmem_crops record into vmem_exemplars (human approval)")
    p.add_argument("crop_id")
    p.add_argument("--label", required=True)
    p.add_argument("--notes")
    p.add_argument("--min-sim", type=float)
    x = sub.add_parser("add-exemplar", help="add a hand-cropped reference image")
    x.add_argument("image_path")
    x.add_argument("--label", required=True)
    x.add_argument("--notes")
    x.add_argument("--min-sim", type=float)
    b = sub.add_parser("backfill", help="embed existing imagelog frames of a date (no crops)")
    b.add_argument("--date", required=True)
    sub.add_parser("reindex", help="re-embed all records for the current model")
    a = ap.parse_args(argv)
    {"fetch-model": _cmd_fetch_model, "stats": _cmd_stats, "query": _cmd_query, "promote": _cmd_promote,
     "add-exemplar": _cmd_add_exemplar, "backfill": _cmd_backfill, "reindex": _cmd_reindex}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
