"""vision_memory: crops, store, provisioning, service. No GPU, no download: stub embedder + mocked snapshot_download."""

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import vision_memory as vm

DIM = 4


class StubEmbedder:
    """Vector = normalised (mean R, G, B, 1) — solid colours embed predictably."""

    def __init__(self, model_id="stub/model", dim=DIM):
        self.model_id, self.dim = model_id, dim
        self.calls = 0

    def embed(self, images):
        self.calls += 1
        rows = []
        for im in images:
            r, g, b = np.asarray(im.convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(0) / 255
            rows.append([r, g, b, 1.0][: self.dim] + [0.0] * max(0, self.dim - 4))
        return vm.normalize(np.asarray(rows, np.float32))


def _img(path: Path, color, size=(64, 64)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return str(path)


# ─── Tiling ───────────────────────────────────────────────

def test_tile_grid_count_order_and_edges():
    boxes = vm.tile_boxes(1280, 720, 3, 2, 0.15)
    assert len(boxes) == 6
    assert boxes[0][:2] == (0, 0)
    assert boxes[2][2] == 1280 and boxes[5][2:] == (1280, 720)      # edge tiles end on the frame edge
    assert boxes[3][1] > 0 and boxes[3][0] == 0                      # row-major: 4th tile starts row 2
    assert all(x1 > x0 and y1 > y0 for x0, y0, x1, y1 in boxes)


def test_tile_overlap_and_size():
    cols = vm.tile_boxes(1000, 100, 3, 1, 0.2)
    w = 1000 / (3 - 2 * 0.2)                                         # tile width with 20% overlap
    for x0, _, x1, _ in cols:
        assert abs((x1 - x0) - w) <= 1
    assert abs((cols[0][2] - cols[1][0]) - 0.2 * w) <= 1             # neighbours share 20% of a tile
    assert vm.tile_boxes(640, 360, 1, 1, 0.15) == [(0, 0, 640, 360)]
    no_overlap = vm.tile_boxes(300, 200, 3, 2, 0.0)
    assert [b[0] for b in no_overlap[:3]] == [0, 100, 200]


def test_bad_grid_and_overlap_rejected():
    with pytest.raises(ValueError):
        vm.parse_grid("0x2")
    with pytest.raises(ValueError):
        vm.tile_boxes(10, 10, 2, 2, 1.0)
    assert vm.parse_grid("3x2") == (3, 2)


# ─── Regions ──────────────────────────────────────────────

def test_regions_normalised_to_pixels_and_clamped():
    boxes = vm.region_boxes({"avatar": (0.75, 0.5, 0.25, 0.5), "hud": (0.9, 0.9, 0.5, 0.5)}, 1280, 720)
    assert boxes["avatar"] == (960, 360, 1280, 720)
    assert boxes["hud"] == (1152, 648, 1280, 720)                    # clamped to the frame


def test_regions_file_missing_empty_invalid(tmp_path):
    assert vm.load_regions(tmp_path / "nope.json") == {}
    (tmp_path / "empty.json").write_text("")
    assert vm.load_regions(tmp_path / "empty.json") == {}
    (tmp_path / "bad.json").write_text("{not json")
    assert vm.load_regions(tmp_path / "bad.json") == {}
    (tmp_path / "r.json").write_text(json.dumps({
        "_comment": "ignored", "avatar": {"x": 0.7, "y": 0.5, "w": 0.3, "h": 0.5},
        "hud_portrait": [0.0, 0.8, 0.1, 0.2], "oops": {"x": 2, "y": 0, "w": 1, "h": 1}, "short": [0.1]}))
    assert vm.load_regions(tmp_path / "r.json") == {"avatar": (0.7, 0.5, 0.3, 0.5),
                                                    "hud_portrait": (0.0, 0.8, 0.1, 0.2)}


def test_crop_specs_regions_first_then_tiles_and_skip():
    specs = vm.crop_specs(1280, 720, {"avatar": (0.5, 0.5, 0.5, 0.5)}, "3x2", 0.15)
    assert specs[0] == {"name": "avatar", "region": "avatar", "bbox": (640, 360, 1280, 720)}
    assert [s["name"] for s in specs[1:]] == ["t00", "t01", "t02", "t10", "t11", "t12"]
    assert all(s["region"] == "tile" for s in specs[1:])
    assert [s["name"] for s in vm.crop_specs(100, 100, {"avatar": (0, 0, 1, 1)}, "1x1", 0,
                                             skip_regions=("avatar",))] == ["t00"]
    assert len(vm.crop_specs(100, 100, None, "2x2", 0.1)) == 4         # no regions = tiles only


# ─── Store ────────────────────────────────────────────────

@pytest.fixture
def store(tmp_path):
    return vm.Store(tmp_path / "db", "stub/model", DIM)


def _vec(*v):
    return vm.normalize(np.asarray([v], np.float32))


def test_store_round_trip_cosine_order_and_separate_collections(store):
    store.upsert(vm.FRAMES, ["a", "b", "c"],
                 np.concatenate([_vec(1, 0, 0, 0), _vec(0.9, 0.1, 0, 0), _vec(0, 1, 0, 0)]),
                 [{"ts": 1.0, "session_id": "s1", "bbox": (0, 0, 10, 10), "game": None}] * 3)
    hits = store.query(vm.FRAMES, _vec(1, 0, 0, 0)[0], k=3)
    assert [h["id"] for h in hits] == ["a", "b", "c"]
    assert hits[0]["sim"] == pytest.approx(1.0, abs=1e-4) and hits[0]["sim"] > hits[1]["sim"] > hits[2]["sim"]
    assert hits[0]["metadata"]["bbox"] == "0,0,10,10" and "game" not in hits[0]["metadata"]
    assert store.query(vm.CROPS, _vec(1, 0, 0, 0)[0], k=3) == []                # other collection untouched
    assert [h["id"] for h in store.query(vm.FRAMES, _vec(1, 0, 0, 0)[0], k=3, min_sim=0.9)] == ["a", "b"]


def test_store_filters_exclude_session_and_after_ts(store):
    store.upsert(vm.FRAMES, ["old_same", "new_same", "other"],
                 np.concatenate([_vec(1, 0, 0, 0)] * 3),
                 [{"ts": 100.0, "session_id": "cur"}, {"ts": 900.0, "session_id": "cur"},
                  {"ts": 950.0, "session_id": "prev"}])
    q = _vec(1, 0, 0, 0)[0]
    ids = lambda w: sorted(h["id"] for h in store.query(vm.FRAMES, q, 3, w))
    assert ids(vm.build_where("cur", 500.0)) == ["old_same", "other"]          # this session's recent ones out
    assert ids(vm.build_where("cur")) == ["other"]
    assert ids(vm.build_where(exclude_after_ts=500.0)) == ["old_same"]
    assert ids(None) == ["new_same", "old_same", "other"]


def test_filtered_query_with_few_matches_falls_back(store):
    store.upsert(vm.FRAMES, [f"r{i}" for i in range(5)], np.concatenate([_vec(1, i, 0, 0) for i in range(5)]),
                 [{"ts": float(i), "session_id": "cur" if i else "old"} for i in range(5)])
    hits = store.query(vm.FRAMES, _vec(1, 0, 0, 0)[0], 3, vm.build_where("cur"))
    assert [h["id"] for h in hits] == ["r0"]


def test_model_mismatch_disables_collection_instead_of_mixing(tmp_path):
    db = tmp_path / "db"
    s1 = vm.Store(db, "stub/model", DIM)
    s1.upsert(vm.FRAMES, ["a"], _vec(1, 0, 0, 0), [{"ts": 1.0}])
    s2 = vm.Store(db, "other/model", 8)
    assert not s2.available(vm.FRAMES) and "stub/model" in s2.disabled[vm.FRAMES]
    with pytest.raises(RuntimeError):
        s2.upsert(vm.FRAMES, ["b"], np.ones((1, 8), np.float32), [{}])
    assert s2.query(vm.FRAMES, np.ones(8, np.float32), 1) == []
    assert vm.Store(db, "stub/model", DIM).count(vm.FRAMES) == 1                # untouched
    s3 = vm.Store(db, "stub/model", 16)                                          # same id, other dim
    assert not s3.available(vm.FRAMES)


def test_dim_mismatch_vector_rejected(store):
    with pytest.raises(ValueError):
        store.upsert(vm.FRAMES, ["x"], np.ones((1, DIM + 1), np.float32), [{}])


def test_search_exemplar_threshold_and_merge(store):
    store.upsert(vm.EXEMPLARS, ["x-beret", "x-strict"], np.concatenate([_vec(1, 0, 0, 0), _vec(1, 0.3, 0, 0)]),
                 [{"label": "rachel_beret", "min_sim": 0.5}, {"label": "strict", "min_sim": 0.999}])
    vecs = np.concatenate([_vec(1, 0.05, 0, 0), _vec(0, 1, 0, 0)])
    res = vm.search(store, vecs, ["q1", "q2"], [vm.EXEMPLARS], k=5, min_sim=0.0,
                    where=vm.build_where("cur", 1.0))     # exemplars ignore the session filter
    assert [h["id"] for h in res] == ["x-beret"] and res[0]["query_path"] == "q1"


# ─── ensure_model / open_embedder ─────────────────────────

def _write_model(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "preprocessor_config.json"):
        (d / f).write_text("{}")
    (d / "model.safetensors").write_bytes(b"0" * 10)


class FakeHub:
    """snapshot_download mock: local_files_only finds `hf_cached` in the HF cache; local_dir downloads create files."""

    def __init__(self, root: Path, hf_cached=(), fail=()):
        self.root, self.hf_cached, self.fail = root, set(hf_cached), set(fail)
        self.calls = []

    def __call__(self, repo_id, local_dir=None, revision=None, local_files_only=False, token=None,
                 allow_patterns=None, cache_dir=None):
        self.calls.append({"repo_id": repo_id, "local_dir": local_dir, "local_files_only": local_files_only})
        if local_files_only:
            if repo_id in self.hf_cached:
                d = self.root / "hf-cache" / repo_id.replace("/", "--")
                _write_model(d)
                return str(d)
            raise FileNotFoundError("not cached")
        if repo_id in self.fail:
            raise OSError("offline")
        _write_model(Path(local_dir))
        return local_dir


def test_ensure_model_present_on_disk_skips_download(tmp_path):
    _write_model(vm.local_dir_for("google/siglip2", tmp_path / "vmem"))
    hub = FakeHub(tmp_path)
    info = vm.ensure_model("google/siglip2", tmp_path / "vmem", snapshot_download=hub)
    assert info["downloaded"] is False and info["size_bytes"] > 0
    assert hub.calls == []                                            # never touched the network


def test_ensure_model_found_in_default_hf_cache(tmp_path):
    hub = FakeHub(tmp_path, hf_cached={"google/siglip2"})
    info = vm.ensure_model("google/siglip2", tmp_path / "vmem", snapshot_download=hub)
    assert info["downloaded"] is False and all(c["local_files_only"] for c in hub.calls)


def test_ensure_model_downloads_into_model_dir_when_absent(tmp_path):
    hub = FakeHub(tmp_path)
    info = vm.ensure_model("google/siglip2", tmp_path / "vmem", snapshot_download=hub)
    assert info["downloaded"] is True and info["path"] == tmp_path / "vmem" / "google--siglip2"
    dl, = [c for c in hub.calls if not c["local_files_only"]]
    assert Path(dl["local_dir"]) == tmp_path / "vmem" / "google--siglip2"     # plain files, no symlinked cache
    assert vm.ensure_model("google/siglip2", tmp_path / "x", download=False, snapshot_download=FakeHub(tmp_path)) is None


def test_ensure_model_revision_pin_redownloads_other_revision(tmp_path):
    hub = FakeHub(tmp_path)
    vm.ensure_model("google/siglip2", tmp_path / "vmem", revision="abc", snapshot_download=hub)
    assert vm.find_local("google/siglip2", tmp_path / "vmem", "abc", hub) is not None
    assert vm.find_local("google/siglip2", tmp_path / "vmem", "def", hub) is None


def test_open_embedder_falls_back_then_reports_unavailable(tmp_path):
    loader = lambda path, mid: StubEmbedder(mid)
    hub = FakeHub(tmp_path, fail={"primary/id"})
    emb, st = vm.open_embedder("primary/id", "fallback/id", tmp_path / "vmem", loader=loader, snapshot_download=hub)
    assert emb.model_id == "fallback/id" and st["fallback"] is True and st["state"] == "ready"
    hub = FakeHub(tmp_path, fail={"primary/id", "fallback/id"})
    emb, st = vm.open_embedder("primary/id", "fallback/id", tmp_path / "empty", loader=loader, snapshot_download=hub)
    assert emb is None and st["state"] == "unavailable" and "offline" in st["error"]


def test_open_embedder_load_failure_never_raises(tmp_path):
    def broken(path, mid):
        raise RuntimeError("CUDA out of memory")
    emb, st = vm.open_embedder("a/b", "", tmp_path, loader=broken, snapshot_download=FakeHub(tmp_path))
    assert emb is None and "CUDA" in st["error"]


# ─── Service ──────────────────────────────────────────────

def _service(tmp_path, emb=None, gate=None, **kw):
    def opener():
        if gate:
            gate.wait(5)
        return (emb, {"state": "ready", "model_id": emb.model_id, "dim": emb.dim}) if emb else \
               (None, {"state": "unavailable", "error": "offline"})
    return vm.VisionMemoryService(db_path=tmp_path / "db", root=tmp_path, open_embedder_fn=opener, **kw)


def _payload(tmp_path, wid, color, n_crops=2, session="s1", ts=1000.0):
    frames = [_img(tmp_path / f"imagelog/d/w-{wid}/f{i:02d}.jpg", color) for i in range(1, 4)]
    crops = [{"path": f"imagelog/d/w-{wid}/crops/02-t0{i}.jpg", "region": "tile", "bbox": [0, 0, 10, 10]}
             for i in range(n_crops)]
    for c in crops:
        _img(tmp_path / c["path"], color)
    crops.append({"path": f"imagelog/d/w-{wid}/crops/02-avatar.jpg", "region": "avatar", "bbox": [1, 2, 3, 4]})
    _img(tmp_path / crops[-1]["path"], color)
    return {"window_id": wid, "frame_paths": [str(Path(p).relative_to(tmp_path).as_posix()) for p in frames],
            "crop_paths": crops, "meta": {"ts": ts, "input_kind": "frames", "game": "Marvel Rivals",
                                          "session_id": session}}


def _wait(pred, timeout=10):
    t0 = time.time()
    while not pred():
        if time.time() - t0 > timeout:
            raise AssertionError("timed out")
        time.sleep(0.02)


def test_service_queues_while_loading_then_ingests(tmp_path):
    gate = threading.Event()
    svc = _service(tmp_path, StubEmbedder(), gate,
                   avatar_state=lambda: {"expression": "joy", "animation": None}).start()
    assert svc.query({"image_path": "x.jpg"}) == {"ready": False, "state": "loading", "results": []}
    assert svc.ingest(_payload(tmp_path, "w1", (200, 10, 10)))["queued"] is True
    gate.set()
    _wait(lambda: svc.counters["processed"] == 1)
    st = svc.stats()
    assert st["ready"] and st["counts"] == {vm.FRAMES: 1, vm.CROPS: 3, vm.EXEMPLARS: 0}
    got = svc.store.get(vm.CROPS, ids=["imagelog/d/w-w1/crops/02-avatar.jpg"])["metadatas"][0]
    assert got["avatar_expression"] == "joy" and got["bbox"] == "1,2,3,4" and got["game"] == "Marvel Rivals"
    fmeta = svc.store.get(vm.FRAMES)["metadatas"][0]
    assert fmeta["frame_path"].endswith("f02.jpg") and fmeta["region"] == "frame"     # middle frame
    for key in ("frame_path", "window_id", "ts", "region", "bbox", "input_kind", "game", "session_id"):
        assert key in got


def test_service_query_excludes_current_session_recent(tmp_path):
    svc = _service(tmp_path, StubEmbedder()).start()
    _wait(lambda: svc.state == "ready")
    svc.ingest(_payload(tmp_path, "old", (200, 10, 10), session="prev", ts=10.0))
    svc.ingest(_payload(tmp_path, "now", (200, 10, 10), session="cur", ts=990.0))
    _wait(lambda: svc.counters["processed"] == 2)
    q = _img(tmp_path / "q.jpg", (200, 10, 10))
    res = svc.query({"image_path": q, "collection": vm.FRAMES, "k": 5,
                     "exclude_session": "cur", "exclude_after_ts": 400.0, "min_sim": 0.8})
    assert res["ready"] and [r["metadata"]["window_id"] for r in res["results"]] == ["old"]


def test_service_queue_drops_oldest_when_full(tmp_path):
    gate = threading.Event()
    svc = _service(tmp_path, StubEmbedder(), gate, queue_max=2).start()
    for i in range(5):
        svc.ingest({"window_id": f"w{i}", "frame_paths": [], "crop_paths": [], "meta": {}})
    st = svc.stats()
    assert st["queue_depth"] == 2 and st["dropped"] == 3
    gate.set()
    _wait(lambda: svc.counters["processed"] == 2)


def test_service_unavailable_keeps_running(tmp_path):
    svc = _service(tmp_path, None).start()
    _wait(lambda: svc.state == "unavailable")
    assert svc.ingest({"window_id": "w"})["queued"] is False
    assert svc.query({"image_path": "x"})["ready"] is False
    assert svc.stats()["error"] == "offline"


def test_service_ingest_waits_for_gpu(tmp_path):
    busy = threading.Event(); busy.set()
    svc = _service(tmp_path, StubEmbedder(), gpu_idle=lambda: not busy.is_set()).start()
    _wait(lambda: svc.state == "ready")
    svc.ingest(_payload(tmp_path, "g", (10, 200, 10)))
    time.sleep(0.2)
    assert svc.counters["processed"] == 0 and svc.embedder.calls == 0      # TTS busy → no embedding
    busy.clear()
    _wait(lambda: svc.counters["processed"] == 1)


def test_service_mismatched_collection_is_skipped(tmp_path):
    vm.Store(tmp_path / "db", "other/model", 8)            # collections built under another model
    svc = _service(tmp_path, StubEmbedder()).start()
    _wait(lambda: svc.state == "ready")
    assert set(svc.stats()["disabled"]) == set(vm.COLLECTIONS)
    svc.ingest(_payload(tmp_path, "m", (1, 2, 3)))
    _wait(lambda: svc.counters["processed"] == 1)
    assert svc.counters["records"] == 0                     # nothing mixed in
    assert svc.query({"image_path": _img(tmp_path / "q.jpg", (1, 2, 3))})["results"] == []


# ─── Dedupe ───────────────────────────────────────────────

def test_near_dupe_clusters(tmp_path):
    paths = [_img(tmp_path / "a.jpg", (200, 0, 0)), _img(tmp_path / "b.jpg", (201, 0, 0)),
             _img(tmp_path / "c.jpg", (0, 0, 200)), str(tmp_path / "missing.jpg")]
    labels = vm.near_dupe_clusters(paths, 0.95, StubEmbedder(), root=tmp_path)
    assert labels[0] == labels[1] and labels[2] != labels[0] and labels[3] not in labels[:3]


def test_window_records_mid_frame_and_ids():
    frames, crops = vm.window_records({"window_id": "w", "frame_paths": ["a", "b", "c", "d"],
                                       "crop_paths": ["x.jpg"], "meta": {"ts": 5}})
    assert frames == [("c", "c", {"window_id": "w", "ts": 5.0, "input_kind": "", "game": "", "session_id": "",
                                  "frame_path": "c", "region": "frame", "bbox": ""})]
    assert crops[0][0] == "x.jpg" and crops[0][2]["region"] == "tile"
