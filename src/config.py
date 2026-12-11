"""
Shared configuration for the Rachel V5 pipeline.
All processes import from here — change once, applies everywhere.
"""

import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
SRC_DIR = Path(__file__).resolve().parent   # code lives in src/
REPO_ROOT = SRC_DIR.parent                  # .env, persona/, workspace/, runtime data
load_dotenv(REPO_ROOT / ".env")

# ─── Ports ────────────────────────────────────────────────
ORCHESTRATOR_PORT = 8052    # orchestrator.py HTTP server
OBS_BRIDGE_PORT   = 8055    # obs_bridge.py HTTP server
TTS_SPEAK_PORT    = 8051    # server.py /speak endpoint
MCP_PORT          = 8050    # server.py FastMCP
STT_SERVER_PORT   = 8053    # stt-server.py audio-context endpoint

# ─── Service URLs ─────────────────────────────────────────
ORCHESTRATOR_URL = f"http://127.0.0.1:{ORCHESTRATOR_PORT}"
STT_SERVER_URL   = f"http://127.0.0.1:{STT_SERVER_PORT}"
OBS_BRIDGE_URL   = f"http://127.0.0.1:{OBS_BRIDGE_PORT}"
SPEAK_URL        = f"http://127.0.0.1:{TTS_SPEAK_PORT}/speak"

LLM_URL           = os.getenv("LLM_URL",   "http://127.0.0.1:8080/v1/chat/completions")
LLM_TOKEN         = os.getenv("LLM_TOKEN",  "local")
LLM_MODEL         = os.getenv("LLM_MODEL",  "")

HF_URL            = os.getenv("HF_URL",   "")
HF_TOKEN          = os.getenv("HF_TOKEN", "")
HF_MODEL          = os.getenv("HF_MODEL", "")

# Which server answers Rachel's reactions. STT defaults to local faster-whisper
# (keeps Rachel's KV cache hot), with STT_BACKEND=llamacpp as fallback.
#   llamacpp = LLM_URL (exact prompt via /completion + per-request LoRA)
#   lmstudio = LMSTUDIO_URL (OpenAI chat API)   hf = HF_URL endpoint (OpenAI chat API)
MODEL_BACKENDS    = ("llamacpp", "lmstudio", "hf")
MODEL_BACKEND     = (os.getenv("MODEL_BACKEND", "llamacpp") or "llamacpp").strip().lower()   # llamacpp | lmstudio | hf
if MODEL_BACKEND not in MODEL_BACKENDS:
    MODEL_BACKEND = "llamacpp"
LMSTUDIO_URL      = os.getenv("LMSTUDIO_URL",   "http://127.0.0.1:1234/v1/chat/completions")
LMSTUDIO_MODEL    = os.getenv("LMSTUDIO_MODEL", "")   # model id as LM Studio lists it

# Local STT backend (faster_whisper decouples STT from Rachel's llama-server KV cache)
STT_BACKENDS       = ("faster_whisper", "llamacpp")
STT_BACKEND        = (os.getenv("STT_BACKEND", "faster_whisper") or "faster_whisper").strip().lower()   # faster_whisper | llamacpp
if STT_BACKEND not in STT_BACKENDS:
    STT_BACKEND = "faster_whisper"
STT_WHISPER_MODEL  = (os.getenv("STT_WHISPER_MODEL", "small.en") or "small.en").strip()   # Whisper model (e.g. small.en, base.en)
STT_WHISPER_DEVICE = (os.getenv("STT_WHISPER_DEVICE", "cpu") or "cpu").strip().lower()    # cpu | cuda | auto

CABLE_DEVICE_NAME   = os.getenv("CABLE_DEVICE_NAME",   "CABLE Input")   # VB-Audio → Warudo lip sync
SPEAKER_DEVICE_NAME = os.getenv("SPEAKER_DEVICE_NAME", "")              # Rachel's speaker: "" = current Windows output · none = VB-Cable only · else name (missing → Windows output)
TTS_DEVICE          = os.getenv("TTS_DEVICE",          "cuda")
TTS_VOLUME          = float(os.getenv("TTS_VOLUME",    "2.0"))           # linear gain applied to TTS output (1.0 = unity)

VISION_URL        = os.getenv("VISION_URL",     "http://127.0.0.1:8080/v1/chat/completions")
VISION_MODEL      = os.getenv("VISION_MODEL",   "gemma-4-e4b")

WARUDO_WS_URL     = os.getenv("WARUDO_WS_URL",  "ws://127.0.0.1:19190")

# ─── OBS WebSocket ────────────────────────────────────────
OBS_HOST          = os.getenv("OBS_HOST",       "127.0.0.1")
OBS_PORT          = int(os.getenv("OBS_PORT",   "4455"))
OBS_PASSWORD      = os.getenv("OBS_PASSWORD",   "")

# ─── Twitch ───────────────────────────────────────────────
TWITCH_CLIENT_ID     = os.getenv("TWITCH_CLIENT_ID",     "")
TWITCH_CLIENT_SECRET = os.getenv("TWITCH_CLIENT_SECRET", "")
TWITCH_NICK          = os.getenv("TWITCH_NICK",          "")
TWITCH_TOKEN         = os.getenv("TWITCH_TOKEN",         "")   # oauth:xxxxx
TWITCH_REFRESH_TOKEN = os.getenv("TWITCH_REFRESH_TOKEN", "")
TWITCH_CHANNEL       = os.getenv("TWITCH_CHANNEL",       "")   # channel name without #

# ─── Microphone ───────────────────────────────────────────
MIC_KEYWORD       = os.getenv("MIC_KEYWORD",    "Razer Seiren Mini")
SAMPLE_RATE       = 16000
CHUNK_SIZE        = 512
DEVICE_RATE       = 48000
DEVICE_CH         = 2

# ─── Orchestrator timers ──────────────────────────────────
COMMENTARY_INTERVAL_S  = 9      # auto-commentary tick
CHAT_FLUSH_INTERVAL_S  = 30     # how often twitch_listener batches chat
TOPIC_IDLE_MIN_S       = 60     # minimum silence before topic injection
TOPIC_IDLE_MAX_S       = 120    # maximum silence before topic injection
VISION_CAPTURE_INTERVAL_S = 1   # screenshot cadence (1 s so a 10 s window can supply up to 10 frames)
SILENCE_THRESHOLD   = 20.0
SILENCE_POLL        = 2.0
VISION_STALE_WARN_S  = float(os.getenv("VISION_STALE_WARN_S",  "20"))
VISION_STALE_DROP_S  = float(os.getenv("VISION_STALE_DROP_S",  "60"))
STT_BUFFER_SILENCE_S = float(os.getenv("STT_BUFFER_SILENCE_S", "2.0"))
AUDIO_CONTEXT_SECONDS        = int(os.getenv("AUDIO_CONTEXT_SECONDS",        "20"))
VISION_PERCEIVE_INTERVAL_S   = float(os.getenv("VISION_PERCEIVE_INTERVAL_S", "2.5"))
BEN_BUFFER_WINDOW_S          = int(os.getenv("BEN_BUFFER_WINDOW_S",          "120"))

# ─── Scene perceiver (embedded in obs_bridge) ─────────────
VISION_FRAMES_MIN        = int(os.getenv("VISION_FRAMES_MIN",        "3"))
VISION_FRAMES_MAX        = int(os.getenv("VISION_FRAMES_MAX",        "20"))
VISION_MOTION_THRESHOLD  = float(os.getenv("VISION_MOTION_THRESHOLD", "8.0"))  # mean abs 32×32 grayscale delta (0-255)

# ─── Orchestrator thresholds ──────────────────────────────
MIN_SPEECH_SAMPLES     = 8000   # < 0.5 s at 16 kHz → skip
VISION_BUFFER_SIZE     = 30     # ring buffer depth (~30s at 1s capture; ≥ 2× WINDOW_MAX_S for merged windows)
CHAT_SUMMARY_KEEP      = 3      # number of rolling summaries to retain
CHAT_WINDOW_LINES      = 30     # raw lines fed into each summary

# ─── Embedding + Memory ───────────────────────────────────
EMBED_URL          = os.getenv("EMBED_URL",          "http://172.17.176.1:1234/v1/embeddings")
EMBED_MODEL        = os.getenv("EMBED_MODEL",        "")
MEMORY_DB_PATH     = os.getenv("MEMORY_DB_PATH",     "./rachel_memory_db")
TRAINING_DATA_DIR  = os.getenv("TRAINING_DATA_DIR",  "./training_data")
SESSION_LOG_DIR    = os.getenv("SESSION_LOG_DIR",    "./session_log")
SESSION_MAX_TURNS  = int(os.getenv("SESSION_MAX_TURNS", "20"))

# ─── Adaptive Loop: reaction path ─────────────────────────
# REACTION_MODE: "frames" = raw frames + speech + chat → one call (default)
#                "text"   = legacy [VISION]-description text path (A/B, rollback)
REACTION_MODE      = os.getenv("REACTION_MODE", "frames")
# Playback sequencer (playback.py) — see "Response Parser + Playback Sequencer" spec in CLAUDE.md
LEAD_S             = float(os.getenv("LEAD_S", "1.0"))               # speech after an action beat waits ≥ this
EXPR_RESET         = os.getenv("EXPR_RESET", "relaxed")             # Warudo expression after a reply that set one
EXPR_RESET_DELAY_S = float(os.getenv("EXPR_RESET_DELAY_S", "0"))   # cancelled if a new reply starts first
# REACTION_TRANSPORT: "completion" = exact prompt via llama.cpp /completion
#                     "chat"       = /chat/completions fallback (server applies its template)
#                     ""           = auto: completion for MODEL_BACKEND=llamacpp, else chat
REACTION_TRANSPORT = os.getenv("REACTION_TRANSPORT", "")   # ignored (always chat) unless MODEL_BACKEND=llamacpp
PERCEIVER_ENABLED  = os.getenv("PERCEIVER_ENABLED", "false").lower() in ("1", "true", "yes")

# Window flush policy (open-decision defaults — change only with a comment)
WINDOW_S          = float(os.getenv("WINDOW_S",     "10"))   # flush once elapsed AND VAD idle
WINDOW_MAX_S      = float(os.getenv("WINDOW_MAX_S", "14"))   # hard max, flush even mid-utterance
WINDOW_MIN_S      = float(os.getenv("WINDOW_MIN_S", "3"))    # earliest flush on direct chat/event
WINDOW_SPEECH_SETTLE_S = float(os.getenv("WINDOW_SPEECH_SETTLE_S", "1.2") or "1.2")   # flush once speech stops & VAD idle
WINDOW_FRAMES_MIN = int(os.getenv("WINDOW_FRAMES_MIN", "4"))
WINDOW_FRAMES_MAX = int(os.getenv("WINDOW_FRAMES_MAX", "10"))
WINDOW_FRAME_WIDTH = int(os.getenv("WINDOW_FRAME_WIDTH", "768"))   # downscale width for model frames
WINDOW_POLL_S     = 0.25
VAD_STALE_S       = float(os.getenv("VAD_STALE_S", "15"))   # no /vad update this long → assume idle
ECHO_SIMILARITY   = 0.80    # drop [ben] text this similar to Rachel's recent speech
REACTION_HISTORY_PAIRS = int(os.getenv("REACTION_HISTORY_PAIRS", "6"))

# Reaction sampling (Gemma 4 recommended)
REACTION_MAX_TOKENS = int(os.getenv("REACTION_MAX_TOKENS", "120"))
REACTION_SAMPLING   = {
    "temperature": float(os.getenv("REACTION_TEMPERATURE", "1.0")),
    "top_p":       float(os.getenv("REACTION_TOP_P",       "0.95")),
    "top_k":       int(os.getenv("REACTION_TOP_K",         "64")),
}

# ─── Vision memory (vision_memory.py, hosted by server.py) ─
# Phase 1: ingest on, retrieval off. VMEM_ENABLED turns on [RECALL] lines in reactions.
def _env(name: str, default: str) -> str:
    """Like os.getenv, but an empty value (a blank `KEY=` in .env) means the default."""
    return os.getenv(name) or default

def _flag(name: str, default: str) -> bool:
    return _env(name, default).lower() in ("1", "true", "yes")

VMEM_ENABLED          = _flag("VMEM_ENABLED", "false")   # Phase 2 retrieval into reactions
VMEM_INGEST           = _flag("VMEM_INGEST",  "true")    # crops in /window + /vmem/ingest
VMEM_MODEL            = _env("VMEM_MODEL",          "google/siglip2-base-patch16-384")
VMEM_MODEL_FALLBACK   = _env("VMEM_MODEL_FALLBACK", "google/siglip-base-patch16-384")
VMEM_MODEL_DIR        = Path(_env("VMEM_MODEL_DIR", str(REPO_ROOT / "models" / "vmem")))  # HF cache dir
VMEM_MODEL_REVISION   = os.getenv("VMEM_MODEL_REVISION") or None                               # optional pin
VMEM_DB_PATH          = Path(_env("VMEM_DB_PATH",   str(REPO_ROOT / "rachel_vmem_db")))
VMEM_REGIONS_PATH     = Path(_env("VMEM_REGIONS_PATH", str(REPO_ROOT / "vision_regions.json")))
VMEM_TILE_GRID        = _env("VMEM_TILE_GRID",      "3x2")
VMEM_TILE_OVERLAP     = float(_env("VMEM_TILE_OVERLAP", "0.15"))
# Which sampled frames get crops: "mid" (the window's representative frame) or "all".
# "all" = up to 10 frames × (regions + 6 tiles) per window, ≈10× the disk and GPU.
VMEM_CROP_FRAMES      = _env("VMEM_CROP_FRAMES",    "mid")
VMEM_EXCLUDE_RECENT_S = float(_env("VMEM_EXCLUDE_RECENT_S", "600"))
VMEM_MIN_SIM          = float(_env("VMEM_MIN_SIM",  "0.80"))
VMEM_TOP_K            = int(_env("VMEM_TOP_K",      "2"))
VMEM_QUEUE_MAX        = int(_env("VMEM_QUEUE_MAX",  "64"))
VMEM_QUERY_TIMEOUT_S  = float(_env("VMEM_QUERY_TIMEOUT_S", "0.15"))
VMEM_DEDUPE           = _flag("VMEM_DEDUPE", "false")    # reviewer near-dupe via embeddings
# Rachel's avatar crop: an OBS source captured by obs_bridge, else the "avatar"
# bbox in vision_regions.json, else no avatar crop.
AVATAR_OBS_SOURCE     = _env("AVATAR_OBS_SOURCE", "")

# ─── Paths ────────────────────────────────────────────────
PERSONA_DIR     = REPO_ROOT / "persona"
IMAGELOG_DIR    = REPO_ROOT / "imagelog"
ROWS_DIR        = REPO_ROOT / "rows"
CURATED_DIR     = REPO_ROOT / "curated"
DPO_DIR         = REPO_ROOT / "dpo"
ADAPTERS_DIR    = REPO_ROOT / "adapters"
ADAPTER_REGISTRY = ADAPTERS_DIR / "registry.json"
DATASETS_DIR    = REPO_ROOT / "datasets"
TRAINING_DATA_STATIC = SRC_DIR / "training" / "data"   # core.jsonl (replay core), eval_set.jsonl (fixed)

# ─── Nightly adapter (local 4080, QLoRA E4B; 12B deferred) ─
# base_core: nightly LoRAs are trained on BASE_CORE_HF and served on top of
# BASE_CORE_GGUF — these MUST be the same weights (e.g. both base Gemma 4 E4B,
# or both the merged Rachel V6). A LoRA trained on one and served on the other
# is silently wrong.
BASE_CORE_HF    = os.getenv("BASE_CORE_HF",   "")
BASE_CORE_GGUF  = os.getenv("BASE_CORE_GGUF", "")
BASE_CORE_MMPROJ = os.getenv("BASE_CORE_MMPROJ", "")
LLAMACPP_DIR    = Path(os.getenv("LLAMACPP_DIR", ""))
TOPICS_PATH     = REPO_ROOT / "topics.json"
# Empty = Chatterbox's built-in voice.
VOICE_REF_PATH  = Path(os.getenv("VOICE_REF_PATH")) if os.getenv("VOICE_REF_PATH") else None
STT_MUTE_LOCK   = Path(tempfile.gettempdir()) / "rachel_speaking.lock"
WORKSPACE_DIR   = REPO_ROOT / "workspace"
