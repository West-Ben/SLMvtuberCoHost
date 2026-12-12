"""
settings.py — .env editing for the Settings page.

The key list and defaults come from config.py itself (every os.getenv("KEY",
"default") call, found with ast), so there is no second copy of the defaults.
This module only adds grouping, help text, which services need a restart,
and which keys are secrets. Secrets are write-only: never returned in full.
"""

import ast
import re
from pathlib import Path

from dotenv import dotenv_values, set_key, unset_key

from . import ENV_PATH, REPO_ROOT, SRC_DIR

CONFIG_PATH = SRC_DIR / "config.py"

# Read by scripts directly (not via config.py) but still set through .env.
EXTRA_KEYS = {
    "EVAL_LLM_URL": "http://127.0.0.1:8081",       # training/eval_gate.py
    "ANTHROPIC_API_KEY": "",                       # reviewer Stage B, eval judge
}

_SECRET_RE = re.compile(r"_TOKEN$|SECRET|PASSWORD|API_KEY")

# Keys shown as a dropdown: {KEY: [(value, label)]}. "" (default) is always offered too.
CHOICES: dict[str, list[tuple[str, str]]] = {
    "MODEL_BACKEND": [("llamacpp", "llama.cpp (local, exact prompt + LoRA)"),
                      ("lmstudio", "LM Studio (local, LMSTUDIO_URL)"),
                      ("hf", "Hugging Face endpoint (HF_URL)")],
    "REACTION_TRANSPORT": [("completion", "completion (exact prompt)"), ("chat", "chat (server template)")],
    "REACTION_MODE": [("frames", "frames"), ("text", "text (legacy)")],
}

# key prefix / exact key → (group, services that must restart)
_GROUPS: list[tuple[str, str, tuple]] = [
    ("MODEL_BACKEND", "Model & transport", ("orchestrator",)),
    ("LMSTUDIO_", "Model & transport", ("orchestrator",)),
    ("LLM_", "Model & transport", ("orchestrator", "stt", "llama")),
    ("HF_", "Model & transport", ("orchestrator", "stt")),
    ("REACTION_", "Model & transport", ("orchestrator",)),
    ("PERCEIVER_ENABLED", "Vision", ("bridge", "orchestrator")),
    ("VISION_", "Vision", ("bridge", "orchestrator")),
    ("BASE_CORE_", "Model files & training", ("llama",)),
    ("LLAMACPP_DIR", "Model files & training", ("llama",)),
    ("EVAL_LLM_URL", "Model files & training", ()),
    ("ANTHROPIC_API_KEY", "Model files & training", ()),
    ("WINDOW_", "Window policy", ("orchestrator",)),
    ("VAD_STALE_S", "Window policy", ("orchestrator",)),
    ("LEAD_S", "Playback & TTS", ("orchestrator",)),
    ("EXPR_RESET", "Playback & TTS", ("orchestrator",)),
    ("EXPR_RESET_DELAY_S", "Playback & TTS", ("orchestrator",)),
    ("TTS_", "Playback & TTS", ("tts",)),
    ("VOICE_REF_PATH", "Playback & TTS", ("tts",)),
    ("WARUDO_WS_URL", "Playback & TTS", ("tts",)),
    ("CABLE_DEVICE_NAME", "Audio devices", ("bridge", "tts")),
    ("SPEAKER_DEVICE_NAME", "Audio devices", ("bridge", "tts", "stt")),
    ("MIC_KEYWORD", "Audio devices", ("stt",)),
    ("STT_", "Audio devices", ("stt",)),
    ("AUDIO_CONTEXT_SECONDS", "Audio devices", ("stt",)),
    ("BEN_BUFFER_WINDOW_S", "Audio devices", ("orchestrator",)),
    ("OBS_", "OBS", ("bridge",)),
    ("TWITCH_", "Twitch", ("twitch",)),
    ("EMBED_", "Memory", ("tts",)),
    ("MEMORY_DB_PATH", "Memory", ("tts",)),
    ("TRAINING_DATA_DIR", "Legacy text path", ("orchestrator",)),
    ("SESSION_", "Legacy text path", ("orchestrator",)),
]

GROUP_ORDER = ["Model & transport", "Model files & training", "Audio devices", "Playback & TTS",
               "Window policy", "Vision", "OBS", "Twitch", "Memory", "Legacy text path", "Other"]


def env_file_values(path: Path = ENV_PATH) -> dict[str, str]:
    """Current .env contents, read fresh every call (never via os.environ)."""
    return {k: v for k, v in dotenv_values(path).items() if v is not None} if path.exists() else {}


def config_defaults(path: Path = CONFIG_PATH) -> dict[str, dict]:
    """{KEY: {"default": str, "type": "str|int|float|bool", "comment": str}} from os.getenv calls in config.py."""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    out: dict[str, dict] = {}
    for node in ast.walk(ast.parse(src)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "getenv" and node.args and isinstance(node.args[0], ast.Constant)):
            continue
        key = node.args[0].value
        default = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else ""
        line = lines[node.lineno - 1]
        kind = "str"
        if re.search(rf"int\(os\.getenv\(\"{key}\"", line):
            kind = "int"
        elif re.search(rf"float\(os\.getenv\(\"{key}\"", line):
            kind = "float"
        elif ".lower() in" in line:
            kind = "bool"
        comment = line.split("#", 1)[1].strip() if "#" in line else ""
        out.setdefault(key, {"default": str(default), "type": kind, "comment": comment})
    for key, default in EXTRA_KEYS.items():
        out.setdefault(key, {"default": default, "type": "str", "comment": ""})
    return out


def classify(key: str) -> tuple[str, tuple]:
    for prefix, group, restart in _GROUPS:
        if key == prefix or (prefix.endswith("_") and key.startswith(prefix)):
            return group, restart
    return "Other", ()


def is_secret(key: str) -> bool:
    return bool(_SECRET_RE.search(key))


DEVICE_KEYS = ("SPEAKER_DEVICE_NAME", "CABLE_DEVICE_NAME", "MIC_KEYWORD")


def _scan_devices() -> dict:
    """{"outputs": [...], "inputs": [...], "default_output": name | None} via a fresh PyAudio
    (a fresh instance re-enumerates, so a changed Windows default shows up)."""
    import pyaudio
    from audio_devices import list_input_devices
    p = pyaudio.PyAudio()
    try:
        outputs = []
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if info.get("maxOutputChannels", 0) > 0:
                outputs.append({"index": i, "name": info.get("name", ""),
                                "channels": info["maxOutputChannels"], "rate": int(info["defaultSampleRate"]),
                                "host_api": p.get_host_api_info_by_index(info["hostApi"])["name"]})
        inputs = list_input_devices(p)
        try:
            idx = p.get_host_api_info_by_type(pyaudio.paWASAPI)["defaultOutputDevice"]
            default_output = p.get_device_info_by_index(idx)["name"] if idx >= 0 else None
        except Exception:
            default_output = None
    finally:
        p.terminate()
    return {"outputs": outputs, "inputs": inputs, "default_output": default_output}


def device_choices(key: str, value: str | None, default: str, scan: dict) -> tuple[list[dict], str]:
    """(choices, default_label) for a device dropdown. A saved value that is a substring of a
    device stays selectable and shows what it resolves to; one that matches nothing is kept,
    marked "(not found)", so an unplugged headset isn't silently wiped."""
    from audio_devices import SPEAKER_OFF, input_choice_names, output_choice_names, pick_output, resolve_speaker
    devs = scan["inputs"] if key == "MIC_KEYWORD" else scan["outputs"]
    names = input_choice_names(devs) if key == "MIC_KEYWORD" else output_choice_names(devs)
    choices = [{"value": n, "label": n} for n in names]
    if key == "SPEAKER_DEVICE_NAME":
        choices.insert(0, {"value": SPEAKER_OFF, "label": "Off (VB-Cable only)"})
        d, _ = resolve_speaker("", devs, scan["default_output"])
        label = f"Windows default output ({d['name'] if d else 'none found'})"
    elif key == "MIC_KEYWORD":
        label = f"default ({default})" if default else "default (system input)"
    else:
        d = pick_output(devs, default)
        label = f"default ({default} → {d['name'] if d else 'not found'})"
    if value and not any(c["value"] == value for c in choices):
        hit = next((n for n in names if value.lower() in n.lower()), None)
        choices.insert(0, {"value": value, "label": f"{value} → {hit}" if hit else f"{value} (not found)"})
    return choices, label


def schema() -> list[dict]:
    """Every setting, with its current .env value (secrets masked)."""
    env = env_file_values()
    rows = []
    keys = dict(config_defaults())
    try:
        scan = _scan_devices()
    except Exception:
        scan = None   # no audio stack → device keys stay free-text inputs
    for k in env:   # keys only in .env (e.g. OPENCLAW_*) still show up, under Other
        keys.setdefault(k, {"default": "", "type": "str", "comment": "not read by config.py"})
    for key, meta in keys.items():
        group, restart = classify(key)
        secret = is_secret(key)
        val = env.get(key)
        choices, default_label = [{"value": v, "label": l} for v, l in CHOICES.get(key, [])], None
        if key in DEVICE_KEYS and scan is not None:
            choices, default_label = device_choices(key, val, meta["default"], scan)
        rows.append({
            "key": key, "group": group, "type": meta["type"], "default": meta["default"],
            "comment": meta["comment"], "restart": list(restart), "secret": secret,
            "set": val is not None and val != "",
            "value": None if secret else val,
            "choices": choices, "default_label": default_label,
        })
    rows.sort(key=lambda r: (GROUP_ORDER.index(r["group"]), not r["choices"], r["key"]))   # dropdowns first
    return rows


def validate(key: str, value: str, kind: str) -> str | None:
    if value == "":
        return None
    if key in CHOICES and value not in {v for v, _ in CHOICES[key]}:
        return f"expected one of {', '.join(v for v, _ in CHOICES[key])}"
    try:
        if kind == "int":
            int(value)
        elif kind == "float":
            float(value)
        elif kind == "bool" and value.lower() not in ("true", "false", "1", "0", "yes", "no"):
            return "expected true/false"
    except ValueError:
        return f"expected {kind}"
    if "\n" in value:
        return "newlines not allowed"
    return None


def update(changes: dict[str, str | None], path: Path = ENV_PATH) -> dict:
    """
    changes: {KEY: value} — "" or None removes the key (config default applies).
    Returns {"changed": [...], "restart": [services], "errors": {KEY: msg}}.
    """
    known = config_defaults()
    errors, changed, restart = {}, [], set()
    current = env_file_values(path)
    for key, value in changes.items():
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
            errors[key] = "bad key"
            continue
        value = "" if value is None else str(value).strip()
        err = validate(key, value, known.get(key, {}).get("type", "str"))
        if err:
            errors[key] = err
            continue
        if current.get(key, "") == value:
            continue
        if value == "":
            if key in current:
                unset_key(str(path), key)
        else:
            path.touch(exist_ok=True)
            set_key(str(path), key, value, quote_mode="never")
        changed.append(key)
        restart.update(classify(key)[1])
    return {"changed": changed, "restart": sorted(restart), "errors": errors}


# ─── Audio devices (Settings → mic picker) ────────────────

def audio_devices(keyword: str | None = None) -> dict:
    from audio_devices import rank_mic_candidates
    from config import DEVICE_RATE
    scan = _scan_devices()
    env = env_file_values()
    keyword = keyword if keyword is not None else env.get("MIC_KEYWORD", "")
    ranked = rank_mic_candidates(scan["inputs"], keyword, DEVICE_RATE) if keyword else []
    defaults = config_defaults()
    pick = {k: device_choices(k, env.get(k), defaults.get(k, {}).get("default", ""), scan)
            for k in ("SPEAKER_DEVICE_NAME", "MIC_KEYWORD")}
    return {"inputs": scan["inputs"], "outputs": scan["outputs"], "keyword": keyword,
            "default_output": scan["default_output"],
            "speaker": {"value": env.get("SPEAKER_DEVICE_NAME", ""), "choices": pick["SPEAKER_DEVICE_NAME"][0],
                        "default_label": pick["SPEAKER_DEVICE_NAME"][1]},
            "mic": {"value": env.get("MIC_KEYWORD", ""), "choices": pick["MIC_KEYWORD"][0],
                    "default_label": pick["MIC_KEYWORD"][1]},
            "ranked": [{"index": i, "rate": r, "channels": c, "name": n} for i, r, c, n in ranked]}


def output_test(name: str, seconds: float = 1.5) -> dict:
    """Play a two-tone chime on the device the co-host would use for SPEAKER_DEVICE_NAME=name,
    resolved exactly as obs_bridge resolves it ("" = current Windows default output)."""
    import numpy as np
    import sounddevice as sd
    from audio_devices import resolve_speaker, sd_default_output_name, sd_outputs, sd_refresh
    sd_refresh(sd)   # the panel holds no sounddevice streams; pick up a changed default / new device
    dev, how = resolve_speaker(name, sd_outputs(sd), sd_default_output_name(sd))
    if dev is None:
        return {"played": False, "how": how, "device": None}
    rate = dev["rate"]
    half = int(rate * seconds / 2)
    t = np.arange(half) / rate
    fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.02)    # 20 ms ramps, no clicks
    tone = np.concatenate([np.sin(2 * np.pi * 440 * t) * 0.25, np.sin(2 * np.pi * 660 * t) * 0.18]) * np.tile(fade, 2)
    out = tone.astype(np.float32)
    with sd.OutputStream(samplerate=rate, device=dev["index"], channels=2, dtype="float32") as s:
        s.write(np.stack([out, out], axis=1))
    return {"played": True, "how": how, "device": dev["name"], "index": dev["index"], "host_api": dev["host_api"],
            "rate": rate}


def mic_index(name: str) -> int:
    """The input device stt-server would open for MIC_KEYWORD=name (its first ranked candidate)."""
    from audio_devices import rank_mic_candidates
    from config import DEVICE_RATE
    ranked = rank_mic_candidates(_scan_devices()["inputs"], name, DEVICE_RATE)
    if not ranked:
        raise ValueError(f"no input device matches '{name}'")
    return ranked[0][0]


def level_test(index: int, seconds: float = 3.0) -> dict:
    """Record from one input device at its native rate/channels; RMS + peak per channel."""
    import numpy as np
    import pyaudio
    p = pyaudio.PyAudio()
    try:
        info = p.get_device_info_by_index(index)
        ch, rate = int(info["maxInputChannels"]), int(info["defaultSampleRate"])
        chunk = 1024
        s = p.open(format=pyaudio.paInt16, channels=ch, rate=rate, input=True,
                   input_device_index=index, frames_per_buffer=chunk)
        try:
            n = max(1, int(seconds * rate / chunk))
            raw = b"".join(s.read(chunk, exception_on_overflow=False) for _ in range(n))
        finally:
            s.close()
    finally:
        p.terminate()
    d = np.frombuffer(raw, dtype=np.int16).reshape(-1, ch).astype(np.float32) / 32768
    rms = np.sqrt((d ** 2).mean(axis=0))
    peak = np.abs(d).max(axis=0)
    db = lambda x: round(float(20 * np.log10(max(x, 1e-6))), 1)
    return {"index": index, "name": info.get("name"), "channels": ch, "rate": rate,
            "rms_dbfs": [db(x) for x in rms], "peak_dbfs": [db(x) for x in peak],
            "mono_mix_dbfs": db(float(np.sqrt((d.mean(axis=1) ** 2).mean())))}


# ─── Persona (read-only, except SYSTEM_PROMPT.md) ─────────

SYSTEM_PROMPT_BACKUPS = REPO_ROOT / "backups" / "system_prompt"


def persona_files() -> list[dict]:
    d = REPO_ROOT / "persona"
    return [{"name": p.name, "path": str(p), "text": p.read_text(encoding="utf-8", errors="replace")}
            for p in sorted(d.glob("*.md"))]


def system_prompt() -> dict:
    """persona/SYSTEM_PROMPT.md (raw, with {TAG_GRAMMAR}), the rendered prompt and its prompt_version."""
    import prompt_format
    path = prompt_format.SYSTEM_PROMPT_PATH
    rendered = prompt_format.load_system_prompt()
    backups = sorted(SYSTEM_PROMPT_BACKUPS.glob("SYSTEM_PROMPT-*.md"), reverse=True) if SYSTEM_PROMPT_BACKUPS.exists() else []
    return {"path": str(path), "text": path.read_text(encoding="utf-8"), "rendered": rendered,
            "prompt_version": prompt_format.prompt_version(rendered),
            "backups": [p.name for p in backups[:20]]}


def save_system_prompt(text: str) -> dict:
    """
    Write persona/SYSTEM_PROMPT.md after backing up the current file to
    backups/system_prompt/. A human edit from the panel only — never called
    from chat or the pipeline. Changes prompt_version, so rows from now on are
    tagged with the new version (the adapter's prompt check in preflight WARNs).
    """
    import prompt_format
    from datetime import datetime
    text = text.replace("\r\n", "\n").strip() + "\n"
    if prompt_format._SPECIAL_LIKE_RE.search(text):
        return {"error": "special-token-like text (<|...>, <...|>) is not allowed in the system prompt"}
    path = prompt_format.SYSTEM_PROMPT_PATH
    old = path.read_text(encoding="utf-8")
    if old == text:
        return {"changed": False, **system_prompt()}
    SYSTEM_PROMPT_BACKUPS.mkdir(parents=True, exist_ok=True)
    (SYSTEM_PROMPT_BACKUPS / f"SYSTEM_PROMPT-{datetime.now():%Y%m%d-%H%M%S}.md").write_text(old, encoding="utf-8")
    path.write_text(text, encoding="utf-8", newline="\n")
    return {"changed": True, **system_prompt()}


def system_prompt_backup(name: str) -> str:
    p = SYSTEM_PROMPT_BACKUPS / name
    if not re.fullmatch(r"SYSTEM_PROMPT-\d{8}-\d{6}\.md", name) or not p.exists():
        raise FileNotFoundError(name)
    return p.read_text(encoding="utf-8")
