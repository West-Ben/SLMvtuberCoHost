"""
audio_devices.py — device selection shared by stt-server.py, obs_bridge.py and the control panel.

Input-mic ranking and Rachel's output-device resolution. Pure: takes device
dicts, opens nothing (the sd_* helpers only query an already-imported sounddevice).

SPEAKER_DEVICE_NAME:  "" / "default" = the current Windows default output
                      "none"         = no speaker (VB-Cable only)
                      anything else  = name substring; not found → Windows default
"""

SPEAKER_OFF = "none"
SPEAKER_DEFAULT = "default"


def pick_output(devices: list[dict], keyword: str) -> dict | None:
    """Output device whose name contains keyword; exact name first, then WASAPI, then any."""
    kw = keyword.strip().lower()
    if not kw:
        return None
    hits = [d for d in devices if kw in d["name"].lower()]
    rank = lambda d: (d["name"].lower() != kw, "WASAPI" not in d.get("host_api", ""))
    return min(hits, key=rank) if hits else None


def resolve_speaker(setting: str, devices: list[dict], default_name: str | None) -> tuple[dict | None, str]:
    """
    (device, how) for Rachel's speaker. how ∈ off | named | default | not_found | no_default.
    devices: output devices [{"index", "name", "host_api", ...}]; default_name: the
    current Windows default output's name (None if unknown).
    """
    s = (setting or "").strip()
    if s.lower() == SPEAKER_OFF:
        return None, "off"
    if s and s.lower() != SPEAKER_DEFAULT:
        d = pick_output(devices, s)
        if d:
            return d, "named"
    d = pick_output(devices, default_name or "")
    if d:
        return d, "not_found" if s and s.lower() != SPEAKER_DEFAULT else "default"
    return None, "no_default"


def output_choice_names(devices: list[dict]) -> list[str]:
    """Unique output device names for a dropdown (WASAPI names — the full, untruncated ones)."""
    wasapi = [d for d in devices if "WASAPI" in d.get("host_api", "")] or devices
    names = []
    for d in wasapi:
        if "[Loopback]" not in d["name"] and d["name"] not in names:
            names.append(d["name"])
    return names


def input_choice_names(devices: list[dict]) -> list[str]:
    """Unique mic keywords for a dropdown: device name without the "(…" host suffix, as the panel's 'use' did."""
    names = []
    for d in devices:
        n = d["name"].split("(")[0].strip() or d["name"]
        if n not in names:
            names.append(n)
    return names


def sd_outputs(sd) -> list[dict]:
    apis = sd.query_hostapis()
    return [{"index": i, "name": d["name"], "host_api": apis[d["hostapi"]]["name"],
             "channels": d["max_output_channels"], "rate": int(d["default_samplerate"])}
            for i, d in enumerate(sd.query_devices()) if d["max_output_channels"] > 0]


def sd_default_output_name(sd) -> str | None:
    """Windows default output as PortAudio saw it at its last (re)initialisation."""
    for api in sd.query_hostapis():
        if "WASAPI" in api["name"] and api.get("default_output_device", -1) >= 0:
            return sd.query_devices(api["default_output_device"])["name"]
    try:
        return sd.query_devices(kind="output")["name"]
    except Exception:
        return None


def sd_refresh(sd):
    """Re-scan devices so a changed Windows default / newly plugged device is seen.
    Invalidates every open sounddevice stream — call only when none is open."""
    sd._terminate()
    sd._initialize()


def rank_mic_candidates(devices: list[dict], keyword: str, preferred_rate: int) -> list[tuple]:
    """
    devices: [{"index", "name", "channels", "rate"}] input devices (channels > 0).
    Return keyword matches as (index, rate, channels, name), sorted by preference:
      1. starts-with-"Microphone" + preferred_rate  (clean_match)
      2. preferred_rate                              (preferred_match)
      3. starts-with-"Microphone"                   (plain_match)
      4. any match                                   (first_match)
    """
    clean, preferred, plain, other = [], [], [], []
    for d in devices:
        if keyword.lower() not in d["name"].lower():
            continue
        is_plain = d["name"].lower().startswith("microphone")
        entry = (d["index"], d["rate"], d["channels"], d["name"])
        if is_plain and d["rate"] == preferred_rate:
            clean.append(entry)
        elif d["rate"] == preferred_rate:
            preferred.append(entry)
        elif is_plain:
            plain.append(entry)
        else:
            other.append(entry)
    return clean + preferred + plain + other


def list_input_devices(p) -> list[dict]:
    """Input devices from an open pyaudio.PyAudio(), with host API names."""
    out = []
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        ch = info.get("maxInputChannels", 0)
        if ch <= 0:
            continue
        out.append({"index": i, "name": info.get("name", ""), "channels": ch,
                    "rate": int(info["defaultSampleRate"]),
                    "host_api": p.get_host_api_info_by_index(info["hostApi"])["name"]})
    return out
