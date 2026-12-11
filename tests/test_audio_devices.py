"""Rachel's speaker resolution (shared by obs_bridge and the control panel's output test)."""

import audio_devices as ad

OUT = [
    {"index": 3, "name": "Speakers (Focusrite USB Audio)", "host_api": "MME"},
    {"index": 34, "name": "Speakers (Focusrite USB Audio)", "host_api": "Windows WASAPI"},
    {"index": 35, "name": "CABLE Input (VB-Audio Virtual Cable)", "host_api": "Windows WASAPI"},
    {"index": 36, "name": "Headphones (Razer Barracuda X Chroma)", "host_api": "Windows WASAPI"},
]
DEFAULT = "Speakers (Focusrite USB Audio)"


def test_blank_and_default_follow_windows_default_wasapi():
    for s in ("", "default", "  Default "):
        d, how = ad.resolve_speaker(s, OUT, DEFAULT)
        assert (d["index"], how) == (34, "default")


def test_none_turns_the_speaker_off():
    assert ad.resolve_speaker("none", OUT, DEFAULT) == (None, "off")


def test_named_device_substring():
    d, how = ad.resolve_speaker("Razer Barracuda X Chroma", OUT, DEFAULT)
    assert (d["index"], how) == (36, "named")


def test_missing_name_falls_back_to_windows_default():
    d, how = ad.resolve_speaker("Razer Barracuda X Chroma", OUT[:3], DEFAULT)
    assert (d["index"], how) == (34, "not_found")


def test_no_default_known():
    assert ad.resolve_speaker("", OUT, None) == (None, "no_default")


def test_choice_names_are_unique_wasapi_without_loopback():
    out = OUT + [{"index": 49, "name": "Speakers (Focusrite USB Audio) [Loopback]", "host_api": "Windows WASAPI"}]
    assert ad.output_choice_names(out) == [
        "Speakers (Focusrite USB Audio)", "CABLE Input (VB-Audio Virtual Cable)", "Headphones (Razer Barracuda X Chroma)"]
    assert ad.input_choice_names([{"name": "Analogue 1 + 2 (Focusrite USB Audio)"},
                                  {"name": "Analogue 1 + 2 (Focusrite USB Audio)"}]) == ["Analogue 1 + 2"]
