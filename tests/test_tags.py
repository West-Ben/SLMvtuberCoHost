import re
from pathlib import Path

import pytest

import tags

ROOT = Path(__file__).resolve().parent.parent


def test_vocabularies_match_spec():
    assert tags.EXPRESSIONS == {
        "joy", "happy", "anger", "angry", "relaxed",
        "surprised", "surprise", "concern", "sad", "sadness",
    }
    assert tags.ANIMATIONS == {
        "laugh", "bounce", "think", "done", "agree",
        "greetings", "wave", "head_tilt", "tilt", "shrug",
        "lookAtScreen", "nod",
    }
    assert tags.VOCAL_TAGS == {
        "sigh", "groan", "chuckle", "gasp", "laugh",
        "sniff", "cough", "shush", "clear throat",
    }
    assert len(tags.SLOT_MAP) == 32
    assert tags.BLANK_SLOT == "<unused31>"
    assert tags.SLOT_MAP["<unused0>"] == ("expr", "concern")
    assert tags.SLOT_MAP["<unused3>"] == ("expr", "joy")
    assert tags.SLOT_MAP["<unused11>"] == ("anim", "bounce")
    assert tags.SLOT_MAP["<unused20>"] == ("anim", "lookAtScreen")
    assert tags.SLOT_MAP["<unused21>"] == ("anim", "nod")
    assert tags.SLOT_MAP["<unused22>"] == ("vocal", "laugh")
    assert tags.SLOT_MAP["<unused29>"] == ("vocal", "clear throat")
    assert tags.SLOT_MAP["<unused30>"] == ("vocal", "shush")
    assert tags.SLOT_MAP["<unused31>"] == ("control", "blank")
    assert tags.resolve_slot("<unused31>") == ("control", "blank")
    assert tags.slot_for("control", "blank") == "<unused31>"
    assert tags.ACTION_TO_SLOT[("control", "blank")] == "<unused31>"


def test_neutral_aliases_to_relaxed_by_default():
    assert tags.TAG_ALIASES["neutral"] == "relaxed"
    assert tags.resolve("expr", "neutral") == "relaxed"


@pytest.mark.parametrize("kind,name,expected", [
    ("expr", "joy", "joy"),
    ("expr", "JOY", "joy"),
    ("expr", " surprised ", "surprised"),
    ("anim", "head tilt", "head_tilt"),
    ("anim", "head-tilt", "head_tilt"),
    ("anim", "lookAtScreen", "lookAtScreen"),
    ("anim", "nod", "nod"),
    ("anim", "thinking", "think"),
    ("expr", "thinking", None),      # alias target is an anim, not valid as expr
    ("anim", "neutral", None),       # alias target is an expr, not valid as anim
    ("expr", "dance_1", None),
    ("bogus", "joy", None),
])
def test_resolve(kind, name, expected):
    assert tags.resolve(kind, name) == expected


def test_aliases_point_at_real_tags():
    for src, dst in tags.TAG_ALIASES.items():
        assert dst in tags.EXPRESSIONS or dst in tags.ANIMATIONS, (src, dst)


@pytest.mark.parametrize("text,expected", [
    ("<unused3> nice shot", True),
    ("<unused3><unused11> nice shot", True),
    ("nice <unused3> shot", False),
    ("<unused3> nice <unused11> shot", False),
    ("no tags here", False),
    ("<unused3>", True),
    ("<unused25> <unused1> again?", False),   # vocal slot is spoken content, so expr slot is mid-line
    ("<unused21><unused31>", True),
    ("<unused31>", False),
    ("<unused3><unused21><unused31>", True),
    ("hello <unused21><unused31>", False),
])
def test_is_leading_only(text, expected):
    assert tags.is_leading_only(text) is expected


def test_find_tags_order_and_kinds():
    found = tags.find_tags("a <unused3> b <unused16> c <unused22> d <unused31>")
    assert [(k, n) for _, _, k, n in found] == [("expr", "joy"), ("anim", "wave")]
    assert tags.BODY_SLOT_RE.findall("<unused3> <unused21> <unused22> <unused31>") == ["<unused3>", "<unused21>"]
    assert tags.VOCAL_SLOT_RE.findall("<unused22> <unused31>") == ["<unused22>"]


def test_annotate_human_readable():
    assert tags.annotate("<unused11> that was so funny! <unused3> <unused22>") == (
        "[animation_bounce] that was so funny! [expression_joy] [laugh]"
    )
    assert tags.annotate("<unused31>") == "[blank]"
    assert tags.annotate("<unused21><unused31>") == "[animation_nod][blank]"


def test_vocal_regex():
    assert tags.VOCAL_TAG_RE.findall("[sigh] ok [clear throat] [nope]") == ["sigh", "clear throat"]


def test_grammar_summary_lists_every_tag():
    s = tags.grammar_summary()
    for name in tags.EXPRESSIONS | tags.ANIMATIONS | tags.VOCAL_TAGS:
        assert name in s


def test_grammar_hash_stable():
    import hashlib
    assert tags.grammar_hash() == tags.grammar_hash()
    assert re.fullmatch(r"[0-9a-f]{12}", tags.grammar_hash())
    expected_blob = "|".join([
        ",".join(tags.EXPRESSION_ORDER),
        ",".join(tags.ANIMATION_ORDER),
        ",".join(tags.VOCAL_ORDER),
        tags.BLANK_SLOT,
        ",".join(f"{k}>{v}" for k, v in sorted(tags.TAG_ALIASES.items())),
        tags.DEFAULT_EXPRESSION,
        str(tags.MAX_ACT_GROUPS),
        "single-token-slots-v4",
    ])
    assert tags.grammar_hash() == hashlib.sha256(expected_blob.encode("utf-8")).hexdigest()[:12]


def test_placement_rule_documented():
    assert "clause boundaries" in tags.PLACEMENT_RULE and "never mid-phrase" in tags.PLACEMENT_RULE
    assert tags.LEADING_ONLY_FLAG_SHARE == 0.40
    assert tags.MAX_ACT_GROUPS == 4


def test_norm_vocal():
    assert tags.norm_vocal("  Clear   Throat ") == "clear throat"
    assert tags.norm_vocal("sush") == "shush"
    assert tags.is_vocal("[sigh]".strip("[]"))


# Guardrail: tags.py is the only module that defines tag vocabularies.
_DEFINITION_PATTERNS = [
    re.compile(r"""^\s*\w*(EXPR|ANIM|VOCAL)\w*\s*=\s*(frozenset|set|\{|\[)""", re.M),
]
_PROJECT_PY = [
    p for p in ROOT.rglob("*.py")
    if not any(part in {"bak", "backups", "tests", "__pycache__", ".venv"} for part in p.relative_to(ROOT).parts)
]


@pytest.mark.parametrize("path", _PROJECT_PY, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_other_module_defines_tag_sets(path):
    legacy = {"server.py", "legacy_text_path.py", "rachel_tools.py"}
    if path.name == "tags.py" or path.name in legacy:
        pytest.skip("tags.py itself / legacy text path")
    src = path.read_text(encoding="utf-8", errors="ignore")
    for pat in _DEFINITION_PATTERNS:
        assert not pat.search(src), f"{path.name} defines a tag set; import it from tags.py"
