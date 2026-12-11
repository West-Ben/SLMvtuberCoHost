"""
tags.py — the ONLY definition of Rachel's inline single-token action & vocal grammar.

Imported by the runtime parser (tag_parser.py), the training logger, the
reviewer, the dataset builder, eval_gate and prompt_format (which renders the
grammar into the system prompt). No other module may define tag sets — if you
need a tag list, import it from here.

Grammar (32 atomic Gemma 4 slots, vocab_size unchanged):
  <unused0>..<unused9>   facial expression; holds from that point until the next expression
  <unused10>..<unused21> one-shot body animation; fires simultaneously with the next audio clip
  <unused22>..<unused30> Chatterbox Turbo vocal tag; expanded to [vocal] for TTS
  <unused31>             control: blank (do not speak on this turn)

Pure module: no I/O beyond reading two optional env vars at import.
"""

import hashlib
import os
import re

# ─── Ordered 32-slot single-token tables (matches rachel-V8 action_map.json + BLANK) ──

EXPRESSION_ORDER: tuple[str, ...] = (
    "concern", "sad", "sadness", "joy", "happy",
    "anger", "angry", "relaxed", "surprised", "surprise",
)

ANIMATION_ORDER: tuple[str, ...] = (
    "laugh", "bounce", "think", "done", "agree", "greetings",
    "wave", "head_tilt", "tilt", "shrug", "lookAtScreen", "nod",
)

# Chatterbox Turbo vocal tags (server.py VOCAL_TAG_TO_EXPRESSION uses "shush").
VOCAL_ORDER: tuple[str, ...] = (
    "laugh", "chuckle", "cough", "sigh", "gasp",
    "groan", "sniff", "clear throat", "shush",
)

EXPRESSIONS = frozenset(EXPRESSION_ORDER)
ANIMATIONS = frozenset(ANIMATION_ORDER)
VOCAL_TAGS = frozenset(VOCAL_ORDER)

BLANK_SLOT = "<unused31>"

# Slot token ("<unused0>".."<unused31>") -> (kind, canonical_name)
#   kind in {"expr", "anim", "vocal", "control"}
SLOT_MAP: dict[str, tuple[str, str]] = {
    **{f"<unused{i}>": ("expr", name) for i, name in enumerate(EXPRESSION_ORDER)},
    **{f"<unused{i + len(EXPRESSION_ORDER)}>": ("anim", name) for i, name in enumerate(ANIMATION_ORDER)},
    **{
        f"<unused{i + len(EXPRESSION_ORDER) + len(ANIMATION_ORDER)}>": ("vocal", name)
        for i, name in enumerate(VOCAL_ORDER)
    },
    BLANK_SLOT: ("control", "blank"),
}

# Reverse lookup: (kind, canonical_name) -> "<unusedN>"
ACTION_TO_SLOT: dict[tuple[str, str], str] = {v: k for k, v in SLOT_MAP.items()}

# Expression used when nothing else is set (and the target of "neutral").
DEFAULT_EXPRESSION = os.getenv("RACHEL_DEFAULT_EXPRESSION", "relaxed")

# Kept for downstream consumers/tests that query canonical alias resolution.
TAG_ALIASES: dict[str, str] = {
    "neutral":    os.getenv("RACHEL_NEUTRAL_ALIAS", DEFAULT_EXPRESSION),
    "excited":    "joy",
    "excitement": "joy",
    "mad":        "angry",
    "shocked":    "surprised",
    "worried":    "concern",
    "thinking":   "think",
    "hello":      "greetings",
    "hi":         "wave",
}

# ─── Placement rule ───────────────────────────────────────

MAX_ACT_GROUPS = 4          # action groups per reply; extras dropped by the parser
LEADING_ONLY_FLAG_SHARE = 0.40
MIN_CHUNK_WORDS = 3         # speech chunks between beats should be complete phrases
MAX_BEATS_PER_REPLY = 2     # reviewer: more than this reads as twitchy

# Speech before a group must end with one of these for the group to sit on a clause boundary.
CLAUSE_END = ",.!?;:…—–-"

PLACEMENT_RULE = (
    "An action beat is an adjacent expression/animation single-token slot (<unused0>..<unused21>), "
    "optionally followed directly by a vocal slot (<unused22>..<unused30>) or spoken phrase that plays with it. "
    "Groups sit at clause boundaries only — the start, the end, or right after a "
    "comma/period/etc. — never mid-phrase. Speech between beats should be complete "
    f"phrases of ~{MIN_CHUNK_WORDS}+ words. At most {MAX_ACT_GROUPS} groups per reply "
    f"(parser cap); the reviewer prefers ≤{MAX_BEATS_PER_REPLY}. Leading-only replies are "
    f"legal, but a batch with more than {int(LEADING_ONLY_FLAG_SHARE * 100)}% leading-only "
    "tagged replies is flagged."
)

# ─── Patterns ─────────────────────────────────────────────

# Matches any <unusedN> token; validity is checked against SLOT_MAP.
UNUSED_SLOT_RE = re.compile(r"<unused(\d+)>")

# Matches only the 22 body-action slots (<unused0>..<unused21>).
BODY_SLOT_RE = re.compile(
    "|".join(re.escape(tok) for tok, (kind, _) in sorted(SLOT_MAP.items(), key=lambda kv: -len(kv[0])) if kind in ("expr", "anim"))
)

# Matches only the 9 vocal slots (<unused22>..<unused30>).
VOCAL_SLOT_RE = re.compile(
    "|".join(re.escape(tok) for tok, (kind, _) in sorted(SLOT_MAP.items(), key=lambda kv: -len(kv[0])) if kind == "vocal")
)

# Matches expanded [vocal] text (e.g. in Plan.text / TTS clips).
VOCAL_TAG_RE = re.compile(
    r"\[(" + "|".join(re.escape(v) for v in sorted(VOCAL_TAGS, key=len, reverse=True)) + r")\]",
    re.IGNORECASE,
)

_KIND_SETS = {"expr": EXPRESSIONS, "anim": ANIMATIONS}


def norm_name(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def resolve(kind: str, name: str) -> str | None:
    """Canonical tag value for (kind, name), via alias map; None if invalid."""
    valid = _KIND_SETS.get(kind.lower())
    if valid is None:
        return None
    raw = name.strip()
    if raw in valid:
        return raw
    n = norm_name(raw)
    if n in valid:
        return n
    for v in valid:
        if v.lower() == n:
            return v
    alias = TAG_ALIASES.get(n)
    if alias in valid:
        return alias
    return None


def resolve_slot(token: str) -> tuple[str, str] | None:
    """Resolve '<unusedN>' -> (kind, canonical_name), or None if out of range."""
    return SLOT_MAP.get(token)


def slot_for(kind: str, name: str) -> str:
    """Return '<unusedN>' for (kind, name); raises KeyError if unknown."""
    return ACTION_TO_SLOT[(kind, name)]


def norm_vocal(name: str) -> str:
    n = re.sub(r"\s+", " ", name.strip().lower())
    return "shush" if n == "sush" else n


def is_vocal(name: str) -> bool:
    return norm_vocal(name) in VOCAL_TAGS


def find_tags(text: str) -> list[tuple[int, int, str, str]]:
    """[(start, end, kind, name)] for every body-action slot (<unused0>..<unused21>), in order."""
    out = []
    for m in UNUSED_SLOT_RE.finditer(text):
        hit = SLOT_MAP.get(m.group(0))
        if hit and hit[0] in ("expr", "anim"):
            out.append((m.start(), m.end(), hit[0], hit[1]))
    return out


def annotate(text: str) -> str:
    """Replace <unusedN> tokens with human-readable [expression_X] / [animation_X] / [vocal] / [blank] labels."""
    def _sub(m):
        hit = SLOT_MAP.get(m.group(0))
        if hit is None:
            return m.group(0)
        kind, name = hit
        if kind == "expr":
            return f"[expression_{name}]"
        if kind == "anim":
            return f"[animation_{name}]"
        if kind == "control":
            return "[blank]"
        return f"[{name}]"
    return UNUSED_SLOT_RE.sub(_sub, text)


def is_leading_only(text: str) -> bool:
    """True if the reply has ≥1 body-action slot and every one precedes the first spoken word or vocal."""
    found = find_tags(text)
    if not found:
        return False
    # Replace body-action and control (blank) slots with spaces; vocal slots count as spoken content.
    masked = BODY_SLOT_RE.sub(lambda m: " " * len(m.group(0)), text)
    masked = masked.replace(BLANK_SLOT, " " * len(BLANK_SLOT))
    first_vocal = VOCAL_SLOT_RE.search(masked)
    masked_no_vocals = VOCAL_SLOT_RE.sub(lambda m: " " * len(m.group(0)), masked)
    first_word = re.search(r"[A-Za-z0-9]", masked_no_vocals)
    starts = [m.start() for m in (first_word, first_vocal) if m is not None]
    if not starts:
        return True
    first_content = min(starts)
    return all(start < first_content for start, _, _, _ in found)


def grammar_summary() -> str:
    """Short single-token slot summary rendered into the runtime system prompt."""
    return (
        "Use single-token expression/animation slots inline when they fit (at most 1 each; "
        "expressions: " + ", ".join(EXPRESSION_ORDER) + "; "
        "animations: " + ", ".join(ANIMATION_ORDER) + ") "
        "and vocal sound slots sparingly (" + ", ".join(VOCAL_ORDER) + ")."
    )


def grammar_hash() -> str:
    """Stable short hash of the full 32-slot grammar; logged in rows and checked by preflight."""
    blob = "|".join([
        ",".join(EXPRESSION_ORDER),
        ",".join(ANIMATION_ORDER),
        ",".join(VOCAL_ORDER),
        BLANK_SLOT,
        ",".join(f"{k}>{v}" for k, v in sorted(TAG_ALIASES.items())),
        DEFAULT_EXPRESSION,
        str(MAX_ACT_GROUPS),
        "single-token-slots-v4",
    ])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]
