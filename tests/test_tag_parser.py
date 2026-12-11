"""Response parser: raw single-token reply → Plan of Speak / Vocal / Act steps."""

import json
import random

import pytest

import tags
from tag_parser import Act, Plan, Speak, Vocal, parse

# <unused19>=anim:shrug, <unused1>=expr:sad, <unused25>=vocal:sigh
EX1 = "Ben you need to use your alt, <unused19><unused1> <unused25> he never listens."
# <unused10>=anim:laugh, <unused22>=vocal:laugh
EX2 = "<unused10><unused22> that was a great move!"
# <unused11>=anim:bounce, <unused3>=expr:joy, <unused22>=vocal:laugh
EX3 = "<unused11> that was so funny! <unused3> <unused22>"


# ─── Worked examples ──────────────────────────────────────

def test_worked_example_1():
    p = parse(EX1)
    assert p.steps == [
        Speak("Ben you need to use your alt,"),
        Act(expr="sad", anim="shrug"),
        Vocal("sigh"),
        Speak("he never listens."),
    ]
    assert p.flags == []


def test_worked_example_2():
    p = parse(EX2)
    assert p.steps == [Act(anim="laugh"), Vocal("laugh"), Speak("that was a great move!")]
    assert p.flags == []


def test_worked_example_3_bounce_speak_joy_laugh():
    p = parse(EX3)
    assert p.steps == [
        Act(anim="bounce"),
        Speak("that was so funny!"),
        Act(expr="joy"),
        Vocal("laugh"),
    ]
    assert p.flags == []


def test_tag_order_inside_group_does_not_matter():
    swapped = EX1.replace("<unused19><unused1>", "<unused1><unused19>")
    assert parse(swapped).steps == parse(EX1).steps


def test_whitespace_between_group_tags_still_one_group():
    assert parse("ok. <unused1>   <unused19> <unused25> fine then.").steps == [
        Speak("ok."), Act(expr="sad", anim="shrug"), Vocal("sigh"), Speak("fine then."),
    ]


# ─── Shapes ───────────────────────────────────────────────

@pytest.mark.parametrize("raw,steps", [
    ("we lost that one. <unused25><unused27> again.",
     [Speak("we lost that one."), Vocal("sigh"), Vocal("groan"), Speak("again.")]),
    ("<unused25> i guess we're doing this",
     [Vocal("sigh"), Speak("i guess we're doing this")]),
    ("nice one ben. <unused3> you earned that one.",
     [Speak("nice one ben."), Act(expr="joy"), Speak("you earned that one.")]),
    ("<unused22>", [Vocal("laugh")]),
    ("that's so dumb. <unused10>", [Speak("that's so dumb."), Act(anim="laugh")]),
    ("that's so dumb. <unused10><unused22>", [Speak("that's so dumb."), Act(anim="laugh"), Vocal("laugh")]),
    ("<unused8> wait what just happened",
     [Act(expr="surprised"), Speak("wait what just happened")]),
    ("<unused19><unused1><unused25><unused27> whatever you say",
     [Act(expr="sad", anim="shrug"), Vocal("sigh"), Vocal("groan"), Speak("whatever you say")]),
    ("<unused29> anyway", [Vocal("clear throat"), Speak("anyway")]),
    ("<unused30> keep it down", [Vocal("shush"), Speak("keep it down")]),
])
def test_shapes(raw, steps):
    assert parse(raw).steps == steps


def test_punctuation_stays_with_its_text():
    assert parse("nice <unused3>.").steps == [Speak("nice."), Act(expr="joy")]
    assert parse("ok <unused3>, you win.").steps == [Speak("ok,"), Act(expr="joy"), Speak("you win.")]


def test_whitespace_is_collapsed():
    assert parse("  so   that   happened  ").steps == [Speak("so that happened")]


def test_punctuation_between_tags_splits_groups():
    p = parse("a b c, <unused3>, <unused16> d e f")
    assert [type(s) for s in p.steps] == [Speak, Act, Act, Speak]


def test_duplicate_kind_in_group_overrides_and_flags():
    p = parse("well. <unused3><unused1> fine then ok")
    assert p.steps[1] == Act(expr="sad")
    assert "dup_in_group:expr" in p.flags


def test_act_groups_capped_at_four():
    raw = " ".join(f"line {i} here. <unused3>" for i in range(6)) + " end of it"
    p = parse(raw)
    assert sum(isinstance(s, Act) for s in p.steps) == tags.MAX_ACT_GROUPS == 4
    assert "act_cap:2" in p.flags


# ─── Degradation (strict single-token: no legacy brace/bracket tags) ───

@pytest.mark.parametrize("raw,steps,flag", [
    ("<unused99> sure buddy", [Speak("sure buddy")], "unknown_tag:<unused99>"),
    ("{expr:joy} sure buddy", [Speak("sure buddy")], "malformed"),
    ("{anim:wave} sure buddy", [Speak("sure buddy")], "malformed"),
    ("nice {joy} shot here", [Speak("nice shot here")], "malformed"),
    ("[sigh] okay then", [Speak("okay then")], "unknown_vocal:sigh"),
    ("[EMOTION: joy] okay then", [Speak("okay then")], "unknown_vocal:emotion: joy"),
    ("<|channel>thought\nhmm<channel|>rip <unused1> her", [Speak("rip"), Act(expr="sad"), Speak("her")], "leak"),
    ("nice<turn|><|turn>user\nhi", [Speak("nice user hi")], "leak"),
    ('ok <|tool_call>call:x{a:<|"|>b<|"|>}<tool_call|> sure', [Speak("ok sure")], "leak"),
])
def test_degrades_without_raising(raw, steps, flag):
    p = parse(raw)
    assert p.steps == steps
    if flag:
        assert flag in p.flags, p.flags


@pytest.mark.parametrize("raw", ["", "   ", "<unused3>", "<unused16><unused1>", "<|channel>x<channel|>",
                                 ". , !", None, "<unused3> . <unused16>"])
def test_no_speak_and_no_vocal_is_noop(raw):
    p = parse(raw)
    assert p.is_noop and p.steps == []
    assert not p.is_blank and not p.has_audio and not p.has_action
    assert "empty" in p.flags


def test_blank_sentinel_pure_and_act_only():
    pure = parse("<unused31>")
    assert pure.steps == []
    assert pure.flags == []
    assert pure.is_blank is True
    assert pure.has_audio is False
    assert pure.has_action is False
    assert pure.is_noop is True

    nod = parse("<unused21><unused31>")
    assert nod.steps == [Act(anim="nod")]
    assert nod.flags == []
    assert nod.is_blank is True
    assert nod.has_audio is False
    assert nod.has_action is True
    assert nod.is_noop is False

    combo = parse("<unused3><unused21><unused31>")
    assert combo.steps == [Act(expr="joy", anim="nod")]
    assert combo.flags == []
    assert combo.is_blank is True
    assert combo.has_audio is False
    assert combo.has_action is True
    assert combo.is_noop is False

    split = parse("<unused3><unused31><unused21>")
    assert split.steps == [Act(expr="joy"), Act(anim="nod")]
    assert split.is_blank is True
    assert split.has_action is True
    assert split.is_noop is False

    for raw in ("  <unused31> . ! ", "<unused31><unused31>"):
        p = parse(raw)
        assert p.steps == [] and p.flags == []
        assert p.is_blank is True and p.is_noop is True

    unk = parse("<unused99><unused31>")
    assert unk.steps == [] and unk.flags == ["unknown_tag:<unused99>"]
    assert unk.is_blank is True and unk.is_noop is True


@pytest.mark.parametrize("raw,steps", [
    ("<unused31> hello", [Speak("hello")]),
    ("<unused21><unused31>hello", [Act(anim="nod"), Speak("hello")]),
    ("<unused22><unused31>", [Vocal("laugh")]),
])
def test_blank_combined_with_audio_has_audio(raw, steps):
    p = parse(raw)
    assert p.steps == steps
    assert p.flags == []
    assert p.is_blank is True
    assert p.has_audio is True
    assert p.is_noop is False


def test_plan_is_json_serializable_and_round_trips():
    p = parse(EX1)
    d = p.to_dict()
    assert "is_blank" not in d
    blob = json.dumps(d)
    assert Plan.from_dict(json.loads(blob)) == p
    assert json.loads(blob)["steps"][1] == {"type": "act", "expr": "sad", "anim": "shrug"}

    legacy = Plan.from_dict({"steps": [{"type": "speak", "text": "hi"}], "flags": []})
    assert legacy.is_blank is False and legacy.steps == [Speak("hi")]

    for raw in ("<unused31>", "<unused21><unused31>"):
        bp = parse(raw)
        bd = bp.to_dict()
        assert bd["is_blank"] is True
        assert Plan.from_dict(json.loads(json.dumps(bd))) == bp


def test_text_property_is_spoken_order():
    assert parse(EX1).text == "Ben you need to use your alt, [sigh] he never listens."


def test_parser_never_inserts_reset_steps():
    p = parse("<unused1> ugh fine then.")
    assert p.steps == [Act(expr="sad"), Speak("ugh fine then.")]


# ─── Fuzz ─────────────────────────────────────────────────

_ALPHABET = list("abc xyz{}[]<>|:._-!?,\n\t") + [
    "<unused0>", "<unused3>", "<unused11>", "<unused19>", "<unused22>", "<unused25>", "<unused30>",
    "<unused31>", "<unused99>", "<|channel>", "<channel|>", "<|turn>", "<turn|>",
    "<|tool_call>", "<tool_call|>", "{expr:sad}", "[sigh]", "é", "\U0001f600", "\x00",
]


@pytest.mark.parametrize("seed", range(400))
def test_fuzz_never_raises(seed):
    rnd = random.Random(seed)
    raw = "".join(rnd.choice(_ALPHABET) for _ in range(rnd.randint(0, 80)))
    p = parse(raw)
    json.dumps(p.to_dict())
    assert sum(isinstance(s, Act) for s in p.steps) <= tags.MAX_ACT_GROUPS
    for s in p.steps:
        if isinstance(s, Speak):
            assert s.text and s.text == s.text.strip()
            assert not any(c in s.text for c in "{}[]") and "<|" not in s.text and "|>" not in s.text
        elif isinstance(s, Vocal):
            assert s.tag in tags.VOCAL_TAGS
        else:
            assert s.expr or s.anim
            assert s.expr is None or s.expr in tags.EXPRESSIONS
            assert s.anim is None or s.anim in tags.ANIMATIONS
    if not p.has_audio:
        if p.is_blank:
            assert all(isinstance(s, Act) for s in p.steps)
        else:
            assert p.steps == []


def test_orphan_channel_close_drops_leaked_thinking():
    p = parse("I need to respond to Ben.\nNo help offered.<channel|>yeah i can hear you. <unused3>")
    assert p.steps[0] == Speak("yeah i can hear you.")
    assert "leak" in p.flags
