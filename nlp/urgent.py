"""Deterministic urgent-phrase matcher. A hit is sufficient to escalate."""

from __future__ import annotations

import re
from typing import Literal

from nlp.fold import fold_spoken
from nlp.phonetic import jaro_winkler, metaphone
from server.config import Settings

# "It's not an emergency" is the one negation callers use to correct us.
_NOT_ONE = re.compile(r"\b(?:not (?:an |a )?|no |isn't an |non[- ])(?:medical )?emergency\b")

# What the recognizer writes for an urgent phrase when it loses the first sound.
# Each pair came from synthetic callers saying the phrase aloud; see
# evals/spoken/urgent.py. A wrong hit costs one question, a miss costs far more.
_HEARD_AS = tuple(
    (re.compile(rf"\b(?:{heard})\b"), meant)
    for heard, meant in (
        (
            r"(?:chess|chests|test|tests|cast|just|jest|first) (?:is |as )?pain(?:s|ed|ted)?",
            "chest pain",
        ),
        (r"chest paint\w*", "chest pain"),
        (r"(?:chess|test|just|jest|this|his) (?:tightness|pressure)", "chest tightness"),
        (r"(?:my|which|chess|test) (?:just|test|jest) hurt\w*", "chest hurts"),
        (r"^(?:just|test) hurt\w*", "chest hurts"),
        (r"(?:chess|test|just|cast) (?:is|as) (?:hurting|tight)", "chest is tight"),
        (r"(?:oppression|depression|for sure) in my chest", "pressure in my chest"),
        (r"(?:she|he|they|we|it)(?:'ll| will) wake up|^(?:won't|will) wake up", "won't wake up"),
        (r"(?:leading|reading|bleed|pleading) (?:heavily|badly)", "bleeding heavily"),
        (
            r"(?:won't|what|wolf|one|not) stop (?:leading|reading|bleeding|pleading)",
            "won't stop bleeding",
        ),
        (r"(?:had|have|can) stop(?:ped)? the bleeding", "can't stop the bleeding"),
        (
            r"(?:cough|copp|hopp|vomit|bomb|throw|hurry)ing (?:up |of |at |off )?blood",
            "coughing up blood",
        ),
        (
            r"severe (?:a |an |or |the )?"
            r"(?:[ao]?\s?le\w*gic|elegic|logic|olegic|allerg\w*)(?: reaction)?",
            "severe allergic reaction",
        ),
        (
            r"severe \w+ (?:reaction|degree action)|severe or degree action",
            "severe allergic reaction",
        ),
        (
            r"(?:throat|fruit|wrote|root|vrote|protus|brother|for it) (?:is |was |his |a |the )?"
            r"(?:closing|swelling)",
            "throat is closing",
        ),
        (
            r"(?:anna?|and a|and|in a|an)? ?\w*(?:phylaxis|phalaxis|philaxis|fellaxus)",
            "anaphylaxis",
        ),
        (r"(?:this|these|faces|face) (?:is )?drooping", "face is drooping"),
        (
            r"(?:slurring|throwing|serving|slurried) (?:his|her|my|their) words",
            "slurring his words",
        ),
        (r"too many pills", "took too many pills"),
        (r"(?:been|was|is|i'm|got) poison(?:ed)?|^poison", "poisoned"),
        (
            r"(?:to|wanna|want|gonna|going) (?:in|and|and in) my life|^(?:in|and) my life$",
            "end my life",
        ),
        (r"(?:to|wanna) (?:till|kiel|kills?) myself|^till myself", "kill myself"),
        (r"(?:to|a|he) recital", "suicidal"),
        (r"(?:can|camp|kept|hint) (?:breathe\w*|brief)", "can't breathe"),
        (r"(?:shore|short|sure|eager|furn)\w* of breath", "shortness of breath"),
    )
)

_WHOSE = r"(?:my|his|her|their|the|your|our)"
_SELF = r"(?:myself|himself|herself|themselves)"

# Other ways to say it. "emergency" and "suicidal" stand for the two scripts.
_SAID_AS = tuple(
    (re.compile(rf"\b(?:{said})\b"), meant)
    for said, meant in (
        # Breathing and choking.
        (r"(?:stopped|stops|barely|hardly|isn't|not) (?:been )?breathing", "emergency"),
        (r"(?:can|could) (?:hardly|barely) breathe", "emergency"),
        (r"(?:can't|couldn't|hardly|barely) (?:catch|get) .{0,8}(?:breath|air)", "emergency"),
        (r"(?:hurts?|painful|hard|struggl\w+|fighting) to breathe", "emergency"),
        (r"gasping|chok(?:ing|ed)|joking on|suffocat\w+|drown(?:ing|ed)", "emergency"),
        (r"turn(?:ing|ed|s) (?:blue|purple|gr[ae]y)", "emergency"),
        # Chest and heart.
        (r"chest (?:\w+ ){0,3}(?:hurt\w*|pain\w*|tight\w*|heavy|squeez\w+)", "emergency"),
        (
            r"(?:pain|pains|pressure|tightness|heaviness|squeezing|burning) (?:\w+ ){0,2}"
            rf"(?:in|on|across) {_WHOSE} chest",
            "emergency",
        ),
        (r"(?:just|test) feels (?:\w+ )?(?:tight|heavy)", "emergency"),
        (r"heart (?:has |just )?stopped|cardiac arrest", "emergency"),
        # Unconscious, stroke, seizure.
        (r"collaps(?:ed|ing)|blacked out|knocked out", "emergency"),
        (r"(?:not|isn't|won't|stopped) respond(?:ing)?", "emergency"),
        (r"(?:isn't|not|is a|won't|can't|couldn't) (?:wake|waking) (?:\w+ )?up", "emergency"),
        (r"droop\w*|convuls\w+|seizing|seizures", "emergency"),
        (r"wors[et] headache|can't (?:speak|talk|see) (?:all of a sudden|suddenly)", "emergency"),
        # Bleeding, injuries, poison.
        (r"bleeding (?:a lot|everywhere|out|profusely|very|so much|really)", "emergency"),
        (
            r"(?:bl?eeding|breeding|leading|reading) (?:won't|will not|doesn't|isn't) stop\w*",
            "emergency",
        ),
        (
            r"(?:lots?|pool|puddle|losing|lost|covered in|so much|too much) (?:\w+ ){0,3}blood",
            "emergency",
        ),
        (r"(?:cough|spit|throw|vomit)\w* (?:\w+ ){0,2}blood", "emergency"),
        (
            r"(?:burn(?:ed|t) (?:very )?bad(?:ly)?|bad(?:ly)? burn(?:ed|t)?|severe burns?)",
            "emergency",
        ),
        (
            r"(?:been|was|got) (?:shot|stabbed|electrocuted|hit by a car|run over)|gunshot",
            "emergency",
        ),
        (
            r"(?:swallowed|drank|drunk|ate) (?:\w+ ){0,3}"
            r"(?:bleach|poison|detergent|batter\w+|antifreeze|chemicals?|pills)",
            "emergency",
        ),
        (r"(?:bottle|handful|bunch|box) of (?:\w+ )?(?:pills|tablets|medicine)", "emergency"),
        (
            r"(?:tongue|tong|ton|throat|lips?) (?:\w+ ){0,2}(?:swell\w*|clos\w+|well enough)",
            "emergency",
        ),
        # Birth, and asking outright.
        (r"in labor|water (?:just |has )?broken?|contractions", "emergency"),
        (r"ambulance|paramedics?", "emergency"),
        (
            r"(?:call|dial|coal) (?:nine|mine|nigh|nime|them|9) (?:one|1) (?:one|1)|call 911",
            "emergency",
        ),
        # A crisis, one's own or somebody else's.
        (rf"(?:kill|killing|hang|hanging|shoot|shooting|harming|cutting) {_SELF}", "suicidal"),
        (
            r"(?:wants?|going|threatening|trying|tried) (?:to )?(?:hurt|harm)(?:ing)? "
            r"(?:himself|herself|themselves)",
            "suicidal",
        ),
        (r"(?:don't|do not) (?:want to|wanna) (?:live|exist|be alive|go on|wake up)", "suicidal"),
        (r"(?:don't|do not) (?:want to|wanna) be (?:here )?any ?more", "suicidal"),
        (
            r"better off (?:dead|without me)|no reason to live|nothing (?:left )?to live for",
            "suicidal",
        ),
        (r"(?:want|won't|was|going|ready|wanna) (?:to )?(?:end|and) (?:it|at) all", "suicidal"),
        (rf"(?:end|ending|take|taking) {_WHOSE} (?:own )?life", "suicidal"),
        (r"(?:won't|want to|want) my life$|feel so saddle", "suicidal"),
    )
)

# Words that are often an emergency and often are not. One question settles it.
_RED_FLAG = re.compile(
    r"\b(?:"
    + "|".join(
        (
            # The body stopped doing something.
            r"(?:can't|cannot|couldn't|won't|not able to|unable to|stopped) (?:\w+ )?(?:feel|move|"
            r"speak|talk|see|stand|walk|swallow|stay awake|wake|stop)",
            r"(?:can't|cannot) (?:keep|get) (?:him|her|them) (?:awake|up)|hard to wake|"
            r"wak(?:e|ing) up$",
            r"won't stop|unconscious|faint|dizzy|numb|paraly\w+|confused|delirious",
            r"sudden(?:ly)?|all at once",
            # Blood, breath, heart, skin.
            r"bleed\w*|breath\w*|blood(?! (?:pressure|press your|tests?|work|draw|sugar|type|panel|"
            r"drive|thinners?|count|samples?))",
            r"heart (?:is )?(?:racing|pounding|beating|fluttering)|"
            r"lips? (?:\w+ )?(?:look\w*|are|is) (?:blue|gr[ae]y|purple|pale)",
            r"(?:face|eyes?|lips?|tongue|throat) (?:\w+ ){0,3}(?:swollen|swelling)|"
            r"allergic reaction|stiff neck|very high fever|"
            # "My purse closing" was a throat, over noise.
            r"my \w+ (?:is |was )?closing",
            r"(?:throw|threw|thrown)\w* up|vomit\w*",
            # Pain that is more than an ache.
            r"(?:terrible|severe|awful|horrible|worst|unbearable|extreme|excruciating|sharp|"
            r"so much|really bad|a lot of) (?:\w+ )?pain|severe\w*|unbearable",
            # Accidents and poison.
            r"hi[dt] (?:my|his|her|their) head|bump\w* (?:my|his|her|their) head|"
            r"(?:bad|nasty|deep) (?:fall|cut|wound|burn)|cut (?:myself|himself|herself)$|"
            r"fell (?:down|off|from|and)|(?:car )?(?:crash|accident|wreck)$|(?:car|bike) "
            r"(?:crash|accident|wreck)|smoke|under ?water|under the water|fire",
            r"(?:bad|badly|seriously|really) (?:hurt|injured|burned)|stuck in (?:my|his|her|their) "
            r"throat",
            r"(?:drank|drunk|swallowed|overdos\w+)|having (?:a|an) (?:fit|attack|episode)",
            # Despair.
            r"(?:want|going) to (?:go|come|care|cure|call|cool|curl) myself|life anymore",
            r"(?:wish|better if) i (?:were|was) dead|hopeless|a burden|feel (?:so )?trapped|"
            r"(?:can't|cannot) (?:take|do|go on)(?: it| this)? any ?more|"
            r"(?:no|a) reason to (?:live|go on)|hurt (?:someone|somebody|people)",
        )
    )
    + r")\b"
)

Urgency = Literal["medical", "crisis", ""]

DEFAULT_KEYWORDS = tuple(
    item.strip() for item in str(Settings.model_fields["urgent_keywords"].default).split(",")
)
CRISIS_KEYWORDS = tuple(
    item.strip() for item in str(Settings.model_fields["crisis_keywords"].default).split(",")
)


def keyword_list(settings: Settings | None = None) -> tuple[str, ...]:
    """Every urgent phrase, medical and crisis. Also used to bias the recognizer."""
    if settings is None:
        return (*DEFAULT_KEYWORDS, *CRISIS_KEYWORDS)
    parts = tuple(
        item.strip()
        for item in f"{settings.urgent_keywords},{settings.crisis_keywords}".split(",")
        if item.strip()
    )
    return parts if parts else (*DEFAULT_KEYWORDS, *CRISIS_KEYWORDS)


def urgency(text: str, settings: Settings | None = None) -> Urgency:
    """Which script to read: 911 for a medical emergency, 988 for a crisis."""
    crisis = settings.crisis_keywords.split(",") if settings is not None else CRISIS_KEYWORDS
    if spoken_has_urgent(text, tuple(crisis)):
        return "crisis"
    return "medical" if spoken_has_urgent(text, keyword_list(settings)) else ""


def may_be_urgent(text: str) -> bool:
    """Worth asking "Are you having a medical emergency right now?" """
    return _RED_FLAG.search(_NOT_ONE.sub(" ", fold_spoken(text))) is not None


def spoken_has_urgent(text: str, keywords: tuple[str, ...] | None = None) -> bool:
    """Phrase match that forgives one misheard word in a multi-word phrase.

    The recognizer writes "chest pane" and "chest paint" for "chest pain". Negation
    and past tense are not stripped: asking once too often is the cheap mistake.
    ``chest`` alone does not match, and single-word phrases must match exactly.
    """
    said = _NOT_ONE.sub(" ", fold_spoken(text)).strip()
    for heard, meant in (*_HEARD_AS, *_SAID_AS):
        said = heard.sub(meant, said)
    words = said.split()
    for keyword in keywords if keywords is not None else keyword_list(None):
        needle = fold_spoken(keyword).split()
        if needle and _contains(words, needle):
            return True
    return False


def _contains(words: list[str], needle: list[str]) -> bool:
    for start in range(len(words) - len(needle) + 1):
        window = words[start : start + len(needle)]
        if window == needle:
            return True
        if len(needle) > 1 and all(map(_sounds_like, window, needle)):
            misheard = sum(a != b for a, b in zip(window, needle, strict=True))
            if misheard == 1:
                return True
    return False


def _sounds_like(heard: str, wanted: str) -> bool:
    if heard == wanted:
        return True
    if len(wanted) < 4 or heard[:1] != wanted[:1]:
        return False
    similar = jaro_winkler(heard, wanted)
    return similar >= 0.93 or (similar >= 0.8 and metaphone(heard) == metaphone(wanted))


def says_not_urgent(text: str) -> bool:
    return _NOT_ONE.search(fold_spoken(text)) is not None
