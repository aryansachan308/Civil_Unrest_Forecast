"""Civil Unrest Event Lexicon and Taxonomy (India / Farmers' Protest).

This module defines domain-specific lexicons, regular expressions, and helper
utilities for extracting civil unrest events, triggers, event types, scale, and
escalation levels from informal social media text.

Design Principles:
1. Pure Python standard library (re, typing) with zero third-party dependencies.
2. Domain-adapted for Indian civil unrest (incorporating Hinglish loanwords like
   'dharna', 'chakka jam', 'rail roko', 'bandh', 'lathicharge', 'morcha').
3. Strict filtering:
   - The generic movement reference (#FarmersProtest, Farmers' protest, etc.) is
     explicitly masked so it never triggers false-positive event classification.
   - Campaign hashtags (#BycottAdaniAmbani, #ReleaseDetainedFarmers) and retrospective
     discussions are sanitized to avoid flagging non-events.
4. Exposes standardized mappings to the project's canonical event_type schema:
   ['protest', 'blockade', 'boycott', 'strike/bandh', 'march/rally',
    'clash/violence', 'state_action', 'none']
"""

import re
from typing import Any, Dict, List, Optional, Pattern, Tuple

# ------------------------------------------------------------------------------
# 1. Generic Movement Masking & Noise Reduction Patterns
# ------------------------------------------------------------------------------
# 1.1 Generic campaign movement references (handles straight and curly apostrophes)
GENERIC_MOVEMENT_RE: Pattern = re.compile(
    r"#?\b(?:farmers?['’]?s?\s*protests?|farmer['’]?s?\s*protest\d*|kissan\s*andolan|kisan\s*andolan)\b",
    re.IGNORECASE,
)

# 1.2 Campaign call and advocacy hashtags (#BycottAdaniAmbani, #ReleaseDetainedFarmers)
CAMPAIGN_TAGS_RE: Pattern = re.compile(
    r"#?\b(?:bycott|boycott|release|free|support|standwith)[A-Z][a-zA-Z0-9_]*\b",
    re.IGNORECASE,
)

# 1.3 Retrospective references to past completed movement/protest
RETROSPECTIVE_RE: Pattern = re.compile(
    r"\b(?:after|during)\s+(?:a|the)\s+(?:year|months?|long)\s+of\s+(?:long\s+)?protests?\b"
    r"|\bthe\s+center\s+repealed\b.*?\bprotest\b",
    re.IGNORECASE,
)

# 1.4 Story / photoblog metadata (e.g. 'Humans of Delhi' feature descriptions)
BLOG_METADATA_RE: Pattern = re.compile(
    r"\bfull\s+story\s*[-–]\s*humansof[a-z]+.*",
    re.IGNORECASE,
)

# 1.5 Demand headlines followed by isolated topical keyword soup
DEMAND_TAGS_RE: Pattern = re.compile(
    r":\s*farmers\s+to\s+govt\s+protest\s+agitation\s+demonstration.*",
    re.IGNORECASE,
)

# 1.6 Opinion quotes followed only by campaign hashtags
OPINION_QUOTE_RE: Pattern = re.compile(
    r"^[A-Z][^:]+?:\s*[A-Z][a-zA-Z\s\.]+\s+(?:farmersprotest|bharatbandh|#)",
    re.IGNORECASE,
)

# 1.7 Retrospective / abstract references that should not be treated as live events
HISTORICAL_CONTEXT_RE: Pattern = re.compile(
    r"[^.!?]*(?:remembering|anniversary\s+of|commemorating|looking\s+back\s+at)[^.!?]*"
    r"(?:delhi\s+riots?|violence|protests?|clashes?)[^.!?]*[.!?]?",
    re.IGNORECASE,
)
ABSTRACT_RIGHTS_RE: Pattern = re.compile(
    r"[^.!?]*\b(?:right|freedom)\s+to\s+protest\b[^.!?]*[.!?]?",
    re.IGNORECASE,
)
HYPOTHETICAL_ACTION_RE: Pattern = re.compile(
    r"\bif\b[^.!?]{0,180}\b(?:may|might|could|would)\b[^.!?]{0,100}"
    r"\b(?:rail\s*rokos?|chakka\s*jams?|blockades?|strikes?|protests?|marches?)\b[^.!?]*[.!?]?",
    re.IGNORECASE,
)

# 1.8 Protests specifically organized against police/state action
PROTEST_AGAINST_STATE_ACTION_RE: Pattern = re.compile(
    r"\b(?:protests?|rall(?:y|ies)|marches?)\b.*?\bagainst\s+(?:lathicharge|baton\s+charge|arrest|detention|police)",
    re.IGNORECASE,
)

# Strips leading '#' from word tokens
HASHTAG_STRIP_RE: Pattern = re.compile(r"#(?=[a-zA-Z0-9_])")

# Splits camelCase hashtag tokens (e.g. 'AgainstLathicharge' -> 'Against Lathicharge')
CAMEL_CASE_RE: Pattern = re.compile(r"([a-z])([A-Z])")


def normalize_text(text: str, mask_generic: bool = True) -> str:
    """Normalizes informal tweet text for robust lexicon and trigger matching.

    Performs:
    1. Contextual sanitization of retrospective phrases, blog metadata, demand tag soup,
       and campaign advocacy hashtags if mask_generic=True.
    2. Replacement of underscores with whitespace.
    3. Splitting camelCase compounds into distinct word tokens.
    4. Removal of standalone hashtag symbols.
    5. Masking of generic movement references ('Farmers' protest').

    Args:
        text: Raw or pre-cleaned tweet text.
        mask_generic: Whether to mask out noise, campaign tags, and generic movement terms.

    Returns:
        Normalized text string with standardized spacing.
    """
    if not text or not isinstance(text, str):
        return ""

    t = text

    if mask_generic:
        t = RETROSPECTIVE_RE.sub(" ", t)
        t = HISTORICAL_CONTEXT_RE.sub(" ", t)
        t = ABSTRACT_RIGHTS_RE.sub(" ", t)
        t = HYPOTHETICAL_ACTION_RE.sub(" ", t)
        t = BLOG_METADATA_RE.sub(" ", t)
        t = DEMAND_TAGS_RE.sub(" ", t)
        if OPINION_QUOTE_RE.search(t):
            return ""
        t = CAMPAIGN_TAGS_RE.sub(" ", t)

    # Replace underscores with whitespace
    t = t.replace("_", " ")

    # Split camelCase transitions
    t = CAMEL_CASE_RE.sub(r"\1 \2", t)

    # Strip '#' symbols before alphanumeric words
    t = HASHTAG_STRIP_RE.sub("", t)

    # Mask out generic movement terms
    if mask_generic:
        t = GENERIC_MOVEMENT_RE.sub(" ", t)

    return " ".join(t.split())


def mask_generic_hashtags(text: str) -> str:
    """Convenience alias for normalizing text and masking generic campaign hashtags.

    Args:
        text: Raw or cleaned tweet text.

    Returns:
        Masked and normalized text.
    """
    return normalize_text(text, mask_generic=True)


# ------------------------------------------------------------------------------
# 2. Canonical Event Categories
# ------------------------------------------------------------------------------
EVENT_TYPE_PROTEST: str = "protest"
EVENT_TYPE_BLOCKADE: str = "blockade"
EVENT_TYPE_BOYCOTT: str = "boycott"
EVENT_TYPE_STRIKE_BANDH: str = "strike/bandh"
EVENT_TYPE_MARCH_RALLY: str = "march/rally"
EVENT_TYPE_CLASH_VIOLENCE: str = "clash/violence"
EVENT_TYPE_STATE_ACTION: str = "state_action"
EVENT_TYPE_NONE: str = "none"

ALL_EVENT_TYPES: List[str] = [
    EVENT_TYPE_PROTEST,
    EVENT_TYPE_BLOCKADE,
    EVENT_TYPE_BOYCOTT,
    EVENT_TYPE_STRIKE_BANDH,
    EVENT_TYPE_MARCH_RALLY,
    EVENT_TYPE_CLASH_VIOLENCE,
    EVENT_TYPE_STATE_ACTION,
    EVENT_TYPE_NONE,
]

# Priority order when multiple triggers are detected in a single tweet.
EVENT_TYPE_PRIORITY: List[str] = [
    EVENT_TYPE_CLASH_VIOLENCE,
    EVENT_TYPE_STATE_ACTION,
    EVENT_TYPE_STRIKE_BANDH,
    EVENT_TYPE_BLOCKADE,
    EVENT_TYPE_MARCH_RALLY,
    EVENT_TYPE_BOYCOTT,
    EVENT_TYPE_PROTEST,
    EVENT_TYPE_NONE,
]

# ------------------------------------------------------------------------------
# 3. Categorized Event Trigger Vocabularies & Regex Patterns
# ------------------------------------------------------------------------------

# 3.1 General Protests & Demonstrations (Sit-ins, picketing, assemblies)
PROTEST_PATTERNS: List[str] = [
    r"\bprotests?\b",
    r"\bprotestors?\b",
    r"\bprotesting\s+(?:farmers?|workers?|people|students?|unions?)\s+(?:gathered|assembled|marched|staged|held|blocked)\b",
    r"\bdemonstrations?\b",
    r"\bdemonstrating\b",
    r"\bdemonstrators?\b",
    r"\bsit-?ins?\b",
    r"\bagitations?\b",
    r"\bagitating\b",
    r"\bpicketing?\b",
    r"\bpicketers?\b",
    # Hinglish & Indian terminology
    r"\bdharnas?\b",
    r"\bdharne\b",
    r"\bmahapanchayats?\b",
    r"\bkisan\s+mahapanchayats?\b",
    r"\bkisan\s+sansad\b",
    r"\bjail\s+bharo\b",
    r"\bgheraos?\b",
    r"\bgheraoed\b",
    r"\bmorchas?\b",
]

# 3.2 Marches & Rallies (Processions, tractor rallies, foot marches)
MARCH_RALLY_PATTERNS: List[str] = [
    r"\bmarches?\b",
    r"\bmarching\b",
    r"\bmarched\b",
    r"\brall(?:y|ies)\b",
    r"\brallying\b",
    r"\bprocessions?\b",
    r"\bparades?\b",
    r"\bconvoy\b",
    # Hinglish & Indian protest actions
    r"\btractor\s+march(?:es)?\b",
    r"\btractor\s+rall(?:y|ies)\b",
    r"\btractor\s+parades?\b",
    r"\bdelhi\s+chalo\b",
    r"\bdilli\s+chalo\b",
    r"\bpadayatras?\b",
    r"\byatras?\b",
]

# 3.3 Blockades & Obstructions (Chakka jam, rail roko, border/highway blocking)
BLOCKADE_PATTERNS: List[str] = [
    r"\bblockades?\b",
    r"\bblockaded?\b",
    r"\bblockading\b",
    r"\bblocks?\b",
    r"\bblocked\b",
    r"\bblocking\b",
    r"\bblock\s+roads?\b",
    r"\broad\s+blocks?\b",
    r"\broad\s+blockades?\b",
    r"\bbarricades?\s+broken\b",
    r"\bbroke\s+barricades?\b",
    r"\bseal(?:ed|ing)?\s+borders?\b",
    r"\btoll\s+free\b",
    # Hinglish & Indian terminology
    r"\bchakka\s*jams?\b",
    r"\bchakka\s*jaam\b",
    r"\brail\s*rokos?\b",
    r"\brasta\s*rokos?\b",
    r"\broad\s*rokos?\b",
    r"\bjaam\b",
]

# 3.4 Strikes & Bandhs (Nationwide shutdowns, work stoppages, hunger strikes)
STRIKE_BANDH_PATTERNS: List[str] = [
    r"\bstrikes?\b",
    r"\bstriking\b",
    r"\bshutdowns?\b",
    r"\bshut\s+down\b",
    r"\bwork\s+stoppages?\b",
    r"\bhunger\s+strikes?\b",
    r"\bfast\s+unto\s+death\b",
    # Hinglish & Indian terminology
    r"\bbharat\s*bandh\b",
    r"\bbharat\s*band\b",
    r"\bbandhs?\b",
    r"\bhartals?\b",
    r"\bkaam\s*band\b",
    r"\bbhookh?\s*hartals?\b",
]

# 3.5 Boycotts & Symbolic Actions (Parliament boycotts, corporate boycotts)
BOYCOTT_PATTERNS: List[str] = [
    r"\bboycotts?\b",
    r"\bboycotting\b",
    r"\bboycotted\b",
    r"\bblack\s+flags?\b",
    r"\bwalkouts?\b",
    r"\bwalk\s+out\b",
    r"\bwalked\s+out\b",
    r"\bsocial\s+boycotts?\b",
    r"\bbycotts?\b",
    r"\bbycotting\b",
    r"\bkaale\s+jhande\b",
    r"\bkala\s+jhanda\b",
]

# 3.6 Clashes & Violence (Confrontations, stone pelting, arson)
CLASH_VIOLENCE_PATTERNS: List[str] = [
    r"\bclashes?\b",
    r"\bclashed\b",
    r"\bclashing\b",
    r"\briots?\b",
    r"\brioting\b",
    r"\bviolent\s+clashes?\b",
    r"\bstone\s+pelting\b",
    r"\bpelted\s+stones\b",
    r"\bvandalism\b",
    r"\bvandalized?\b",
    r"\btorched\b",
    r"\bset\s+on\s+fire\b",
    r"\battacked\s+(?:by|with|using)\b",
    r"\battacked\s+(?:protesters?|protestors?|farmers?|police|officers?|vehicles?|buses?|shops?|property)\b",
    r"\bphysical\s+violence\b",
    # Hinglish terms
    r"\bpathrav\b",
    r"\bpathrao\b",
    r"\bhinsa\b",
    r"\btodfod\b",
]

# 3.7 State & Police Actions (Lathicharge, water cannons, detentions, Section 144)
STATE_ACTION_PATTERNS: List[str] = [
    r"\blathi-?charges?\b",
    r"\blathi-?charged\b",
    r"\bbaton\s+charges?\b",
    r"\bbaton\s+charged\b",
    r"\btear\s*gas(?:es)?\b",
    r"\bwater\s+cannons?\b",
    r"\bdetained\b",
    r"\bdetaining\b",
    r"\bdetentions?\b",
    r"\barrests?\b",
    r"\barrested\b",
    r"\barresting\b",
    r"\bsection\s+144\b",
    r"\bcurfews?\b",
    r"\brubber\s+bullets?\b",
    r"\binternet\s+(?:shut\s*down|suspended|banned)\b",
    r"\bforcefully\s+removed\b",
    r"\bmanhandled\b",
    r"\bmanhandling\b",
    r"\bpolice\s+crackdown\b",
    r"\bfir\s+registered\b",
    r"\bbooked\s+by\s+police\b",
    # Hinglish terms
    r"\bgiraftari\b",
    r"\bgiraftar\b",
    r"\bhiraasat\b",
]

# Compiled regex dictionaries for rapid matching
TRIGGER_REGEXES: Dict[str, Pattern] = {
    EVENT_TYPE_CLASH_VIOLENCE: re.compile("|".join(CLASH_VIOLENCE_PATTERNS), re.IGNORECASE),
    EVENT_TYPE_STATE_ACTION: re.compile("|".join(STATE_ACTION_PATTERNS), re.IGNORECASE),
    EVENT_TYPE_BLOCKADE: re.compile("|".join(BLOCKADE_PATTERNS), re.IGNORECASE),
    EVENT_TYPE_STRIKE_BANDH: re.compile("|".join(STRIKE_BANDH_PATTERNS), re.IGNORECASE),
    EVENT_TYPE_MARCH_RALLY: re.compile("|".join(MARCH_RALLY_PATTERNS), re.IGNORECASE),
    EVENT_TYPE_BOYCOTT: re.compile("|".join(BOYCOTT_PATTERNS), re.IGNORECASE),
    EVENT_TYPE_PROTEST: re.compile("|".join(PROTEST_PATTERNS), re.IGNORECASE),
}

# ------------------------------------------------------------------------------
# 4. Escalation Markers (Levels 0, 1, 2)
# ------------------------------------------------------------------------------
# Level 2 (High / Violence): Direct violence, weapons, police force, detentions.
ESCALATION_LEVEL_2_PATTERNS: List[str] = [
    r"\blathi-?charges?\b",
    r"\blathi-?charged\b",
    r"\bbaton\s+charges?\b",
    r"\btear\s*gas\b",
    r"\bwater\s+cannons?\b",
    r"\bclashes?\b",
    r"\bclashed\b",
    r"\briots?\b",
    r"\brioting\b",
    r"\bstone\s+pelting\b",
    r"\bpelted\s+stones?\b",
    r"\bphysical\s+violence\b",
    r"\bmanhandled\b",
    r"\bmanhandling\b",
    r"\brubber\s+bullets?\b",
    r"\bcurfews?\b",
    r"\bsection\s+144\b",
    r"\bdetained\b",
    r"\barrested\b",
    r"\binternet\s+(?:shut\s*down|suspended)\b",
    r"\btorched\b",
    r"\bpathrav\b",
]

# Level 1 (Medium / Disruption): Transit obstruction, nationwide bandhs, rallies.
ESCALATION_LEVEL_1_PATTERNS: List[str] = [
    r"\bblockades?\b",
    r"\bblockaded?\b",
    r"\bblocked\b",
    r"\bchakka\s*jams?\b",
    r"\brail\s*rokos?\b",
    r"\brasta\s*rokos?\b",
    r"\bbharat\s*bandh\b",
    r"\btractor\s+march(?:es)?\b",
    r"\btractor\s+rall(?:y|ies)\b",
    r"\bbarricades?\s+broken\b",
    r"\bseal(?:ed|ing)?\s+(?:the\s+)?borders?\b",
    r"\bhighway\s+blocked\b",
    r"\bnh-?\d+\b",
]

ESCALATION_LEVEL_2_RE: Pattern = re.compile(
    "|".join(ESCALATION_LEVEL_2_PATTERNS), re.IGNORECASE
)
ESCALATION_LEVEL_1_RE: Pattern = re.compile(
    "|".join(ESCALATION_LEVEL_1_PATTERNS), re.IGNORECASE
)

# ------------------------------------------------------------------------------
# 5. Crowd Scale & Quantity Expressions
# ------------------------------------------------------------------------------
SCALE_NUMBER_RE: Pattern = re.compile(
    r"\b(?:over|nearly|around|about|more\s+than|at\s+least)?\s*"
    r"(\d{1,3}(?:,\d{3})*|\d+)\s*"
    r"(tractors?|trolleys?|parties|people|farmers?|protesters?|women|villages?|vehicles?|trains?)\b",
    re.IGNORECASE,
)

SCALE_WORDS_RE: Pattern = re.compile(
    r"\b(hundreds|thousands|lakhs|crores|millions|massive\s+gathering|"
    r"sea\s+of\s+farmers|large\s+numbers?|huge\s+turnout)\b",
    re.IGNORECASE,
)

# ------------------------------------------------------------------------------
# 6. Primary Extraction Functions
# ------------------------------------------------------------------------------

def find_triggers(text: str, mask_hashtags: bool = True) -> List[Tuple[str, str]]:
    """Scans text for all matching event triggers across categories.

    Args:
        text: Input tweet text.
        mask_hashtags: If True, text is normalized and noise/campaign tags masked.

    Returns:
        List of tuples: (matched_trigger_string, event_type_category).
    """
    if not text or not isinstance(text, str):
        return []

    clean_t = normalize_text(text, mask_generic=mask_hashtags) if mask_hashtags else text
    if not clean_t:
        return []

    matches: List[Tuple[str, str]] = []

    # Check if protest is specifically organized against police/state action
    protest_against_state = bool(PROTEST_AGAINST_STATE_ACTION_RE.search(clean_t))

    priority = list(EVENT_TYPE_PRIORITY)
    if protest_against_state:
        # Prioritize protest over state_action so Karnal protest stays a 'protest'
        priority.remove(EVENT_TYPE_PROTEST)
        priority.insert(0, EVENT_TYPE_PROTEST)

    for cat in priority:
        if cat == EVENT_TYPE_NONE:
            continue
        rx = TRIGGER_REGEXES.get(cat)
        if rx:
            for m in rx.finditer(clean_t):
                # When protest against state action, state action is grievance/target, not the event type
                if protest_against_state and cat == EVENT_TYPE_STATE_ACTION:
                    continue
                matches.append((m.group(0), cat))

    return matches


def classify_event_type(text: str, mask_hashtags: bool = True) -> str:
    """Classifies the primary civil unrest event type for a given tweet.

    Args:
        text: Input tweet text.
        mask_hashtags: Whether to normalize text and mask generic hashtags.

    Returns:
        One of the canonical EVENT_TYPE strings.
    """
    triggers = find_triggers(text, mask_hashtags=mask_hashtags)
    if not triggers:
        return EVENT_TYPE_NONE

    clean_t = normalize_text(text, mask_generic=mask_hashtags) if mask_hashtags else text
    protest_against_state = bool(PROTEST_AGAINST_STATE_ACTION_RE.search(clean_t))

    priority = list(EVENT_TYPE_PRIORITY)
    if protest_against_state:
        priority.remove(EVENT_TYPE_PROTEST)
        priority.insert(0, EVENT_TYPE_PROTEST)

    detected_categories = {cat for _, cat in triggers}
    for cat in priority:
        if cat in detected_categories:
            return cat

    return EVENT_TYPE_NONE


def get_primary_trigger(text: str, mask_hashtags: bool = True) -> str:
    """Returns the primary trigger term matching the classified event type.

    Preserves exact compact casing if present in original raw text (e.g. 'BharatBandh').

    Args:
        text: Input tweet text.
        mask_hashtags: Whether to mask generic hashtags before matching.

    Returns:
        Trigger string found in text, or empty string if no trigger matches.
    """
    triggers = find_triggers(text, mask_hashtags=mask_hashtags)
    if not triggers:
        return ""

    primary_cat = classify_event_type(text, mask_hashtags=mask_hashtags)
    for term, cat in triggers:
        if cat == primary_cat:
            compact = term.replace(" ", "").lower()
            if compact in text.lower():
                raw_m = re.search(r"\b" + re.escape(term.replace(" ", "")) + r"\b", text, re.IGNORECASE)
                if raw_m:
                    return raw_m.group(0)
            return term

    return triggers[0][0]


def determine_escalation(text: str, event_type: Optional[str] = None) -> int:
    """Determines the escalation severity score (0, 1, or 2) from text.

    Scoring Logic:
    - If event_type is 'none' (or classifies as 'none'), escalation is strictly 0.
    - 2 (High / Violence): Explicit mention of police force, tear gas, lathicharge,
      water cannons, physical clashes, stone pelting, or arrests.
    - 1 (Medium / Disruption): Highway blockades (NH-9, GT road), border sealings,
      rail roko, chakka jam, nationwide shutdowns (Bharat Bandh), or large tractor rallies.
    - 0 (Peaceful / None): Peaceful sit-ins, boycotts, speeches, or non-events.

    Args:
        text: Tweet text.
        event_type: Optional pre-classified event type to assist scoring.

    Returns:
        Integer escalation score: 0, 1, or 2.
    """
    if not text or not isinstance(text, str):
        return 0

    if event_type is None:
        event_type = classify_event_type(text)

    # Non-events are strictly escalation 0
    if event_type == EVENT_TYPE_NONE:
        return 0

    norm_t = normalize_text(text, mask_generic=False)

    # Level 2 check: Physical violence or coercive state intervention
    if ESCALATION_LEVEL_2_RE.search(norm_t):
        return 2

    # Level 1 check: Active disruption or infrastructure blockade
    if ESCALATION_LEVEL_1_RE.search(norm_t):
        return 1

    if event_type in (EVENT_TYPE_BLOCKADE, EVENT_TYPE_STRIKE_BANDH):
        return 1

    return 0


def extract_scale(text: str) -> str:
    """Extracts explicit crowd size, vehicles, or participant scale from text.

    Args:
        text: Tweet text.

    Returns:
        Extracted scale description string, or empty string if none found.
    """
    if not text or not isinstance(text, str):
        return ""

    norm_t = normalize_text(text, mask_generic=False)

    # Check for quantitative crowd / vehicle counts (e.g. "10,000 tractors")
    num_match = SCALE_NUMBER_RE.search(norm_t)
    if num_match:
        return num_match.group(0).strip()

    # Check for qualitative descriptors (e.g. "thousands", "massive gathering")
    word_match = SCALE_WORDS_RE.search(norm_t)
    if word_match:
        return word_match.group(0).strip()

    return ""
