"""Civil Unrest Event Extraction Pipeline (India / Farmers' Protest).

This module implements Member 2's event extraction engine, processing cleaned
social media posts from `data/processed/posts.csv` into structured civil unrest
features saved to `data/processed/extracted_events.csv`.

Data Contract (Output Schema):
    post_id, date, author_region, event_location, has_event, event_type, actor, target, scale, escalation

Key Design Principles:
1. Reuses `src/lexicon.py` for trigger detection, event_type classification,
   and escalation scoring.
2. Preserves 19-digit Twitter snowflake IDs as strings.
3. Separates `author_region` (from author profile) from `event_location`
   (extracted strictly from in-text references to states, cities, or borders).
4. For non-event posts (`event_type == 'none'`), all entity fields are empty
   strings, `has_event` is False, and `escalation` is 0.
5. High-throughput, lightweight implementation using standard Python regex and
   pandas with zero heavy transformer model downloads.

Usage:
    python -m src.extract
"""

import os
import re
from typing import Any, Dict, List, Optional, Pattern, Tuple

import pandas as pd

from src.lexicon import (
    EVENT_TYPE_NONE,
    classify_event_type,
    determine_escalation,
    extract_scale,
    get_primary_trigger,
    normalize_text,
)

# ------------------------------------------------------------------------------
# 1. Geographic & Landmark Recognition Patterns
# ------------------------------------------------------------------------------
# Prominent protest sites, border crossings, and Delhi metropolitan landmarks
LANDMARK_PATTERNS: List[Tuple[str, str]] = [
    (r"\bnh-?9\s+near\s+(?:the\s+)?up\s+gate(?:\s*;\s*other\s+border\s+points)?\b", "NH-9 near UP Gate; other border points"),
    (r"\b(?:up\s+gate|nh-?9\s+near\s+up\s+gate)\b", "NH-9 near UP Gate"),
    (r"\bnh-?9\b", "NH-9"),
    (r"\bsinghu(?:\s+border)?\b", "Singhu border"),
    (r"\btikri(?:\s+border)?\b", "Tikri border"),
    (r"\bghazipur(?:\s+border)?\b|\bgazipur(?:\s+border)?\b", "Ghazipur border"),
    (r"\bshahjahanpur(?:\s+border)?\b", "Shahjahanpur border"),
    (r"\bburari(?:\s+ground)?\b", "Burari ground"),
    (r"\bjantar\s+mantar\b", "Jantar Mantar"),
    (r"\bred\s+fort\b|\blal\s+qila\b", "Red Fort"),
    (r"\bparliament\b|\bsansad\b", "Parliament"),
    (r"\bgt\s+road\b", "GT Road"),
    (r"\bkmp\s+expressway\b", "KMP Expressway"),
]

# State and city keywords (aligned with src/preprocess.py)
STATE_CITIES_MAP: Dict[str, List[str]] = {
    "Delhi": ["delhi", "new delhi", "ncr"],
    "Punjab": ["punjab", "amritsar", "ludhiana", "jalandhar", "patiala", "mohali", "bathinda"],
    "Haryana": ["haryana", "karnal", "gurgaon", "gurugram", "faridabad", "rohtak", "hisar", "ambala", "panipat"],
    "Chandigarh": ["chandigarh"],
    "Uttar Pradesh": ["uttar pradesh", "uttarpradesh", "lucknow", "noida", "ghaziabad", "kanpur", "varanasi", "agra", "meerut", "lakhimpur"],
    "Maharashtra": ["maharashtra", "mumbai", "pune", "nagpur", "thane", "nashik"],
    "Karnataka": ["karnataka", "bengaluru", "bangalore", "mysuru", "mysore"],
    "Telangana": ["telangana", "hyderabad"],
    "Andhra Pradesh": ["andhra pradesh", "andhra", "visakhapatnam", "vijayawada"],
    "Tamil Nadu": ["tamil nadu", "chennai", "coimbatore", "madurai"],
    "Kerala": ["kerala", "kochi", "thiruvananthapuram", "kozhikode"],
    "West Bengal": ["west bengal", "kolkata"],
    "Rajasthan": ["rajasthan", "jaipur", "jodhpur", "udaipur"],
    "Gujarat": ["gujarat", "ahmedabad", "surat", "vadodara"],
    "Madhya Pradesh": ["madhya pradesh", "bhopal", "indore"],
    "Bihar": ["bihar", "patna"],
    "Uttarakhand": ["uttarakhand", "dehradun"],
    "Himachal Pradesh": ["himachal pradesh", "himachal", "shimla"],
    "Jammu and Kashmir": ["jammu and kashmir", "jammu", "kashmir", "srinagar"],
    "Odisha": ["odisha", "orissa", "bhubaneswar"],
    "Assam": ["assam", "guwahati"],
    "Jharkhand": ["jharkhand", "ranchi"],
    "Chhattisgarh": ["chhattisgarh", "raipur"],
    "Goa": ["goa"],
}

# Hashtags that mention cities as generic campaign slogans rather than event locations
LOCATION_HASHTAG_MASK: Pattern = re.compile(
    r"#?\b(?:farmers?delhiprotests?|delhiprotest|delhichalo|dillichalo|delhi_protest)\b",
    re.IGNORECASE,
)

# ------------------------------------------------------------------------------
# 2. Actor and Target Recognition Patterns
# ------------------------------------------------------------------------------
ACTOR_PATTERNS: List[Tuple[str, str]] = [
    (r"\b16\s+opposition\s+parties\b", "16 Opposition parties"),
    (r"\bprotesting\s+farmers\s+from\s+uttar\s*pradesh(?:\s*,\s*punjab\s+and\s+haryana)?\b", "Protesting farmers from Uttar Pradesh, Punjab and Haryana"),
    (r"\bprotesting\s+farmers\b", "Protesting farmers"),
    (r"\b(?:aikscc|all\s+india\s+kisan\s+sangharsh\s+coordination\s+committee)\b", "AIKSCC"),
    (r"\bbku(?:\s*\([a-z\s]+\))?|\bbharatiya\s+kisan\s+union\b", "BKU"),
    (r"\bskm\b|\bsanyukt\s+kisan\s+morcha\b", "Sanyukt Kisan Morcha"),
    (r"\bkisan\s+sabha\b", "Kisan Sabha"),
    (r"\bcongress(?:\s+leader\s+[A-Za-z]+)?\b", "Congress"),
    (r"\baap\b|\baam\s+aadmi\s+party\b", "Aam Aadmi Party"),
    (r"\bdelhi\s+police\b", "Delhi Police"),
    (r"\bharyana\s+police\b", "Haryana Police"),
    (r"\bpunjab\s+police\b", "Punjab Police"),
]

TARGET_PATTERNS: List[Tuple[str, str]] = [
    (r"\bpresident['’]?s\s+address\b", "president’s address"),
    (r"\blathi-?charges?\b|\bagainstlathicharge\b", "Lathicharge"),
    (r"\bmanhandled|manhandling\b", "Police manhandling"),
    (r"\b(?:takeback)?farmerlaws\b", "farmerlaws"),
    (r"\bfarm\s*laws?\b|\bfarmlaws\b|\bfarm\s*bills?\b|\bthree\s+farm\s+laws\b", "FarmLaws"),
    (r"\badani\s*(?:and|&)?\s*ambani\b|\bbycottadaniambani\b|\bboycottadaniambani\b", "Adani and Ambani"),
    (r"\bmanohar\s+lal\s+khattar\b|\bkhattar\b", "Khattar"),
    (r"\bmodi\s+govt\b|\bmodi\s+government\b|\bcentral\s+govt\b|\bcenter\b|\bcentre\b", "Central Government"),
    (r"\bparliament\b", "Parliament"),
]

# ------------------------------------------------------------------------------
# 3. Extraction Helper Functions
# ------------------------------------------------------------------------------

def extract_event_location(text: str) -> str:
    """Extracts explicit geographical locations mentioned in tweet text.

    Args:
        text: Input tweet text.

    Returns:
        Extracted location string, or empty string if no location is mentioned.
    """
    if not text or not isinstance(text, str):
        return ""

    # Check prominent protest landmarks and border crossings first
    for pat, name in LANDMARK_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return name

    # Mask campaign hashtags that contain city names (e.g. #FarmersDelhiProtest)
    masked_t = LOCATION_HASHTAG_MASK.sub(" ", text)
    norm_t = normalize_text(masked_t, mask_generic=True)

    # Check cities and states
    for state, cities in STATE_CITIES_MAP.items():
        for city in cities:
            rx = r"\b" + re.escape(city) + r"\b"
            if re.search(rx, norm_t, re.IGNORECASE):
                return city.title()

    return ""


def extract_actor(text: str) -> str:
    """Extracts the primary actor performing or organizing the event.

    Args:
        text: Input tweet text.

    Returns:
        Extracted actor string, or empty string if not explicitly mentioned.
    """
    if not text or not isinstance(text, str):
        return ""

    for pat, name in ACTOR_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return name

    return ""


def extract_target(text: str) -> str:
    """Extracts the entity, bill, or government action targeted by the event.

    Args:
        text: Input tweet text.

    Returns:
        Extracted target string, or empty string if none explicitly mentioned.
    """
    if not text or not isinstance(text, str):
        return ""

    for pat, name in TARGET_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            return name

    return ""


def extract_event_scale(text: str, actor: str = "") -> str:
    """Extracts explicit crowd, vehicle, or participant scale from tweet text.

    Args:
        text: Input tweet text.
        actor: Extracted actor string to avoid duplicating actor as scale.

    Returns:
        Scale string, or empty string if none found.
    """
    s = extract_scale(text)
    if not s:
        return ""

    # If scale strictly matches the actor string (e.g. '16 Opposition parties'), leave scale blank
    if actor and s.lower() == actor.lower():
        return ""

    return s


# ------------------------------------------------------------------------------
# 4. Row Processor & Full Dataset Pipeline
# ------------------------------------------------------------------------------

def extract_post_row(post_id: str, date: str, author_region: str, text: str) -> Dict[str, Any]:
    """Processes a single post record into the target feature representation.

    Args:
        post_id: Unique snowflake ID as string.
        date: YYYY-MM-DD date string.
        author_region: Self-reported author location region.
        text: Cleaned tweet text.

    Returns:
        Dictionary adhering strictly to the required output schema:
        ['post_id', 'date', 'author_region', 'event_location', 'has_event',
         'event_type', 'actor', 'target', 'scale', 'escalation']
    """
    event_type = classify_event_type(text)
    has_event = (event_type != EVENT_TYPE_NONE)

    if not has_event:
        return {
            "post_id": str(post_id),
            "date": str(date),
            "author_region": str(author_region),
            "event_location": "",
            "has_event": False,
            "event_type": EVENT_TYPE_NONE,
            "actor": "",
            "target": "",
            "scale": "",
            "escalation": 0,
        }

    # Extract entities strictly for active events
    event_location = extract_event_location(text)
    actor = extract_actor(text)
    target = extract_target(text)
    scale = extract_event_scale(text, actor=actor)
    escalation = determine_escalation(text, event_type=event_type)

    return {
        "post_id": str(post_id),
        "date": str(date),
        "author_region": str(author_region),
        "event_location": event_location,
        "has_event": True,
        "event_type": event_type,
        "actor": actor,
        "target": target,
        "scale": scale,
        "escalation": escalation,
    }


def process_posts(
    input_path: str = "data/processed/posts.csv",
    output_path: str = "data/processed/extracted_events.csv",
) -> pd.DataFrame:
    """Reads input posts, extracts structured unrest features, and saves output CSV.

    Args:
        input_path: Path to input posts.csv.
        output_path: Path to output extracted_events.csv.

    Returns:
        Processed DataFrame.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Ensure output directory exists
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"Reading posts from: {input_path} ...")
    posts = pd.read_csv(input_path, dtype={"post_id": str}, keep_default_na=False)
    total_posts = len(posts)
    print(f"Total posts loaded: {total_posts:,}")

    extracted_rows: List[Dict[str, Any]] = []

    for idx, row in posts.iterrows():
        feat = extract_post_row(
            post_id=row["post_id"],
            date=row["date"],
            author_region=row["region"],
            text=row["text"],
        )
        extracted_rows.append(feat)

    out_df = pd.DataFrame(extracted_rows)

    # Enforce exact column order
    output_cols = [
        "post_id",
        "date",
        "author_region",
        "event_location",
        "has_event",
        "event_type",
        "actor",
        "target",
        "scale",
        "escalation",
    ]
    out_df = out_df[output_cols]

    # Save with string post_ids and CRLF line terminators
    out_df.to_csv(output_path, index=False, lineterminator="\r\n")
    print(f"Extraction complete! Saved {len(out_df):,} rows to: {output_path}")

    # Summary statistics
    events_found = out_df["has_event"].sum()
    event_rate = (events_found / total_posts) * 100
    print(f"Event posts detected: {events_found:,} / {total_posts:,} ({event_rate:.1f}%)")
    print("\nEvent type distribution:")
    print(out_df["event_type"].value_counts())
    print("\nEscalation distribution:")
    print(out_df["escalation"].value_counts())

    return out_df


def main():
    """Main execution entrypoint."""
    process_posts()


if __name__ == "__main__":
    main()
