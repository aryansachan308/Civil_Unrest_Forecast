import re
import pandas as pd

RAW = "data/raw"
OUT = "data/processed"
SAMPLE_N = 20_000

STATE_KEYWORDS = {
    "Delhi": ["delhi", "ncr"],
    "Punjab": ["punjab", "amritsar", "ludhiana", "jalandhar", "patiala", "mohali"],
    "Haryana": ["haryana", "gurgaon", "gurugram", "faridabad", "karnal", "rohtak", "hisar", "ambala"],
    "Chandigarh": ["chandigarh"],
    "Uttar Pradesh": ["uttar pradesh", "lucknow", "noida", "ghaziabad", "kanpur", "varanasi", "agra", "meerut"],
    "Maharashtra": ["maharashtra", "mumbai", "pune", "nagpur", "thane", "nashik"],
    "Karnataka": ["karnataka", "bengaluru", "bangalore", "mysuru", "mysore"],
    "Telangana": ["telangana", "hyderabad"],
    "Andhra Pradesh": ["andhra", "visakhapatnam", "vijayawada"],
    "Tamil Nadu": ["tamil nadu", "chennai", "coimbatore", "madurai"],
    "Kerala": ["kerala", "kochi", "thiruvananthapuram", "kozhikode"],
    "West Bengal": ["west bengal", "kolkata"],
    "Rajasthan": ["rajasthan", "jaipur", "jodhpur", "udaipur"],
    "Gujarat": ["gujarat", "ahmedabad", "surat", "vadodara"],
    "Madhya Pradesh": ["madhya pradesh", "bhopal", "indore"],
    "Bihar": ["bihar", "patna"],
    "Uttarakhand": ["uttarakhand", "dehradun"],
    "Himachal Pradesh": ["himachal", "shimla"],
    "Jammu and Kashmir": ["jammu", "kashmir", "srinagar"],
    "Odisha": ["odisha", "orissa", "bhubaneswar"],
    "Assam": ["assam", "guwahati"],
    "Jharkhand": ["jharkhand", "ranchi"],
    "Chhattisgarh": ["chhattisgarh", "raipur"],
    "Goa": ["goa"],
}
STATE_RE = [(s, re.compile(r"\b(" + "|".join(k) + r")\b")) for s, k in STATE_KEYWORDS.items()]
NON_INDIA = re.compile(r"pakistan|canada|ontario|brampton|toronto|usa|united states|\buk\b|london|australia|dubai")


def loc_to_state(loc):
    if not isinstance(loc, str):
        return None
    t = loc.lower()
    if NON_INDIA.search(t):
        return None
    for state, rx in STATE_RE:
        if rx.search(t):
            return state
    return None


def clean(s):
    s = s.str.replace(r"https?://\S+", "", regex=True)
    s = s.str.replace(r"@\w+", "", regex=True)
    s = s.str.replace("#", "", regex=False)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


# 1) user -> state map
users = pd.read_csv(f"{RAW}/users.csv", usecols=["username", "location"])
users["username"] = users["username"].astype(str).str.lower()
users["region"] = users["location"].map(loc_to_state)
user_region = users.drop_duplicates("username").set_index("username")["region"]
print("users with a state:", user_region.notna().sum(), "of", len(user_region))

# 2) tweets in chunks
seen = set()
counts = []
first = True
total_in = total_out = 0
cols = ["tweetUrl", "date", "renderedContent", "retweetedTweet"]

for ch in pd.read_csv(f"{RAW}/tweets.csv", usecols=cols, chunksize=200_000):
    total_in += len(ch)
    ch = ch[ch["retweetedTweet"].isna()]
    ch = ch.dropna(subset=["renderedContent", "tweetUrl"])

    ex = ch["tweetUrl"].str.extract(r"twitter\.com/([^/]+)/status/(\d+)")
    ch = ch.assign(username=ex[0].str.lower(), post_id=ex[1])
    ch = ch.dropna(subset=["username", "post_id"])

    ch["text"] = clean(ch["renderedContent"])
    indic = ch["text"].str.count(r"[\u0900-\u0DFF]")
    ch = ch[(indic / ch["text"].str.len().clip(lower=1)) < 0.2]
    ch = ch[ch["text"].str.split().str.len() >= 5]

    key = ch["text"].str.lower()
    ch = ch[~key.duplicated()]
    h = key[ch.index].map(hash)
    ch = ch[~h.isin(seen)]
    seen.update(h[ch.index])

    ch["date"] = pd.to_datetime(ch["date"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    ch["region"] = ch["username"].map(user_region).fillna("Unknown")
    ch["source"] = "twitter_farmers"
    out = ch[["post_id", "text", "date", "region", "source"]]

    out.to_csv(f"{OUT}/posts_full.csv", mode="w" if first else "a", header=first, index=False)
    first = False
    total_out += len(out)
    counts.append(out[out["region"] != "Unknown"].groupby(["region", "date"]).size().rename("n_posts"))
    print(f"read {total_in:,}  kept {total_out:,}")

# 3) daily post counts per region (from ALL kept posts)
pc = pd.concat(counts).groupby(level=[0, 1]).sum().reset_index()
pc.to_csv(f"{OUT}/post_counts.csv", index=False)

# 4) 20k sample with a known state, for the extractor
full = pd.read_csv(f"{OUT}/posts_full.csv", dtype={"post_id": str})
known = full[full["region"] != "Unknown"]
sample = known.sample(n=min(SAMPLE_N, len(known)), random_state=42).sort_values("date")
sample.to_csv(f"{OUT}/posts.csv", index=False)

print("\nDONE")
print("posts_full:", len(full), "| with state:", len(known), "| sample:", len(sample))
print(known["region"].value_counts().head(12))
print("dates:", known["date"].min(), "to", known["date"].max())