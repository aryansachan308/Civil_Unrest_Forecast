import pandas as pd

RAW = "data/raw"

print("=== GDELT ===")
g = pd.read_csv(f"{RAW}/gdelt_india_protests.csv")
print(g.columns.tolist())
print(g.head(3).to_string())
print(len(g), g["date"].min(), g["date"].max())
print(g["state_code"].value_counts().head(10))

print("\n=== USERS location coverage ===")
u = pd.read_csv(f"{RAW}/users.csv", usecols=["username", "location"])
print(len(u), "users,", u["location"].notna().sum(), "have a location")
print(u["location"].value_counts().head(15))

print("\n=== TWEETS date range ===")
n, dmin, dmax = 0, None, None
for ch in pd.read_csv(f"{RAW}/tweets.csv", usecols=["date"], chunksize=500_000):
    d = pd.to_datetime(ch["date"], utc=True, errors="coerce")
    n += len(ch)
    dmin = d.min() if dmin is None else min(dmin, d.min())
    dmax = d.max() if dmax is None else max(dmax, d.max())
print(n, "tweets from", dmin, "to", dmax)