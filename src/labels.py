import pandas as pd

RAW = "data/raw"
OUT = "data/processed"
SURGE = 1.5      # next-3-day events must exceed SURGE x normal level
WINDOW = 28      # normal level = mean of past 28 days
HORIZON = 3
MERGED = "Andhra Pradesh & Telangana"

CODE2STATE = {
    "IN07": "Delhi", "IN36": "Uttar Pradesh", "IN10": "Haryana", "IN16": "Maharashtra",
    "IN28": "West Bengal", "IN19": "Karnataka", "IN23": "Punjab", "IN25": "Tamil Nadu",
    "IN12": "Jammu and Kashmir", "IN35": "Madhya Pradesh", "IN02": MERGED,
    "IN24": "Rajasthan", "IN39": "Uttarakhand", "IN34": "Bihar", "IN09": "Gujarat",
    "IN13": "Kerala", "IN21": "Odisha", "IN03": "Assam", "IN26": "Tripura",
    "IN37": "Chhattisgarh", "IN38": "Jharkhand", "IN22": "Puducherry",
    "IN14": "Lakshadweep", "IN11": "Himachal Pradesh", "IN33": "Goa", "IN31": "Mizoram",
    "IN17": "Manipur", "IN20": "Nagaland", "IN01": "Andaman and Nicobar Islands",
    "IN05": "Chandigarh", "IN30": "Arunachal Pradesh", "IN18": "Meghalaya",
    "IN06": "Dadra and Nagar Haveli",
}
TWEET_MERGE = {"Telangana": MERGED, "Andhra Pradesh": MERGED}

# --- GDELT -> region/day ---
g = pd.read_csv(f"{RAW}/gdelt_india_protests.csv")
g = g[g["state_code"].isin(CODE2STATE)].copy()          # drops IN and IN00
g["region"] = g["state_code"].map(CODE2STATE)
g["date"] = pd.to_datetime(g["date"].astype(str), format="%Y%m%d")
g = g.groupby(["region", "date"], as_index=False)["n_events"].sum()

# --- tweet counts with merged region names ---
pc = pd.read_csv(f"{OUT}/post_counts.csv")
pc["region"] = pc["region"].replace(TWEET_MERGE)
pc = pc.groupby(["region", "date"], as_index=False)["n_posts"].sum()
pc.to_csv(f"{OUT}/post_counts.csv", index=False)

# same merge in the 20k sample so every file uses the same region names
posts = pd.read_csv(f"{OUT}/posts.csv", dtype={"post_id": str})
posts["region"] = posts["region"].replace(TWEET_MERGE)
posts.to_csv(f"{OUT}/posts.csv", index=False)

# --- choose regions with enough tweets AND enough GDELT events ---
tw_total = pc.groupby("region")["n_posts"].sum()
g_total = g.groupby("region")["n_events"].sum()
regions = [r for r in tw_total.index
           if r in g_total.index and tw_total[r] >= 1500 and g_total[r] >= 500
           and r != "Chandigarh"]
print("Forecast regions:", regions)

# --- surge label ---
all_days = pd.date_range("2020-11-01", g["date"].max())
last_day = pd.to_datetime(pc["date"]).max()
rows = []
for r in regions:
    s = (g[g["region"] == r].set_index("date")["n_events"]
         .reindex(all_days, fill_value=0).astype(float))
    next3 = sum(s.shift(-k) for k in range(1, HORIZON + 1))
    base = s.rolling(WINDOW, min_periods=14).mean() * HORIZON
    label = ((next3 > SURGE * base) & (next3 >= 3)).astype(int)
    df = pd.DataFrame({"region": r, "date": all_days, "events_today": s.values,
                       "events_next3d": next3.values, "baseline_next3d": base.values,
                       "protest_next_3d": label.values})
    df = df.dropna(subset=["events_next3d", "baseline_next3d"])
    rows.append(df[df["date"] <= last_day])

labels = pd.concat(rows)
labels["date"] = labels["date"].dt.strftime("%Y-%m-%d")
labels.to_csv(f"{OUT}/labels.csv", index=False)

print("\nrows:", len(labels), "| dates:", labels["date"].min(), "to", labels["date"].max())
print("positive rate overall:", round(labels["protest_next_3d"].mean(), 3))
print(labels.groupby("region")["protest_next_3d"].agg(["mean", "sum", "count"]).round(3))