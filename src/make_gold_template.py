import pandas as pd

posts = pd.read_csv("data/processed/posts.csv", dtype={"post_id": str})

# hide hashtag words like FarmersProtest so they don't count as a trigger
masked = posts["text"].str.replace(r"\w*farmers?protests?\w*", "", case=False, regex=True)

kw = r"protest|march|rally|strike|clash|riot|blockade|bandh|lathicharge|gather|dharna|rail roko|tractor|tear gas|detain|arrest"
is_kw = masked.str.contains(kw, case=False, regex=True)
has_kw, rest = posts[is_kw], posts[~is_kw]
print("with keyword:", len(has_kw), "| without:", len(rest))

n_kw = min(70, len(has_kw))
n_rest = min(100 - n_kw, len(rest))
gold = pd.concat([
    has_kw.sample(n_kw, random_state=7),
    rest.sample(n_rest, random_state=7),
]).sample(frac=1, random_state=7).reset_index(drop=True)

gold["annotator"] = [(i % 4) + 1 for i in range(len(gold))]
for c in ["trigger", "event_type", "actor", "location", "target", "scale", "escalation"]:
    gold[c] = ""
gold = gold[["post_id", "annotator", "text", "trigger", "event_type", "actor",
             "location", "target", "scale", "escalation"]]
gold.to_csv("data/gold/gold_100_template.csv", index=False)
print("gold rows:", len(gold))
print(gold["annotator"].value_counts().sort_index())