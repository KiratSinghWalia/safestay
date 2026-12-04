
import pandas as pd

from detect.data import LABELS, load_split
from detect.evaluate import add_slice_columns
from detect.extract import extract, find_emails, find_phones, find_upi_ids, find_urls

KINDS = ["phones", "upi_ids", "emails", "urls"]


def extract_raw(text: str) -> dict[str, list[str]]:
    """Same finders, but WITHOUT normalize() -- to see what normalisation adds."""
    return {"phones": find_phones(text), "upi_ids": find_upi_ids(text),
            "emails": find_emails(text), "urls": find_urls(text)}


def n_items(ev: dict) -> int:
    return sum(len(ev[k]) for k in KINDS)


def main() -> None:
    test = load_split("test")
    test = test.assign(is_scam=test["primary_label"] != "legit")
    test = add_slice_columns(test)
    test["ev"] = test["text"].map(extract)
    test["ev_raw"] = test["text"].map(extract_raw)
    test["found"] = test["ev"].map(n_items) > 0
    test["found_raw"] = test["ev_raw"].map(n_items) > 0

    print("--- coverage: messages with >= 1 evidence item (with normalize / raw) ---")
    rows = []
    for (label, disguise), part in test.groupby(["primary_label", "disguise"]):
        rows.append({"label": label, "disguise": disguise, "n": len(part),
                     "found": f"{int(part['found'].sum())}/{len(part)}",
                     "found_raw": f"{int(part['found_raw'].sum())}/{len(part)}"})
    table = pd.DataFrame(rows)
    table["label"] = pd.Categorical(table["label"], LABELS)
    print(table.sort_values(["label", "disguise"]).to_string(index=False))

    print("\n--- items found per kind, by label ---")
    counts = {label: {k: int(test.loc[test["primary_label"] == label, "ev"].map(lambda e, k=k: len(e[k]) > 0).sum())
                      for k in KINDS} for label in LABELS}
    print(pd.DataFrame(counts).T.to_string())

    print("\n--- HAND CHECK: held-out disguised messages (grade each: all evidence found?) ---")
    for i, (_, r) in enumerate(test[test["disguise"] == "held_out"].iterrows(), 1):
        found = {k: v for k, v in r["ev"].items() if v}
        print(f"{i:2}. [{r['obfuscation_style']}, {r['primary_label']}] {r['text'][:150]}")
        print(f"    found: {found if found else 'NOTHING'}")

    print("\n--- scams with NO evidence found (what the extractor can't help with) ---")
    for _, r in test[test["is_scam"] & ~test["found"]].iterrows():
        print(f"  [{r['primary_label']}, {r['disguise']}] {r['text'][:120]}")


if __name__ == "__main__":
    main()