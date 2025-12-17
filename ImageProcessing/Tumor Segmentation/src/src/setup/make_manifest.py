import argparse, csv
from pathlib import Path

def list_files(root):
    for p in Path(root).rglob("*"):
        if p.is_file():
            yield p

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root folder to index (e.g., data/raw)")
    ap.add_argument("--out", required=True, help="CSV path to write (e.g., data/interim/manifest.csv)")
    args = ap.parse_args()

    rows = []
    for f in list_files(args.root):
        rows.append({
            "path": str(f),
            "suffix": f.suffix.lower(),
            "size_bytes": f.stat().st_size
        })
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path","suffix","size_bytes"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")
