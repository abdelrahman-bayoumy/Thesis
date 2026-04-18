import os, glob, csv
import ijson

ROOT = "/Users/abdelrahmanbaioumi/Downloads/archive-4"
OUT_CSV = "index.csv"

def main():
    json_files = sorted(glob.glob(os.path.join(ROOT, "batch_*", "JSON", "kaggle_data_*.json")))
    if not json_files:
        raise FileNotFoundError("No JSON files found. Check ROOT path.")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f_out:
        w = csv.writer(f_out)
        w.writerow(["batch", "filename", "latex", "font", "uuid"])

        for jp in json_files:
            batch = os.path.basename(os.path.dirname(os.path.dirname(jp)))  # batch_2
            print("Indexing:", batch)

            with open(jp, "rb") as f_in:
                for obj in ijson.items(f_in, "item"):
                    w.writerow([
                        batch,
                        obj.get("filename", ""),
                        obj.get("latex", ""),
                        obj.get("font", ""),
                        obj.get("uuid", "")
                    ])

    print(f"✅ Done. Wrote {OUT_CSV}")

if __name__ == "__main__":
    main()