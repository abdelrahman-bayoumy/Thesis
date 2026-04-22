import os
import argparse
import ijson

DEFAULT_ROOT = "/Users/abdelrahmanbaioumi/Downloads/archive-4"
IMAGE_DIRNAME = "background_images"


def main():
    parser = argparse.ArgumentParser(description="Inspect the first sample from a batch JSON file")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="Dataset root directory")
    parser.add_argument("--batch", default="batch_2", help="Batch folder name (e.g. batch_2)")
    parser.add_argument("--json-num", type=int, default=2, help="JSON file number (e.g. 2 -> kaggle_data_2.json)")
    args = parser.parse_args()

    json_path = os.path.join(args.root, args.batch, "JSON", f"kaggle_data_{args.json_num}.json")
    print("JSON path:", json_path)

    with open(json_path, "rb") as f:
        obj = next(ijson.items(f, "item"))

    print("Keys:", list(obj.keys()))
    print("latex:", obj.get("latex", "")[:200])
    print("uuid:", obj.get("uuid"))
    print("filename:", obj.get("filename"))

    img_path = os.path.join(args.root, args.batch, IMAGE_DIRNAME, obj["filename"])
    print("Image path:", img_path)
    print("exists?", os.path.exists(img_path))


if __name__ == "__main__":
    main()
