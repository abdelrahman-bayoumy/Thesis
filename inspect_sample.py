import os
import ijson

ROOT = "/Users/abdelrahmanbaioumi/Downloads/archive-4"
BATCH = "batch_2"
JSON_PATH = os.path.join(ROOT, BATCH, "JSON", "kaggle_data_2.json")
IMAGE_DIRNAME = "background_images"  # change if needed

def main():
    with open(JSON_PATH, "rb") as f:
        obj = next(ijson.items(f, "item"))

    print("Keys:", list(obj.keys()))
    print("latex:", obj.get("latex", "")[:200])
    print("uuid:", obj.get("uuid"))
    print("filename:", obj.get("filename"))

    filename = obj["filename"]
    img_path = os.path.join(ROOT, BATCH, IMAGE_DIRNAME, filename)
    print("Image path:", img_path)
    print("exists?", os.path.exists(img_path))

if __name__ == "__main__":
    main()