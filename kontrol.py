import os

for split in ["train", "val"]:
    for cls in ["real", "fake"]:
        path = f"final_dataset/{split}/{cls}"
        print(split, cls, len(os.listdir(path)))