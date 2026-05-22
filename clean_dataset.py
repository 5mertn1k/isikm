import os
import shutil

DATASET_PATH = "dataset/images"
DOGS_PATH = "dataset/dogs_removed"

cat_breeds = {
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British",
    "Egyptian",
    "Maine",
    "Persian",
    "Ragdoll",
    "Russian",
    "Siamese",
    "Sphynx",
}

os.makedirs(DOGS_PATH, exist_ok=True)

for folder_name in os.listdir(DATASET_PATH):
    folder_path = os.path.join(DATASET_PATH, folder_name)

    if not os.path.isdir(folder_path):
        continue

    if folder_name not in cat_breeds:
        new_path = os.path.join(DOGS_PATH, folder_name)
        shutil.move(folder_path, new_path)
        print(f"Перенесено: {folder_name}")

print("Готово. В dataset/images остались только кошки.")