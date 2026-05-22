import os
import shutil

source_dir = "dataset/images"

for filename in os.listdir(source_dir):

    if not filename.endswith(".jpg"):
        continue

    breed_name = filename.split("_")[0]

    breed_folder = os.path.join(source_dir, breed_name)

    os.makedirs(breed_folder, exist_ok=True)

    source_path = os.path.join(source_dir, filename)
    destination_path = os.path.join(breed_folder, filename)

    if os.path.exists(source_path):
        shutil.move(source_path, destination_path)

print("Готово! Датасет отсортирован.")