import cv2
import torch
import os
import glob
import random
import numpy as np
from ultralytics import YOLO

model = YOLO("best.pt")

input_folder = "D:/Final/raw_dataset"

output_folder = "output_dataset"
splits = ['train', 'val', 'test']

for split in splits:
    os.makedirs(f"{output_folder}/images/{split}", exist_ok=True)
    os.makedirs(f"{output_folder}/labels/{split}", exist_ok=True)

image_extensions = ["*.jpg", "*.jpeg", "*.png"]
image_paths = []
for ext in image_extensions:
    image_paths.extend(glob.glob(os.path.join(input_folder, ext)))

random.shuffle(image_paths)
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

total = len(image_paths)
train_count = int(train_ratio * total)
val_count = int(val_ratio * total)
test_count = total - train_count - val_count

train_images = image_paths[:train_count]
val_images = image_paths[train_count:train_count + val_count]
test_images = image_paths[train_count + val_count:]

def process_and_save(image_list, split, start_idx=0):
    processed = 0
    face_detected = 0
    skipped = 0

    for idx, img_path in enumerate(image_list):
        try:
            image = cv2.imread(img_path)
            if image is None or image.size == 0:
                skipped += 1
                continue

            h, w = image.shape[:2]
            results = model(image)

            if len(results[0].boxes) > 0:
                
                img_id = f"{start_idx + idx + 1:05d}"
                img_name = f"{img_id}.jpg"
                label_name = f"{img_id}.txt"

                label_path = f"{output_folder}/labels/{split}/{label_name}"
                output_img_path = f"{output_folder}/images/{split}/{img_name}"
                label_data = []

                for result in results:
                    for box in result.boxes.xyxy:
                        x1, y1, x2, y2 = map(int, box)
                        expand_w = int((x2 - x1) * 0.15)
                        expand_h = int((y2 - y1) * 0.15)
                        x1 = max(0, x1 - expand_w)
                        y1 = max(0, y1 - expand_h)
                        x2 = min(w, x2 + expand_w)
                        y2 = min(h, y2 + expand_h)

                        
                        x_center = (x1 + x2) / (2 * w)
                        y_center = (y1 + y2) / (2 * h)
                        width = (x2 - x1) / w
                        height = (y2 - y1) / h

                        label_data.append(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

                
                with open(label_path, "w") as f:
                    f.write("\n".join(label_data))
                cv2.imwrite(output_img_path, image)

                face_detected += 1
            else:
                skipped += 1

            processed += 1

            if processed % 100 == 0:
                print(f"[{split}] Đã xử lý {processed}/{len(image_list)} ảnh")

        except Exception as e:
            print(f"Lỗi xử lý {img_path}: {e}")
            skipped += 1
            continue

    return processed, face_detected, skipped

global_idx = 0
split_data = {
    'train': train_images,
    'val': val_images,
    'test': test_images
}

for split in splits:
    print(f"\n--- Xử lý tập {split.upper()} ---")
    p, f, s = process_and_save(split_data[split], split, start_idx=global_idx)
    print(f"{split.upper()}: {p} ảnh | {f} có khuôn mặt | {s} bỏ qua")
    global_idx += p

print("\n Hoàn tất tạo dataset YOLO!")
