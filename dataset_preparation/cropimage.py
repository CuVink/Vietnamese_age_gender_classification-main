import os
import cv2

splits = ['test', 'train', 'val']

base_image_dir = "D:/Final/process_data1/output_dataset/images"
base_label_dir = "D:/Final/process_data1/output_dataset/labels"
output_dir = "cropped_faces"

for split in splits:
    image_dir = os.path.join(base_image_dir, split)
    label_dir = os.path.join(base_label_dir, split)
    save_dir = os.path.join(output_dir, split)
    os.makedirs(save_dir, exist_ok=True)

    for img_name in os.listdir(image_dir):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(image_dir, img_name)
        label_path = os.path.join(label_dir, os.path.splitext(img_name)[0] + ".txt")

        image = cv2.imread(img_path)
        if image is None:
            print(f" Không đọc được ảnh: {img_name}")
            continue

        h, w = image.shape[:2]

        if not os.path.exists(label_path):
            print(f"⚠️ Không tìm thấy label cho: {img_name}")
            continue

        with open(label_path, "r") as f:
            lines = f.readlines()

        for i, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            _, x_center, y_center, width, height = map(float, parts)

            x_center *= w
            y_center *= h
            width *= w
            height *= h

            x1 = int(x_center - width / 2)
            y1 = int(y_center - height / 2)
            x2 = int(x_center + width / 2)
            y2 = int(y_center + height / 2)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            cropped = image[y1:y2, x1:x2]
            crop_name = f"{os.path.splitext(img_name)[0]}_{i+1}.jpg"
            crop_path = os.path.join(save_dir, crop_name)
            cv2.imwrite(crop_path, cropped)

        print(f" [{split}] Đã crop {img_name} thành {len(lines)} phần")
