import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

DATA_DIR = "age_dataset"
MODEL_PATH = "D:/Final/ĐATN/results_gender/best_gender_acc_model.pth"
OUTPUT_CSV = "age_gender_labels.csv"
NUM_CLASSES = 2 
IMAGE_SIZE = (224, 224)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def predict_gender(image_path):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        _, predicted = torch.max(probs, 1)

    return predicted.item()

with open(OUTPUT_CSV, "w", newline='', encoding="utf-8") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["filename", "gender", "age"])

    for split in ["train", "val", "test"]:
        split_path = os.path.join(DATA_DIR, split)
        if not os.path.exists(split_path):
            continue

        age_folders = sorted(os.listdir(split_path))
        age_mapping = {folder: idx for idx, folder in enumerate(age_folders)}

        for age_folder in age_folders:
            age_label = age_mapping[age_folder]
            folder_path = os.path.join(split_path, age_folder)

            for filename in tqdm(os.listdir(folder_path), desc=f"{split}/{age_folder}"):
                if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                img_path = os.path.join(folder_path, filename)
                image_name = os.path.basename(filename) 

                try:
                    gender = predict_gender(img_path)
                    writer.writerow([image_name, gender, age_label])
                except Exception as e:
                    print(f"[ERROR] Lỗi xử lý ảnh {image_name}: {e}")

print(f"\n CSV đã được tạo: {OUTPUT_CSV}")
