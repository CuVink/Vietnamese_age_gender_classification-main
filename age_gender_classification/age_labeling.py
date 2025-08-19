import os
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm

MODEL_PATH = "best_acc_model.pth"
DATA_DIR = "cropped_faces"
OUTPUT_FILE = "predicted_labels.txt"
OUTPUT_FOLDER = "grouped_by_age"
NUM_CLASSES = 7
IMAGE_SIZE = (224, 224)

AGE_GROUPS = {
    0: "0-2",
    1: "3-9",
    2: "10-19",
    3: "20-29",
    4: "30-39",
    5: "40-59",
    6: "over_60"
}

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

def predict_age_group(image_path):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    return predicted.item(), confidence.item()

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
for group in AGE_GROUPS.values():
    os.makedirs(os.path.join(OUTPUT_FOLDER, group), exist_ok=True)

with open(OUTPUT_FILE, "w") as f:
    for split in ["train", "test", "val"]:
        folder_path = os.path.join(DATA_DIR, split)
        if not os.path.exists(folder_path):
            continue

        for img_name in tqdm(os.listdir(folder_path), desc=f"Labeling {split}"):
            img_path = os.path.join(folder_path, img_name)

            try:
                pred_class, confidence = predict_age_group(img_path)
                age_group = AGE_GROUPS[pred_class]

                f.write(f"{split}/{img_name},{age_group},{confidence:.4f}\n")

                dst_path = os.path.join(OUTPUT_FOLDER, age_group, f"{split}_{img_name}")
                shutil.copy(img_path, dst_path)

            except Exception as e:
                print(f"Lỗi xử lý ảnh {img_name}: {e}")
