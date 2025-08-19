import os
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import multiprocessing

csv_path = "./age_gender_labels.csv"
image_root = "./multitask_dataset"
image_size = (128, 128)
batch_size = 32
num_epochs = 15
num_age_classes = 7
num_gender_classes = 2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class AgeGenderDataset(Dataset):
    def __init__(self, dataframe, root_dir, split="train", transform=None):
        self.img_dir = os.path.join(root_dir, split)
        self.transform = transform
        self.data = []

        for _, row in dataframe.iterrows():
            filename = row['filename']
            gender = int(row['gender'])
            age = int(row['age'])
            full_path = os.path.join(self.img_dir, filename)
            if os.path.exists(full_path):
                self.data.append((full_path, gender, age))
            else:
                print(f"[⚠️ Warning] File not found: {full_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path, gender, age = self.data[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, gender, age

transform_train = transforms.Compose([
    transforms.Resize(image_size),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

transform_test = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

def get_loader(split, transform):
    df = pd.read_csv(csv_path)
    dataset = AgeGenderDataset(df, root_dir=image_root, split=split, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"), num_workers=2)

class MultiTaskCNN(nn.Module):
    def __init__(self, num_age_classes, num_gender_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.flatten = nn.Flatten()
        self.shared_fc = nn.Sequential(
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        self.age_head = nn.Linear(256, num_age_classes)
        self.gender_head = nn.Linear(256, num_gender_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.shared_fc(x)
        age_logits = self.age_head(x)
        gender_logits = self.gender_head(x)
        return gender_logits, age_logits

def main():
    train_loader = get_loader("train", transform_train)
    test_loader = get_loader("test", transform_test)

    model = MultiTaskCNN(num_age_classes, num_gender_classes).to(device)
    criterion_age = nn.CrossEntropyLoss()
    criterion_gender = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(num_epochs):
        model.train()
        total_loss, correct_age, correct_gender, total = 0, 0, 0, 0

        for images, genders, ages in train_loader:
            images, genders, ages = images.to(device), genders.to(device), ages.to(device)
            optimizer.zero_grad()
            gender_logits, age_logits = model(images)
            loss = criterion_gender(gender_logits, genders) + criterion_age(age_logits, ages)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct_gender += (gender_logits.argmax(1) == genders).sum().item()
            correct_age += (age_logits.argmax(1) == ages).sum().item()
            total += images.size(0)

        print(f"Epoch {epoch+1}: Loss={total_loss/total:.4f} | Gender Acc={correct_gender/total:.4f} | Age Acc={correct_age/total:.4f}")

    torch.save(model.state_dict(), "multitask_model.pth")
    print("✅ Model saved to multitask_model.pth")

    model.eval()
    all_preds_gender, all_labels_gender = [], []
    all_preds_age, all_labels_age = [], []

    with torch.no_grad():
        for images, genders, ages in test_loader:
            images, genders, ages = images.to(device), genders.to(device), ages.to(device)
            gender_logits, age_logits = model(images)
            all_preds_gender.extend(gender_logits.argmax(1).cpu().numpy())
            all_labels_gender.extend(genders.cpu().numpy())
            all_preds_age.extend(age_logits.argmax(1).cpu().numpy())
            all_labels_age.extend(ages.cpu().numpy())

    print("\n📊 Gender classification report:")
    print(classification_report(all_labels_gender, all_preds_gender))

    print("\n📊 Age classification report:")
    print(classification_report(all_labels_age, all_preds_age))

    gender_cm = confusion_matrix(all_labels_gender, all_preds_gender)
    plt.figure(figsize=(5, 4))
    sns.heatmap(gender_cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Gender Confusion Matrix (Test Set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("gender_confusion_matrix_test.png")
    plt.show()

    age_cm = confusion_matrix(all_labels_age, all_preds_age)
    plt.figure(figsize=(8, 6))
    sns.heatmap(age_cm, annot=True, fmt="d", cmap="Greens")
    plt.title("Age Confusion Matrix (Test Set)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("age_confusion_matrix_test.png")
    plt.show()

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
