import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

output_dir = "results_gender"
os.makedirs(output_dir, exist_ok=True)

data_dir = "gender_mini_data"
batch_size = 32
num_classes = 2
num_epochs = 10
lr_backbone = 1e-5
lr_fc = 1e-4

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), transform=train_transform)
val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), transform=val_test_transform)
test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model = models.resnet18(pretrained=True)
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, num_classes)
model = model.to(device)

for param in model.parameters():
    param.requires_grad = True

optimizer = optim.Adam([
    {'params': model.fc.parameters(), 'lr': lr_fc},
    {'params': [p for name, p in model.named_parameters() if "fc" not in name], 'lr': lr_backbone}
])

criterion = nn.CrossEntropyLoss()

best_val_acc = 0.0
best_val_loss = float("inf")
best_acc_path = os.path.join(output_dir, "best_gender_acc_model.pth")
best_loss_path = os.path.join(output_dir, "best_gender_loss_model.pth")

log_file = open(os.path.join(output_dir, "log.txt"), "w")

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct, total = 0, 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = correct / total
    print(f"Train Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}")

    model.eval()
    val_loss = 0.0
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_epoch_loss = val_loss / len(val_loader.dataset)
    val_epoch_acc = val_correct / val_total
    print(f"Val   Loss: {val_epoch_loss:.4f} | Accuracy: {val_epoch_acc:.4f}")

    log_file.write(f"Epoch {epoch+1}/{num_epochs}:\n")
    log_file.write(f"Train Loss: {epoch_loss:.4f} | Accuracy: {epoch_acc:.4f}\n")
    log_file.write(f"Val   Loss: {val_epoch_loss:.4f} | Accuracy: {val_epoch_acc:.4f}\n")
    log_file.flush()

    if val_epoch_acc > best_val_acc:
        best_val_acc = val_epoch_acc
        torch.save(model.state_dict(), best_acc_path)
        print(f"=> Saved new best ACC model ({best_val_acc:.4f})")

    if val_epoch_loss < best_val_loss:
        best_val_loss = val_epoch_loss
        torch.save(model.state_dict(), best_loss_path)
        print(f"=> Saved new best LOSS model ({best_val_loss:.4f})")

print("\n Đánh giá với mô hình có ACC cao nhất:")
model.load_state_dict(torch.load(best_acc_path))
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
test_acc = accuracy_score(all_labels, all_preds)
print(f" Final Test Accuracy (Best ACC Model): {test_acc:.4f}")
log_file.write(f"\n Final Test Accuracy (Best ACC Model): {test_acc:.4f}\n")

print("\n Đánh giá với mô hình có LOSS thấp nhất:")
model.load_state_dict(torch.load(best_loss_path))
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
test_acc_loss = accuracy_score(all_labels, all_preds)
print(f" Final Test Accuracy (Best LOSS Model): {test_acc_loss:.4f}")
log_file.write(f" Final Test Accuracy (Best LOSS Model): {test_acc_loss:.4f}\n")
log_file.close()
