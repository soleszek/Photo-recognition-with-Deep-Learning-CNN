import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os

# Parametry
MODEL_PATH = "models/cats_vs_dogs.pt"
VAL_DIR = "data/val"
BATCH_SIZE = 16
CLASS_NAMES = ["cat", "dog"]

# Transformacje - takie jak podczas trenowania!
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# Dataset i DataLoader walidacyjny
val_dataset = datasets.ImageFolder(VAL_DIR, transform=transform)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Załaduj model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

acc = 100 * correct / total if total else 0
print(f"Dokładność na walidacji: {acc:.2f}% ({correct}/{total})")