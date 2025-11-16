import os
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# 1. Hiperparametry
BATCH_SIZE = 16
EPOCHS = 2
LR = 0.001
DATA_DIR = "./data/train"

# 2. Transformacje
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# 3. Dataset i DataLoader
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# 4. Prosty model (pretrained ResNet18)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)  # 2 klasy: koty, psy
model = model.to(device)

# 5. Funkcja kosztu i optymalizator
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# 6. Trening
for epoch in range(EPOCHS):
    total_loss = 0
    correct = 0
    total = 0
    model.train()
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    acc = 100 * correct / total
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss:.2f}, Acc: {acc:.1f}%")

# 7. Zapisz model
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/cats_vs_dogs.pt")
print("Model zapisany do models/cats_vs_dogs.pt")