import torch
from torchvision import transforms, models
from PIL import Image
import sys
import os

MODEL_PATH = "models/cats_vs_dogs.pt"
CLASS_NAMES = ["koteł", "pieseł"]
TEST_DIR = "test"

# Sprawdzenie, czy podano nazwę pliku jako argument
if len(sys.argv) != 2:
    print(f"Użycie: python src/predict.py <nazwa_pliku>")
    sys.exit(1)

img_name = sys.argv[1]
img_path = os.path.join(TEST_DIR, img_name)

if not os.path.isfile(img_path):
    print(f"Brak pliku: {img_path}")
    sys.exit(1)

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

device = torch.device("cpu")
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

image = Image.open(img_path).convert("RGB")
tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    outputs = model(tensor)
    _, predicted = torch.max(outputs, 1)
    print(f"Rozpoznana klasa: {CLASS_NAMES[predicted.item()]}")