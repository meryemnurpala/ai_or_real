import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MODELİ YÜKLE
model = models.efficientnet_b0()
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
model.load_state_dict(torch.load("best_ai_detector.pth", map_location=device))
model.to(device)
model.eval()

# TRANSFORM
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# FOTOĞRAF YÜKLE
image_path = "test.jpg"  # buraya test foto koy
image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# TAHMİN
with torch.no_grad():
    output = model(image)
    _, pred = torch.max(output, 1)

classes = ["fake", "real"]

print("Tahmin:", classes[pred.item()])