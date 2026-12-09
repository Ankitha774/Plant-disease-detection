
import torch
import timm
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image

# 1. Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"
IMAGE_SIZE = 224

IMAGE_PATH = "dataset/test/Tomato_Spider_mites_Two_spotted_spider_mite/dba37938-bb5c-41cd-9a81-76827e1e2bbd___Com.G_SpM_FL 9466.JPG"
CHECKPOINT_PATH = "results/best_plant_disease_convnext.pt"

# 2. Load checkpoint
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)

class_to_idx = checkpoint["class_to_idx"]
idx_to_class = {v: k for k, v in class_to_idx.items()}

# 3. Load model
model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=len(class_to_idx))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

# 4. Image preprocessing
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

image = Image.open(IMAGE_PATH).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(DEVICE)

# 5. Predict
with torch.no_grad():
    logits = model(image_tensor)
    probabilities = torch.softmax(logits, dim=1)[0]

# 6. Display all class probabilities
ranked = torch.argsort(probabilities, descending=True)

print("\nPrediction probabilities")
print("-" * 65)

for index in ranked:
    class_name = idx_to_class[index.item()]
    probability = probabilities[index].item() * 100
    print(f"{class_name:55s} {probability:7.3f}%")

# 7. Top two predictions
top1 = ranked[0].item()
top2 = ranked[1].item()

print("\nTop prediction:", idx_to_class[top1])
print("Second prediction:", idx_to_class[top2])
print("Probability difference:", f"{(probabilities[top1] - probabilities[top2]).item() * 100:.3f}%")
print("Actual class: Tomato_Spider_mites_Two_spotted_spider_mite")
