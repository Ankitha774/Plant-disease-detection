
import torch
import timm
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

# 1. Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"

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

# 4. Select final ConvNeXt block
target_layer = model.stages[-1].blocks[-1]

activations = []
gradients = []

def forward_hook(module, inputs, output):
    activations.append(output)

def backward_hook(module, grad_input, grad_output):
    gradients.append(grad_output[0])

target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# 5. Load and preprocess image
image = Image.open(IMAGE_PATH).convert("RGB")
original_image = np.array(image.resize((224, 224)))

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])

image_tensor = transform(image).unsqueeze(0).to(DEVICE)

# 6. Forward pass
model.zero_grad(set_to_none=True)
logits = model(image_tensor)

predicted_class = logits.argmax(dim=1).item()
predicted_name = idx_to_class[predicted_class]

# 7. Backward pass for predicted class
score = logits[0, predicted_class]
score.backward()

# 8. Calculate Grad-CAM
activation = activations[0].detach()
gradient = gradients[0].detach()

weights = gradient.mean(dim=(2, 3), keepdim=True)
cam = (weights * activation).sum(dim=1).squeeze(0)
cam = torch.relu(cam)

cam = cam.cpu().numpy()
cam = cv2.resize(cam, (224, 224))
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

# 9. Create heatmap
heatmap = np.uint8(255 * cam)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

overlay = cv2.addWeighted(original_image, 0.55, heatmap, 0.45, 0)

# 10. Save and display
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(original_image)
plt.title("Original image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(heatmap)
plt.title("Grad-CAM heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title(f"Predicted: {predicted_name}")
plt.axis("off")

plt.tight_layout()
plt.savefig("results/gradcam_misclassified.png", dpi=200, bbox_inches="tight")
plt.show()

print("Predicted class:", predicted_name)
print("Grad-CAM saved: results/gradcam_misclassified.png")
