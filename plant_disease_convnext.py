from pathlib import Path
from collections import defaultdict
import hashlib
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import IMG_EXTENSIONS

import albumentations as A
from albumentations.pytorch import ToTensorV2

from torchmetrics.classification import MulticlassAccuracy, MulticlassConfusionMatrix
from sklearn.metrics import classification_report


# 1. Configuration

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 5
ACCUM_STEPS = 4
EFFECTIVE_BATCH_SIZE = BATCH_SIZE * ACCUM_STEPS
EPOCHS = 8
LEARNING_RATE = 1e-4
NUM_WORKERS = 2
MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = RESULTS_DIR / "best_plant_disease_convnext.pt"

IMAGE_EXTENSIONS = set(IMG_EXTENSIONS)


# 2. Reproducibility and device

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"

print("\n1. Device information")
print("Device:", device)

if use_amp:
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")


# 3. Check dataset directories

for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")

print("\n2. Dataset directories")
print("Train:", TRAIN_DIR)
print("Validation:", VAL_DIR)
print("Test:", TEST_DIR)


# 4. Exact duplicate audit and exclusion

print("\n3. Exact duplicate audit")

split_directories = {"train": TRAIN_DIR, "validation": VAL_DIR, "test": TEST_DIR}
split_priority = {"train": 0, "validation": 1, "test": 2}
hash_groups = defaultdict(list)
total_files = 0

for split, folder in split_directories.items():
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_groups[digest].append({"split": split, "path": path, "class_name": path.parent.name})
        total_files += 1

label_conflicts = [(digest, records) for digest, records in hash_groups.items() if len({r["class_name"] for r in records}) > 1]

if label_conflicts:
    print("ERROR: Exact duplicate images have conflicting class labels.")
    for digest, records in label_conflicts:
        print("\nHash:", digest)
        for record in records:
            print(record["split"], record["class_name"], record["path"])
    raise ValueError("Resolve conflicting image labels before training.")

kept_paths = {"train": set(), "validation": set(), "test": set()}
audit_records = []
cross_split_groups = 0
within_split_groups = 0
excluded_count = 0

for digest, records in hash_groups.items():
    records = sorted(records, key=lambda r: (split_priority[r["split"]], str(r["path"])))
    if len(records) > 1:
        if len({r["split"] for r in records}) > 1:
            cross_split_groups += 1
        else:
            within_split_groups += 1

    keeper = records[0]
    kept_paths[keeper["split"]].add(keeper["path"])

    for index, record in enumerate(records):
        status = "KEPT" if index == 0 else "EXCLUDED_EXACT_DUPLICATE"
        if index > 0:
            excluded_count += 1
        audit_records.append({
            "hash": digest,
            "split": record["split"],
            "class": record["class_name"],
            "path": str(record["path"]),
            "status": status,
            "kept_path": str(keeper["path"])
        })

audit_df = pd.DataFrame(audit_records)
audit_df.to_csv(RESULTS_DIR / "duplicate_audit.csv", index=False)

print("Total image files:", total_files)
print("Unique image hashes:", len(hash_groups))
print("Cross-split duplicate groups:", cross_split_groups)
print("Within-split duplicate groups:", within_split_groups)
print("Files excluded from datasets:", excluded_count)

for split in ["train", "validation", "test"]:
    print(f"{split.capitalize()} images retained:", len(kept_paths[split]))

print("Duplicate audit saved:", RESULTS_DIR / "duplicate_audit.csv")


# 5. Data augmentation

train_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=20, p=0.5),
    A.Affine(scale=(0.9, 1.1), shear=(-5, 5), p=0.4),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.3),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

eval_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])


# 6. Custom dataset

class AlbumentationsFolder(ImageFolder):
    def __init__(self, root, transform, allowed_paths):
        super().__init__(root=str(root), transform=None)
        self.samples = [(path, target) for path, target in self.samples if Path(path) in allowed_paths]
        self.imgs = self.samples
        self.targets = [target for _, target in self.samples]
        self.transform = transform

    def __getitem__(self, index):
        image_path, target = self.samples[index]
        image = cv2.imread(image_path)

        if image is None:
            raise RuntimeError(f"Unable to read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            image = self.transform(image=image)["image"]

        return image, target


# 7. Load cleaned datasets

print("\n4. Load cleaned datasets")

train_ds = AlbumentationsFolder(TRAIN_DIR, train_transform, kept_paths["train"])
val_ds = AlbumentationsFolder(VAL_DIR, eval_transform, kept_paths["validation"])
test_ds = AlbumentationsFolder(TEST_DIR, eval_transform, kept_paths["test"])

if train_ds.class_to_idx != val_ds.class_to_idx or train_ds.class_to_idx != test_ds.class_to_idx:
    raise ValueError("Class mappings differ between train, validation and test datasets.")

classes = train_ds.classes
num_classes = len(classes)

if not train_ds or not val_ds or not test_ds:
    raise ValueError("One of the cleaned datasets is empty.")

print("Number of classes:", num_classes)
for index, class_name in enumerate(classes):
    print(f"{index}: {class_name}")

print("Clean training images:", len(train_ds))
print("Clean validation images:", len(val_ds))
print("Clean test images:", len(test_ds))


# 8. Class distribution

def get_class_counts(dataset):
    return np.bincount(dataset.targets, minlength=num_classes)

distribution = pd.DataFrame({
    "Class": classes,
    "Train": get_class_counts(train_ds),
    "Validation": get_class_counts(val_ds),
    "Test": get_class_counts(test_ds)
})

print("\n5. Cleaned class distribution")
print(distribution.to_string(index=False))
distribution.to_csv(RESULTS_DIR / "class_distribution_cleaned.csv", index=False)

distribution.set_index("Class").plot(kind="bar", figsize=(16, 7))
plt.title("Plant Disease Dataset Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.xticks(rotation=75)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "class_distribution_cleaned.png", dpi=300)
plt.close()


# 9. DataLoaders

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=use_amp, persistent_workers=NUM_WORKERS > 0)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_amp, persistent_workers=NUM_WORKERS > 0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_amp, persistent_workers=NUM_WORKERS > 0)

print("\n6. DataLoader information")
print("Micro batch size:", BATCH_SIZE)
print("Gradient accumulation steps:", ACCUM_STEPS)
print("Effective batch size:", EFFECTIVE_BATCH_SIZE)
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))


# 10. Load ConvNeXt

print("\n7. Load ConvNeXt model")

model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=num_classes).to(device)
total_parameters = sum(parameter.numel() for parameter in model.parameters())
trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

print("Model:", MODEL_NAME)
print("Total parameters:", f"{total_parameters:,}")
print("Trainable parameters:", f"{trainable_parameters:,}")


# 11. Loss, optimizer, scheduler and metrics

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

train_accuracy_metric = MulticlassAccuracy(num_classes=num_classes, average="micro").to(device)
val_accuracy_metric = MulticlassAccuracy(num_classes=num_classes, average="micro").to(device)
test_accuracy_metric = MulticlassAccuracy(num_classes=num_classes, average="micro").to(device)
test_confusion_metric = MulticlassConfusionMatrix(num_classes=num_classes).to(device)


# 12. Training history

history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
best_val_acc = 0.0


# 13. Training and validation

print("\n8. Start training")

for epoch in range(EPOCHS):
    model.train()
    train_accuracy_metric.reset()
    train_running_loss = 0.0
    train_samples = 0
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        current_batch_size = labels.size(0)

        group_start = (batch_idx // ACCUM_STEPS) * ACCUM_STEPS
        group_end = min(group_start + ACCUM_STEPS, len(train_loader))
        group_total_samples = min(group_end * BATCH_SIZE, len(train_ds)) - group_start * BATCH_SIZE

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)
            scaled_loss = loss * (current_batch_size / group_total_samples)

        scaler.scale(scaled_loss).backward()
        train_running_loss += loss.item() * current_batch_size
        train_samples += current_batch_size
        train_accuracy_metric.update(outputs.detach(), labels)

        group_complete = (batch_idx + 1) % ACCUM_STEPS == 0 or batch_idx + 1 == len(train_loader)
        if group_complete:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    train_loss = train_running_loss / train_samples
    train_accuracy = train_accuracy_metric.compute().item()

    model.eval()
    val_accuracy_metric.reset()
    val_running_loss = 0.0
    val_samples = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            val_running_loss += loss.item() * batch_size
            val_samples += batch_size
            val_accuracy_metric.update(outputs, labels)

    val_loss = val_running_loss / val_samples
    val_accuracy = val_accuracy_metric.compute().item()
    scheduler.step()

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.4%}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4%}")
    print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.8f}")

    if val_accuracy > best_val_acc:
        best_val_acc = val_accuracy
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc": best_val_acc,
            "class_to_idx": train_ds.class_to_idx,
            "model_name": MODEL_NAME
        }, CHECKPOINT_PATH)
        print("Best model checkpoint saved!")

print("\n9. Training completed")
print("Best validation accuracy:", f"{best_val_acc:.6%}")


# 14. Save training history

pd.DataFrame(history).to_csv(RESULTS_DIR / "training_history.csv", index=False)


# 15. Load best model

print("\n10. Load best model")

checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Best checkpoint epoch:", checkpoint["epoch"])
print("Best validation accuracy:", f"{checkpoint['best_val_acc']:.6%}")


# 16. Test evaluation with TorchMetrics

print("\n11. Test evaluation")

test_accuracy_metric.reset()
test_confusion_metric.reset()
all_predictions = []
all_labels = []
all_paths = [path for path, _ in test_ds.samples]

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(images)

        predictions = outputs.argmax(dim=1)
        test_accuracy_metric.update(predictions, labels)
        test_confusion_metric.update(predictions, labels)
        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

test_accuracy = test_accuracy_metric.compute().item()
cm = test_confusion_metric.compute().cpu().numpy()

print("Test accuracy:", f"{test_accuracy:.6%}")


# 17. Classification report

report = classification_report(all_labels, all_predictions, labels=list(range(num_classes)), target_names=classes, digits=4, zero_division=0)

print("\n12. Classification report")
print(report)
(RESULTS_DIR / "classification_report.txt").write_text(report)


# 18. Save misclassified images

misclassified = [
    {"image_path": str(path), "actual_class": classes[actual], "predicted_class": classes[predicted]}
    for path, actual, predicted in zip(all_paths, all_labels, all_predictions)
    if actual != predicted
]

pd.DataFrame(misclassified, columns=["image_path", "actual_class", "predicted_class"]).to_csv(RESULTS_DIR / "misclassified_images.csv", index=False)
print("Misclassified images:", len(misclassified))
print("Misclassification report saved:", RESULTS_DIR / "misclassified_images.csv")


# 19. Confusion matrix

plt.figure(figsize=(15, 12))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()
plt.xticks(np.arange(num_classes), classes, rotation=90)
plt.yticks(np.arange(num_classes), classes)
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=300)
plt.close()


# 20. Accuracy curve

plt.figure(figsize=(9, 6))
plt.plot(range(1, EPOCHS + 1), history["train_accuracy"], label="Training Accuracy")
plt.plot(range(1, EPOCHS + 1), history["val_accuracy"], label="Validation Accuracy")
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "accuracy_curve.png", dpi=300)
plt.close()


# 21. Loss curve

plt.figure(figsize=(9, 6))
plt.plot(range(1, EPOCHS + 1), history["train_loss"], label="Training Loss")
plt.plot(range(1, EPOCHS + 1), history["val_loss"], label="Validation Loss")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "loss_curve.png", dpi=300)
plt.close()


# 22. Final results

print("\n13. Final results")
print("Best validation accuracy:", f"{best_val_acc:.6%}")
print("Test accuracy:", f"{test_accuracy:.6%}")
print("Clean training images:", len(train_ds))
print("Clean validation images:", len(val_ds))
print("Clean test images:", len(test_ds))
print("Results saved in:", RESULTS_DIR)
print("\nGenerated files:")

for file in sorted(RESULTS_DIR.iterdir()):
    print(file.name)

print("\ncompleted")
