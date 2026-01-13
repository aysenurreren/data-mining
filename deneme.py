import os
import shutil
from PIL import Image
import torch
from torchvision import transforms, models

# ======================
# AYARLAR
# ======================
MODEL_PATH = "model.pth"
SOURCE_DIR = "dataset/val"          # RESİMLER BURADA
TARGET_DIR = "dataset/vall_all"     # SINIFLANDIRILMIŞ ÇIKTI
CLASS_NAMES = ['erkek_kazak', 'erkek_tisort', 'kadın_kazak', 'kadın_tisort']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# MODEL
# ======================
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ======================
# TRANSFORM
# ======================
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ======================
# SINIF KLASÖRLERİ
# ======================
for cls in CLASS_NAMES:
    os.makedirs(os.path.join(TARGET_DIR, cls), exist_ok=True)

# ======================
# SINIFLANDIRMA
# ======================
image_count = 0

for file in os.listdir(SOURCE_DIR):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        image_count += 1
        src_path = os.path.join(SOURCE_DIR, file)

        image = Image.open(src_path).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)
            pred = torch.argmax(output, 1).item()

        dest_path = os.path.join(TARGET_DIR, CLASS_NAMES[pred], file)
        shutil.move(src_path, dest_path)

        print(f"{file} → {CLASS_NAMES[pred]}")

if image_count == 0:
    print("⚠️ dataset/val içinde görsel bulunamadı!")
else:
    print(f"\n✅ Toplam {image_count} görsel sınıflandırıldı.")
