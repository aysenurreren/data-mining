import torch
import numpy as np
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


DATA_DIR = "dataset/val"
BATCH_SIZE = 32
CLASS_NAMES = ['erkek_kazak', 'erkek_tisort', 'kadın_kazak', 'kadın_tisort']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)


resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
resnet.fc = torch.nn.Identity()
resnet.to(DEVICE)
resnet.eval()

X, y = [], []

with torch.no_grad():
    for images, labels in loader:
        images = images.to(DEVICE)
        features = resnet(images)
        X.append(features.cpu().numpy())
        y.append(labels.numpy())

X = np.concatenate(X)
y = np.concatenate(y)


rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X, y)
preds = rf.predict(X)


cm = confusion_matrix(y, preds)
disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)

disp.plot(cmap=plt.cm.Greens, xticks_rotation=45)
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.savefig("rf_confusion_matrix.png")
plt.show()


report = classification_report(y, preds, target_names=CLASS_NAMES, digits=4)
print(report)

with open("rf_classification_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

print("✅ Random Forest çıktıları kaydedildi")
