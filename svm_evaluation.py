import torch
import numpy as np
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.svm import SVC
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


# SVM
svm = SVC(kernel="rbf", C=10)
svm.fit(X, y)
preds = svm.predict(X)


# CONFUSION MATRIX
cm = confusion_matrix(y, preds)
disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)

disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("SVM Confusion Matrix")
plt.tight_layout()
plt.savefig("svm_confusion_matrix.png")
plt.show()


report = classification_report(y, preds, target_names=CLASS_NAMES, digits=4)
print(report)

with open("svm_classification_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

print("✅ SVM çıktıları kaydedildi")
