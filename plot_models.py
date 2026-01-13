import matplotlib.pyplot as plt
import numpy as np


classes = ['erkek_kazak', 'erkek_tisort', 'kadın_kazak', 'kadın_tisort']

# ANN çıktıları
ann_precision = [0.8663, 0.8398, 0.7947, 0.7085]
ann_recall    = [0.8750, 0.7716, 0.7588, 0.7900]
ann_f1        = [0.8706, 0.8042, 0.7763, 0.7470]

# RF çıktıları
rf_precision = [1.0, 1.0, 1.0, 1.0]
rf_recall    = [1.0, 1.0, 1.0, 1.0]
rf_f1        = [1.0, 1.0, 1.0, 1.0]

# SVM çıktıları
svm_precision = [1.0, 1.0, 1.0, 0.9950]
svm_recall    = [1.0, 1.0, 0.9950, 1.0]
svm_f1        = [1.0, 1.0, 0.9975, 0.9975]


x = np.arange(len(classes))

plt.figure(figsize=(12,6))

# ANN
plt.plot(x, ann_precision, marker='o', label='ANN Precision', linestyle='--')
plt.plot(x, ann_recall, marker='o', label='ANN Recall', linestyle='--')
plt.plot(x, ann_f1, marker='o', label='ANN F1-score', linestyle='--')

# RF
plt.plot(x, rf_precision, marker='s', label='RF Precision')
plt.plot(x, rf_recall, marker='s', label='RF Recall')
plt.plot(x, rf_f1, marker='s', label='RF F1-score')

# SVM
plt.plot(x, svm_precision, marker='^', label='SVM Precision')
plt.plot(x, svm_recall, marker='^', label='SVM Recall')
plt.plot(x, svm_f1, marker='^', label='SVM F1-score')

plt.xticks(x, classes)
plt.ylim(0.6, 1.05)
plt.ylabel('Score')
plt.title('Model Performans Karşılaştırması (ANN, RF, SVM)')
plt.legend()
plt.grid(True)
plt.show()
