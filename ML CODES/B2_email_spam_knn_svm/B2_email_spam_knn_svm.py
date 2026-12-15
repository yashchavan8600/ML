# B2 - Email spam detection: K-Nearest Neighbors vs Support Vector Machine

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score)

# ============ CHANGE ONLY THIS PART FOR A NEW DATASET ============
FILE = "emails.csv"        # your CSV file name
TARGET = "Prediction"      # column to predict: 0 = Not Spam, 1 = Spam
DROP = ["Email No."]       # ID / name columns to ignore
# =================================================================

df = pd.read_csv(FILE)

# If TARGET is text instead of 0/1, uncomment and edit:
# df[TARGET] = df[TARGET].map({"ham": 0, "spam": 1})

X = df.drop(columns=DROP + [TARGET])
X = pd.get_dummies(X, drop_first=True)   # text columns -> 0/1 columns
y = df[TARGET]

print("Dataset Shape:", df.shape)
print("Not Spam:", (y == 0).sum(), " Spam:", (y == 1).sum())

# 80% train / 20% test; stratify keeps the same spam ratio in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": SVC(kernel="linear")
}

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n", name)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))
    print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
    print("Precision:", round(precision_score(y_test, predictions), 3))
    print("Recall:", round(recall_score(y_test, predictions), 3))
    print("F1 Score:", round(f1_score(y_test, predictions), 3))

# Sample output (metric lines joined to save space)
#   Dataset Shape: (2586, 3002)
#   Not Spam: 1836  Spam: 750
#
#    K-Nearest Neighbors
#   Confusion Matrix:
#   [[253 115]
#    [ 10 140]]
#   Accuracy: 0.759  Precision: 0.549  Recall: 0.933  F1 Score: 0.691
#
#    Support Vector Machine
#   Confusion Matrix:
#   [[348  20]
#    [ 10 140]]
#   Accuracy: 0.942  Precision: 0.875  Recall: 0.933  F1 Score: 0.903
#
# Output explained:
# - Shape: 2586 emails and 3002 columns (3000 word counts + name + label).
# - Confusion matrix: rows are the actual class, columns the predicted class.
#     [[normal kept as normal,    normal wrongly marked spam]
#      [spam missed,              spam caught]]
# - Accuracy: share of all test emails classified correctly.
# - Precision: of the emails marked spam, how many really were spam.
# - Recall: of the real spam emails, how many were caught.
# - F1 Score: one number that balances precision and recall.
# - Both models catch 140 of the 150 spam emails (recall 0.933), but KNN also
#   flags 115 normal emails as spam (precision 0.549) while SVM flags only 20.
#   So SVM is clearly the better model here.
#
# Theory
# - Classification: predict a class for each email, Spam (1) or Not Spam
#   (0). Each email is a row of word counts (a bag of words).
# - K-Nearest Neighbors (KNN): a lazy learner with no real training step.
#   To classify an email it finds the K = 5 training emails closest to it
#   (Euclidean distance) and takes the majority vote of their labels.
# - Support Vector Machine (SVM): finds the hyperplane (a flat dividing
#   boundary in many dimensions) that separates the two classes with the
#   widest possible margin. The training points closest to it are the
#   support vectors. kernel="linear" keeps the boundary flat.
# - StandardScaler: z = (x - mean) / std, so every column has the same
#   scale and no single word dominates the distance.
# - TP = spam caught, TN = normal kept, FP = normal marked spam,
#   FN = spam missed.
#   Accuracy  = (TP + TN) / total     Precision = TP / (TP + FP)
#   Recall    = TP / (TP + FN)        F1 = 2 * P * R / (P + R)
#
# Time complexity (n training rows, d features, s support vectors)
# - KNN training: O(1), it only stores the data. Predicting one email:
#   O(n * d), to measure the distance to every training email.
# - SVM training: roughly O(n^2 * d) to O(n^3 * d) for the solver
#   scikit-learn uses (libsvm). Predicting one email: O(s * d).
#
# Space complexity
# - KNN keeps the whole training set: O(n * d).
# - SVM keeps only the support vectors: O(s * d).
#
# Viva points
# - KNN does all its work at prediction time and struggles when there are
#   many columns (3000 word counts here), because distances between points
#   become less meaningful. A linear SVM copes well with this kind of data.
