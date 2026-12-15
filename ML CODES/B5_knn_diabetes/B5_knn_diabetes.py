# B5 - Diabetes prediction with K-Nearest Neighbors (KNN)

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score
)

# ============ CHANGE ONLY THIS PART FOR A NEW DATASET ============
FILE = "diabetes.csv"      # your CSV file name
TARGET = "Outcome"         # column to predict (0/1)
DROP = []                  # ID / name columns to ignore, e.g. ["Id"]
# =================================================================

df = pd.read_csv(FILE)

# If TARGET is text instead of 0/1, uncomment and edit:
# df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})

X = df.drop(columns=DROP + [TARGET])
X = pd.get_dummies(X, drop_first=True)   # text columns -> 0/1 columns
y = df[TARGET]

# 80% train / 20% test; stratify keeps the same diabetic ratio in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("Accuracy:", round(accuracy, 3))
print("Error Rate:", round(1 - accuracy, 3))
print("Precision:", round(
    precision_score(y_test, predictions, zero_division=0), 3
))
print("Recall:", round(
    recall_score(y_test, predictions, zero_division=0), 3
))

# Sample output
#   Confusion Matrix:
#   [[80 20]
#    [26 28]]
#   Accuracy: 0.701
#   Error Rate: 0.299
#   Precision: 0.583
#   Recall: 0.519
#
# Output explained:
# - Confusion matrix: rows are the actual result, columns the prediction.
#     [[healthy, predicted healthy (80)    healthy, predicted diabetic (20)]
#      [diabetic, predicted healthy (26)   diabetic, predicted diabetic (28)]]
# - Accuracy: 70% of the 154 test patients are classified correctly.
# - Error rate = 1 - accuracy: 30% are classified wrongly.
# - Precision: of the patients predicted diabetic, 58% really are.
# - Recall: of the patients who really are diabetic, the model finds 52%.
#
# Theory
# - KNN classifies a new patient by finding the K = 5 most similar patients
#   in the training data and taking the majority vote of their outcomes
#   (diabetic or not).
# - Similarity is measured with Euclidean distance:
#   d(a, b) = sqrt((a1 - b1)^2 + (a2 - b2)^2 + ... + (ap - bp)^2)
# - Features must be scaled first (StandardScaler). Otherwise a column with
#   large numbers such as Insulin would outweigh one with small numbers such
#   as DiabetesPedigreeFunction.
# - Choosing K: a small K is sensitive to noise, a large K blurs the
#   boundary between the classes. An odd K avoids ties between two classes.
# - Error rate = 1 - accuracy = (FP + FN) / total
#   Precision = TP / (TP + FP)        Recall = TP / (TP + FN)
#
# Time complexity (n training rows, p features)
# - Training: O(1), KNN only stores the data (it is a lazy learner).
#   If scikit-learn chooses to build a KD-tree, that takes O(n log n).
# - Predicting one patient: O(n * p) to compare with every training row,
#   then pick the K closest. A KD-tree makes a typical lookup faster.
#
# Space complexity
# - O(n * p): the whole training set is kept.
