# B3 - Bank customer churn prediction with a neural network

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ============ CHANGE ONLY THIS PART FOR A NEW DATASET ============
FILE = "Churn_Modelling.csv"                    # your CSV file name
TARGET = "Exited"                               # column to predict
DROP = ["RowNumber", "CustomerId", "Surname"]   # ID / name columns to ignore
# =================================================================

# 1. Read the dataset
df = pd.read_csv(FILE)

# 2. Distinguish feature and target set
X = df.drop(columns=DROP + [TARGET])
X = pd.get_dummies(X, drop_first=True)   # text columns -> 0/1 columns
y = df[TARGET]

# 80% train / 20% test; stratify keeps the same churn ratio in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Normalize the train and test data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Initialize and build the model
models = {
    "Basic Neural Network (1 hidden layer)": MLPClassifier(
        hidden_layer_sizes=(6,), max_iter=500, random_state=42
    ),
    # Improvement: 2 hidden layers + stronger L2 regularization (alpha)
    # to reduce overfitting
    "Improved Neural Network (2 hidden layers)": MLPClassifier(
        hidden_layer_sizes=(32, 16), alpha=1.0,
        max_iter=500, random_state=42
    )
}

# 5. Print accuracy score and confusion matrix
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n", name)
    print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# Sample output
#    Basic Neural Network (1 hidden layer)
#   Accuracy: 0.865
#   Confusion Matrix:
#   [[1535   58]
#    [ 213  194]]
#
#    Improved Neural Network (2 hidden layers)
#   Accuracy: 0.869
#   Confusion Matrix:
#   [[1545   48]
#    [ 214  193]]
#
# Output explained:
# - Accuracy: about 87% of the 2000 test customers are predicted correctly.
# - Confusion matrix: rows are the actual result, columns the prediction.
#     [[stayed, predicted stay     stayed, predicted leave]
#      [left, predicted stay       left, predicted leave]]
# - The improved network makes fewer false alarms (48 vs 58), so its
#   accuracy is slightly higher.
# - Both still miss about half of the customers who left (213 of 407).
#   About 80% of customers stay, so the data is imbalanced, and accuracy
#   alone makes the model look better at finding leavers than it really is.
#
# Theory
# - Customer churn: predict whether a customer leaves the bank (Exited = 1)
#   or stays (0).
# - A neural network (Multi-Layer Perceptron) is built from layers of
#   neurons: input layer (one neuron per feature) -> hidden layer(s) ->
#   output layer. Each neuron takes a weighted sum of its inputs plus a
#   bias, then applies an activation function: ReLU, max(0, x), in the
#   hidden layers and sigmoid at the output, which gives the probability of
#   leaving as a number between 0 and 1.
# - Training: a forward pass makes predictions, log-loss (cross-entropy)
#   measures the error, backpropagation works out how much each weight
#   contributed to that error, and the Adam optimizer adjusts the weights.
#   One pass over all the training rows is an epoch.
# - Normalization (StandardScaler) puts every feature on the same scale, so
#   training converges faster and no column dominates.
# - alpha is L2 regularization: it penalizes large weights, which reduces
#   overfitting (doing well on the training data but badly on new data).
#
# Time complexity (n rows, W weights in the network, E epochs)
# - Training: O(n * W * E). Every epoch runs a forward and a backward pass
#   over every row.
# - Predicting one row: O(W).
#
# Space complexity
# - O(W) for the weights, plus O(n * p) for the data (p features).
