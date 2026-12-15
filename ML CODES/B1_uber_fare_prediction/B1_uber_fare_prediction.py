# B1 - Uber fare prediction: Linear Regression vs Random Forest

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# ============ CHANGE ONLY THIS PART FOR A NEW DATASET ============
FILE = "uber.csv"                                     # your CSV file name
TARGET = "fare_amount"                                # number column to predict
DROP = ["Unnamed: 0", "key"]                          # ID columns that aren't useful
DATE_COL = "pickup_datetime"                          # date/time column, or None
PICKUP = ["pickup_longitude", "pickup_latitude"]      # [longitude, latitude], or None
DROPOFF = ["dropoff_longitude", "dropoff_latitude"]   # [longitude, latitude], or None
# =================================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 250)

# 1. Pre-process the dataset
df = pd.read_csv(FILE)
df = df.drop(columns=DROP)   # drop columns that aren't useful
df = df.dropna()             # drop rows with missing values

if DATE_COL:
    # Split the date/time into number columns
    dt = pd.to_datetime(df[DATE_COL])
    df["hour"] = dt.dt.hour
    df["day"] = dt.dt.day
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["dayofweek"] = dt.dt.dayofweek
    df = df.drop(columns=[DATE_COL])

if PICKUP and DROPOFF:
    # Trip distance in km from pickup to drop-off (haversine formula)
    lon1, lat1 = np.radians(df[PICKUP[0]]), np.radians(df[PICKUP[1]])
    lon2, lat2 = np.radians(df[DROPOFF[0]]), np.radians(df[DROPOFF[1]])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    df["distance_km"] = 6371 * 2 * np.arcsin(np.sqrt(a))

    # Remove impossible trips: 0 coordinates or 0 distance
    df = df[(df[PICKUP + DROPOFF] != 0).all(axis=1) & (df["distance_km"] > 0)]

df = df[df[TARGET] > 0]   # a fare can't be zero or negative

# 2. Identify outliers: values more than 3 standard deviations from the mean
numeric = df.select_dtypes(include="number").columns
z = ((df[numeric] - df[numeric].mean()) / df[numeric].std()).abs()
outliers = z > 3

print("Outliers per column:")
print(outliers.sum())

df.boxplot(column=[TARGET])
plt.title("Outliers in " + TARGET)
plt.show()

df = df[~outliers.any(axis=1)]
print("\nRows left after removing outliers:", len(df))

# 3. Check the correlation
print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True).round(2))
print("\nCorrelation with " + TARGET + ":")
print(df.corr(numeric_only=True)[TARGET].drop(TARGET).sort_values(ascending=False).round(2))

# 4. Implement linear regression and random forest regression models
df = pd.get_dummies(df, drop_first=True)   # text columns -> 0/1 columns
X = df.drop(columns=[TARGET])
y = df[TARGET]

# 80% of the rows train the models, 20% are kept aside to test them
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=50, random_state=42, n_jobs=-1
    )
}

# 5. Evaluate the models and compare R2 and RMSE
scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )
    scores[name] = r2

    print("\n", name)
    print("R2 Score:", round(r2, 3))
    print("RMSE:", round(rmse, 3))

print("\nBetter model (higher R2):", max(scores, key=scores.get))

# Sample output (shortened)
#   Outliers per column: fare_amount 5253, passenger_count 4160,
#                        distance_km 58, each coordinate about 120-140, ...
#   (a box plot of fare_amount opens)
#   Rows left after removing outliers: 184544
#   Correlation Matrix: (a 12 x 12 table)
#   Correlation with fare_amount: distance_km 0.69, dropoff_longitude 0.28, ...
#    Linear Regression    R2 Score: 0.573    RMSE: 4.18
#    Random Forest        R2 Score: 0.846    RMSE: 2.507
#   Better model (higher R2): Random Forest
#
# Output explained:
# - Outliers: values more than 3 standard deviations from their column's
#   mean (z-score > 3). In the box plot they are the dots above the whiskers.
# - Correlation runs from -1 to 1; close to 0 means no linear relationship.
#   distance_km (0.69) is by far the strongest: longer trips cost more.
# - R2: how much of the variation in fares the model explains
#   (1 = perfect, 0 = no better than always guessing the average fare).
# - RMSE: a typical prediction error, in the same unit as the fare (dollars).
# - Random Forest explains 85% of the variation with a typical error of about
#   $2.5, versus 57% and about $4.2 for Linear Regression, so it is the
#   better model here.
#
# Theory
# - Regression predicts a number (here the fare) from input columns, called
#   features.
# - Linear Regression fits a straight-line relationship
#   y = b0 + b1*x1 + b2*x2 + ... + bp*xp, choosing the b values that make
#   the sum of squared errors as small as possible (Ordinary Least Squares).
# - Random Forest trains many decision trees, each on a random sample of
#   the rows drawn with replacement (a bootstrap sample), and averages their
#   predictions (bagging). It can learn curved, non-linear patterns and
#   overfits less than a single tree.
# - Outliers by z-score: z = (x - mean) / standard deviation. A value with
#   |z| > 3 is treated as an outlier.
# - Correlation (Pearson r) measures how strongly two columns move together
#   in a straight line, from -1 to +1.
# - Haversine formula: the distance between two latitude/longitude points
#   on a sphere (the Earth, radius 6371 km).
# - R2 = 1 - (sum of squared errors / total sum of squares)
#   RMSE = square root of the mean of (actual - predicted)^2
#
# Time complexity (n rows, p features, T trees)
# - Pre-processing, z-scores and the train/test split: O(n * p).
#   The correlation matrix: O(n * p^2).
# - Linear Regression: training O(n * p^2 + p^3), predicting one row O(p).
# - Random Forest: training about O(T * p * n log n), predicting one row
#   O(T * tree depth). n_jobs=-1 trains the trees in parallel on all CPU
#   cores.
#
# Space complexity
# - O(n * p) for the data. Linear Regression stores only p + 1 numbers;
#   Random Forest stores T trees, each with up to O(n) nodes.
