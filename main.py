import pandas as pd

data = pd.read_csv("iris.csv")

print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nFlower Species:")
print(data["species"].unique())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nSpecies Count:")
print(data["species"].value_counts())

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Separate input and output
X = data.drop("species", axis=1)
y = data["species"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create Logistic Regression model
lr_model = LogisticRegression()

# Train the model
lr_model.fit(X_train, y_train)

# Predict flower species
lr_predictions = lr_model.predict(X_test)

# Calculate accuracy
lr_accuracy = accuracy_score(y_test, lr_predictions)

print("\nLogistic Regression Accuracy:")
print(lr_accuracy)

from sklearn.tree import DecisionTreeClassifier

# Create Decision Tree model
dt_model = DecisionTreeClassifier(random_state=42)

# Train the model
dt_model.fit(X_train, y_train)

# Predict flower species
dt_predictions = dt_model.predict(X_test)

# Calculate accuracy
dt_accuracy = accuracy_score(y_test, dt_predictions)

print("\nDecision Tree Accuracy:")
print(dt_accuracy)

from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Logistic Regression Evaluation
print("\nLogistic Regression Report:")
print(classification_report(y_test, lr_predictions))

# Decision Tree Evaluation
print("\nDecision Tree Report:")
print(classification_report(y_test, dt_predictions))

# Confusion Matrix
cm = confusion_matrix(y_test, dt_predictions)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

from sklearn.tree import DecisionTreeClassifier

# Decision Tree Model
dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_predictions)

print("\nDecision Tree Accuracy:")
print(dt_accuracy)

print("\nMODEL COMPARISON")

print("Logistic Regression:", lr_accuracy)
print("Decision Tree:", dt_accuracy)

if lr_accuracy > dt_accuracy:
    print("Best Model: Logistic Regression")
elif dt_accuracy > lr_accuracy:
    print("Best Model: Decision Tree")
else:
    print("Both models have equal accuracy")

    lr_cm = confusion_matrix(y_test, lr_predictions)

plt.figure(figsize=(6, 4))
sns.heatmap(lr_cm, annot=True, fmt="d", cmap="Blues")
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 14. Decision Tree Confusion Matrix
dt_cm = confusion_matrix(y_test, dt_predictions)

plt.figure(figsize=(6, 4))
sns.heatmap(dt_cm, annot=True, fmt="d", cmap="Greens")
plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nIRIS CLASSIFICATION PROJECT COMPLETED!")