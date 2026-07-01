# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

import os
print(os.getcwd())    #Current folder
print(os.listdir())    #file and folder

# Step 2: Load dataset
data = pd.read_csv("dataset.csv\\loan_approval_dataset.csv")

# Step 3: Convert text data into numbers
encoder = LabelEncoder()

for column in data.columns:
    if data[column].dtype == "object":
        data[column] = encoder.fit_transform(data[column])

# Step 4: Separate input and output
X = data.drop("Loan_Status", axis=1)  # Input features
y = data["Loan_Status"]               # Target variable

# Step 5: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Create the model
model = RandomForestClassifier()

# Step 7: Train the model
model.fit(X_train, y_train)

# Step 8: Make predictions
predictions = model.predict(X_test)

# Step 9: Check accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)