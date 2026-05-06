import pandas as pd
import numpy as np
import pickle

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv('student-mat.csv', sep=';')

# Features and Target
X = df.drop(columns=['G3'])
y = df['G3']

# Separate numeric and categorical columns
num_features = X.select_dtypes(exclude='object').columns
cat_features = X.select_dtypes(include='object').columns

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("OneHotEncoder", OneHotEncoder(handle_unknown='ignore'), cat_features),
        ("StandardScaler", StandardScaler(), num_features)
    ]
)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fit preprocessor and transform
X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed  = preprocessor.transform(X_test)

# Train Linear Regression Model
model = LinearRegression()
model.fit(X_train_transformed, y_train)

# Check accuracy
y_pred   = model.predict(X_test_transformed)
accuracy = r2_score(y_test, y_pred) * 100
print(f"Model R2 Accuracy: {accuracy:.2f}%")

# Save model, preprocessor and column names
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)

with open('columns.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print("model.pkl        -> saved!")
print("preprocessor.pkl -> saved!")
print("columns.pkl      -> saved!")