import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load the dataset
df = pd.read_csv("Crop_recommendation.csv")

# Encode the labels
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['label'])

# Split the data
X = df.drop(columns='label', axis=1)
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

# Train the model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Prediction function
def predict_crop(N, P, K, temperature, humidity, pH, rainfall):
    input_data = np.array([[N, P, K, temperature, humidity, pH, rainfall]])
    predicted_label = rf.predict(input_data)[0]
    predicted_crop = label_encoder.inverse_transform([predicted_label])[0]
    return predicted_crop
