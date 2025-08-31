import pandas as pd
import numpy as np
import librosa
import librosa.display
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Synthetic data generation (replace with actual audio feature extraction)
def generate_synthetic_data(num_samples=100):
    genres = ['Pop', 'Rock', 'Electronic', 'Classical', 'Jazz']
    data = []
    for i in range(num_samples):
        genre = np.random.choice(genres)
        # Simulate audio features (replace with actual feature extraction)
        feature1 = np.random.normal(loc=genres.index(genre) * 5, scale=2)
        feature2 = np.random.normal(loc=genres.index(genre) * 3, scale=1.5)
        feature3 = np.random.normal(loc=genres.index(genre) * 7, scale=2.5)
        data.append([feature1, feature2, feature3, genre])
    df = pd.DataFrame(data, columns=['feature1', 'feature2', 'feature3', 'genre'])
    return df

# Create synthetic dataset
df = generate_synthetic_data(num_samples=500)

# Data preprocessing
X = df[['feature1', 'feature2', 'feature3']]
y = df['genre']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model training (Naive Bayes)
model = GaussianNB()
model.fit(X_train, y_train)

# Model evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")
print(classification_report(y_test, y_pred))

# Example prediction (using synthetic data)
example_song = np.array([[2, 1, 3]]) # Example audio features
example_song_scaled = scaler.transform(example_song)
predicted_genre = model.predict(example_song_scaled)[0]
print(f"Predicted genre for example song: {predicted_genre}")

#Visualization (replace with more meaningful visualizations)
plt.figure(figsize=(8, 6))
plt.scatter(X_test[:, 0], X_test[:, 1], c=np.array([['Pop', 'Rock', 'Electronic', 'Classical', 'Jazz'].index(genre) for genre in y_test]), cmap='viridis')
plt.title('Genre Classification Results (Synthetic Data)')
plt.xlabel('Feature 1 (Scaled)')
plt.ylabel('Feature 2 (Scaled)')
plt.colorbar(ticks=range(5), label='Genre')
plt.show()