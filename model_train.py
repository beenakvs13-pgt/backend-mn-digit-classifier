# model_train.py
# This script trains a scikit-learn model on the MNIST dataset and saves it to model.pkl

import joblib
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

def train_model():
    print("Loading MNIST dataset (this may take a few minutes)...")
    # Fetching MNIST 784 (28x28 digits)
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
    
    X = mnist.data / 255.0  # Normalize pixel values to [0, 1]
    y = mnist.target.astype(int)
    
    print(f"Dataset loaded. X shape: {X.shape}")
    
    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training MLPClassifier (Neural Network)...")
    # A simple Multi-layer Perceptron classifier
    model = MLPClassifier(hidden_layer_sizes=(50,), max_iter=10, alpha=1e-4,
                        solver='sgd', verbose=10, random_state=1,
                        learning_rate_init=.1)
    
    model.fit(X_train, y_train)
    
    # Calculate accuracy
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(f"Training complete. Accuracy: {acc * 100:.2f}%")
    
    # Save the model
    print("Saving model to model.pkl...")
    joblib.dump(model, 'model.pkl')
    print("Model saved successfully.")

if __name__ == "__main__":
    train_model()
