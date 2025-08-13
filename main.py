# main.py
import numpy as np
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

from data import generate_image_dataset

LABEL_NAMES = {
    0: "horizontal line",
    1: "blank",
    2: "vertical line"
}

def print_image(img_flat):
    """
    Prints an 8x8 image in a human-readable format.
    Converts 1s to '#' and 0s to ' ' for visualization.
    """
    img = img_flat.reshape(8, 8)
    for row in img:
        print("".join('#' if pixel == 1 else ' ' for pixel in row))
    print()

def main():
    """
    Main function to generate dataset, train the model, and evaluate it.
    """
    X, y = generate_image_dataset(samples_per_class=200)
    # X = X.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True
    )

    model = Sequential([
        Dense(64, activation='relu', input_shape=(64,)),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        X_train, y_train,
        epochs=15,
        batch_size=32,
        validation_split=0.1,
        verbose=1
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {acc:.4f} | Test Loss: {loss:.4f}\n")

    # Pick 5 random test samples
    sample_indices = np.random.choice(len(X_test), 5, replace=False)

    # Loop through each one
    for idx in sample_indices:
        pred = model.predict(X_test[idx].reshape(1, 64), verbose=0)
        predicted_label = np.argmax(pred)
        true_label = y_test[idx]

        print_image(X_test[idx])
        print(f"True: {LABEL_NAMES[true_label]}")
        print(f"Prediction: {LABEL_NAMES[predicted_label]}")
        print("-" * 30)



main()