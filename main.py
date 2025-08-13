# main.py
import numpy as np
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

from data import generate_image_dataset

# Label names for human-friendly printing
LABEL_NAMES = {
    0: "horizontal line",
    1: "blank",
    2: "vertical line"
}

def print_image(img_flat):
    """
    Prints an 8x8 image to the console using '#' for filled pixels and ' ' for empty.
    """
    img = img_flat.reshape(8, 8)
    for row in img:
        print("".join('#' if pixel == 1 else ' ' for pixel in row))
    print()

def main():
    # Load dataset
    X, y = generate_image_dataset(samples_per_class=200)
    X = X.astype(np.float32)

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True
    )

    # Build model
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

    # Train model
    model.fit(
        X_train, y_train,
        epochs=15,
        batch_size=32,
        validation_split=0.1,
        verbose=1
    )

    # Evaluate on test set
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {acc:.4f} | Test Loss: {loss:.4f}\n")

    # Show some predictions visually
    num_samples_to_show = 5
    sample_indices = np.random.choice(len(X_test), num_samples_to_show, replace=False)
    preds = model.predict(X_test[sample_indices])

    for idx, pred in zip(sample_indices, preds):
        predicted_label = np.argmax(pred)
        true_label = y_test[np.where(sample_indices == idx)[0][0]]  # match index
        print_image(X_test[idx])
        print(f"True: {LABEL_NAMES[true_label]}")
        print(f"Pred: {LABEL_NAMES[predicted_label]}")
        print("-" * 30)



main()