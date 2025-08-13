import numpy as np

def generate_blank():
    """
    Returns an 8x8 NumPy array of zeros (white pixels).
    """
    return np.zeros((8, 8), dtype=int)

def generate_horizontal_line():
    """
    Returns an 8x8 NumPy array with exactly one row filled with 1s (black pixels).
    The row is chosen randomly.
    """
    img = np.zeros((8, 8), dtype=int)
    row = np.random.randint(0, 8)  # pick random row index
    img[row] = 1
    return img

def generate_image_dataset(samples_per_class=100):
    """
    Generates a dataset of flattened images and their labels.

    Labels:
    0 = horizontal_line
    1 = blank
    2 = vertical_line

    Returns:
        X: NumPy array of shape (num_samples, 64)
        y: NumPy array of shape (num_samples,)
    """
    X = []
    y = []

    # Horizontal lines
    for _ in range(samples_per_class):
        X.append(generate_horizontal_line().flatten())
        y.append(0)

    # Blank images
    for _ in range(samples_per_class):
        X.append(generate_blank().flatten())
        y.append(1)

    # Vertical lines (added in task 4)
    for _ in range(samples_per_class):
        X.append(generate_vertical_line().flatten())
        y.append(2)

    X = np.array(X)
    y = np.array(y)

    return X, y

def generate_vertical_line():
    """
    Returns an 8x8 NumPy array with exactly one column filled with 1s (black pixels).
    The column is chosen randomly.
    """
    img = np.zeros((8, 8), dtype=int)
    col = np.random.randint(0, 8)
    img[:, col] = 1
    return img