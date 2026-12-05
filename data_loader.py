import tensorflow as tf

# CIFAR-10 is included with TensorFlow, so it downloads automatically.
def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # Keep a small part of the training data for validation.
    x_val = x_train[-5000:]
    y_val = y_train[-5000:]
    x_train = x_train[:-5000]
    y_train = y_train[:-5000]

    # Pixel values are easier for the model to learn when they are between 0 and 1.
    x_train = x_train.astype("float32") / 255.0
    x_val = x_val.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
