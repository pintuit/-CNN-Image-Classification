import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src.data_loader import load_data

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def main():
    if not os.path.exists("models/cnn_model.keras"):
        print("Model not found. Run: python -m src.train")
        return

    os.makedirs("outputs", exist_ok=True)
    _, _, (x_test, y_test) = load_data()
    model = tf.keras.models.load_model("models/cnn_model.keras")

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=1)
    predictions = model.predict(x_test, batch_size=64, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    actual_classes = y_test.reshape(-1)

    report = classification_report(
        actual_classes,
        predicted_classes,
        target_names=CLASS_NAMES,
        digits=4
    )
    with open("outputs/classification_report.txt", "w", encoding="utf-8") as file:
        file.write(f"Test accuracy: {test_accuracy:.4f}\n")
        file.write(f"Test loss: {test_loss:.4f}\n\n")
        file.write(report)

    matrix = confusion_matrix(actual_classes, predicted_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES
    )
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    print(f"Test accuracy: {test_accuracy:.4f}")
    print("\nClassification report saved in outputs/classification_report.txt")
    print("Confusion matrix saved in outputs/confusion_matrix.png")


if __name__ == "__main__":
    main()
