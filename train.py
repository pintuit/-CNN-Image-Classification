import os
import matplotlib.pyplot as plt
import tensorflow as tf

from src.data_loader import load_data
from src.model import make_model


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    (x_train, y_train), (x_val, y_val), _ = load_data()
    model = make_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            "models/cnn_model.keras",
            monitor="val_loss",
            save_best_only=True
        )
    ]

    print("\nTraining started. The first run may take a little time.")
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=20,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )

    # Save the final best model as well.
    model.save("models/cnn_model.keras")

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/accuracy.png")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/loss.png")
    plt.close()

    print("\nTraining finished. Model and graphs are saved.")


if __name__ == "__main__":
    main()
