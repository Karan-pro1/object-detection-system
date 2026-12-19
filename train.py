import os
import argparse
import tensorflow as tf

from detector import build, loss
from data_pipeline import create_dataset


def train(epochs=20, quick_test=False):

    tf.keras.utils.set_random_seed(42)

    output_dir = "runs/quick_test" if quick_test else "runs/training"

    os.makedirs(output_dir, exist_ok=True)

    print("Loading datasets...")

    train_dataset = create_dataset(
        "train",
        training=True
    )

    val_dataset = create_dataset(
        "validation",
        training=False
    )

    if quick_test:
        train_dataset = train_dataset.take(3)
        val_dataset = val_dataset.take(2)
        epochs = 1

    print("Building object detection model...")

    model = build(pretrained=True)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss=loss
    )

    model.summary()

    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(
                output_dir, "best_model.keras"
            ),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.000001,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            os.path.join(
                output_dir, "training_log.csv"
            )
        ),

        tf.keras.callbacks.TerminateOnNaN()
    ]

    print("\nStarting training...")

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callbacks
    )

    model.save(
        os.path.join(output_dir, "final_model.keras")
    )

    print("\nTraining finished!")

    print(
        "Best validation loss:",
        min(history.history["val_loss"])
    )

    print("Model saved in:", output_dir)

    return history


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick-test",
        action="store_true"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20
    )

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        quick_test=args.quick_test
    )