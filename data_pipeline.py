import tensorflow as tf
import tensorflow_datasets as tfds

from augmentation import augment_image
from preprocess import prepare_example
from boxes import SIZE, GRID, LABELS


BATCH_SIZE = 16


def create_dataset(split, training=False):

    dataset, info = tfds.load(
        "voc/2007",
        split=split,
        with_info=True,
        shuffle_files=training
    )

    class_names = info.features["objects"]["label"].names

    if training:
        dataset = dataset.shuffle(
            buffer_size=256,
            seed=42
        )

    def process_example(example):

        image = example["image"]
        boxes = example["objects"]["bbox"]
        labels = example["objects"]["label"]

        if training:
            image, boxes = augment_image(image, boxes)

        def prepare(image, boxes, labels):

            sample = {
                "image": image,
                "objects": {
                    "bbox": boxes,
                    "label": labels
                }
            }

            return prepare_example(sample, class_names)

        image, target = tf.py_function(
            func=prepare,
            inp=[image, boxes, labels],
            Tout=[tf.float32, tf.float32]
        )

        image.set_shape((SIZE, SIZE, 3))
        target.set_shape((GRID, GRID, 5 + len(LABELS)))

        return image, target

    dataset = dataset.map(
        process_example,
        num_parallel_calls=2
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


if __name__ == "__main__":

    print("Preparing training dataset...")

    train_dataset = create_dataset(
        "train",
        training=True
    )

    print("Preparing validation dataset...")

    val_dataset = create_dataset(
        "validation",
        training=False
    )

    print("\nDataset Summary")

    print("Training batches:", len(train_dataset))
    print("Validation batches:", len(val_dataset))

    for name, dataset in [
        ("Training", train_dataset),
        ("Validation", val_dataset)
    ]:

        images, targets = next(iter(dataset))

        print(f"\n{name} Batch")

        print("Image shape:", images.shape)
        print("Target shape:", targets.shape)
        print("Image type:", images.dtype)

        print(
            "Encoded objects:",
            int(tf.reduce_sum(targets[..., 0]).numpy())
        )

        tf.debugging.assert_all_finite(
            images, "Invalid image values"
        )

        tf.debugging.assert_all_finite(
            targets, "Invalid target values"
        )

        tf.debugging.assert_greater_equal(
            images, -1.0
        )

        tf.debugging.assert_less_equal(
            images, 1.0
        )

    print("\nData pipeline test completed successfully!")