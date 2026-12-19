import tensorflow as tf
import cv2
import numpy as np
import os

from load_dataset import load_dataset


def augment_image(image, boxes):

    image = tf.image.convert_image_dtype(
        image, tf.float32
    )

    if tf.random.uniform(()) > 0.5:

        image = tf.image.flip_left_right(image)

        ymin, xmin, ymax, xmax = tf.unstack(
            boxes, axis=1
        )

        boxes = tf.stack(
            [ymin, 1 - xmax, ymax, 1 - xmin],
            axis=1
        )

    image = tf.image.random_brightness(
        image, max_delta=0.15
    )

    image = tf.image.random_contrast(
        image, lower=0.8, upper=1.2
    )

    image = tf.clip_by_value(image, 0.0, 1.0)

    image = tf.image.convert_image_dtype(
        image, tf.uint8
    )

    return image, boxes


if __name__ == "__main__":

    dataset, class_names = load_dataset()

    os.makedirs("augmented_samples", exist_ok=True)

    for example in dataset.take(1):

        original_image = example["image"]
        original_boxes = example["objects"]["bbox"]
        labels = example["objects"]["label"].numpy()

        for i in range(5):

            image, boxes = augment_image(
                original_image,
                original_boxes
            )

            image = image.numpy()
            boxes = boxes.numpy()

            assert np.all(boxes >= 0)
            assert np.all(boxes <= 1)

            image = cv2.cvtColor(
                image, cv2.COLOR_RGB2BGR
            )

            height, width = image.shape[:2]

            for box, label in zip(boxes, labels):

                ymin, xmin, ymax, xmax = box

                x1 = int(xmin * width)
                y1 = int(ymin * height)
                x2 = int(xmax * width)
                y2 = int(ymax * height)

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    class_names[label],
                    (x1, max(y1 - 5, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            path = f"augmented_samples/image_{i+1}.jpg"

            if not cv2.imwrite(path, image):
                raise IOError(f"Could not save {path}")

            print("Saved:", path)

    print("Data augmentation completed successfully!")