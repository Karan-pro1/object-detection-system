import cv2
import numpy as np

from load_dataset import load_dataset
from boxes import encode, SIZE
from detector import preprocess


def prepare_example(example, class_names):

    image = example["image"].numpy()

    height, width = image.shape[:2]

    boxes = example["objects"]["bbox"].numpy()
    labels = example["objects"]["label"].numpy()

    objects = []

    for box, label in zip(boxes, labels):

        ymin, xmin, ymax, xmax = box

        x1 = float(xmin) * width
        y1 = float(ymin) * height
        x2 = float(xmax) * width
        y2 = float(ymax) * height

        objects.append(
            (class_names[label], x1, y1, x2, y2)
        )

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    processed_image = preprocess(image_bgr)

    target = encode(objects, width, height)

    return processed_image, target


if __name__ == "__main__":

    dataset, class_names = load_dataset()

    images = []
    targets = []

    for example in dataset.take(8):

        image, target = prepare_example(
            example, class_names
        )

        images.append(image)
        targets.append(target)

    images = np.stack(images)
    targets = np.stack(targets)

    print("\nPreprocessing Results")

    print("Image batch shape:", images.shape)
    print("Target batch shape:", targets.shape)

    print("Minimum pixel value:", images.min())
    print("Maximum pixel value:", images.max())

    print("Image data type:", images.dtype)

    print("Encoded objects:", int(targets[..., 0].sum()))

    assert images.shape == (8, SIZE, SIZE, 3)
    assert targets.shape == (8, 10, 10, 25)
    assert images.min() >= -1
    assert images.max() <= 1

    print("\nPreprocessing completed successfully!")