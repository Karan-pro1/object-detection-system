import os
import cv2
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from detector import preprocess
from boxes import LABELS, GRID, corners


MODEL_PATH = "runs/training/best_model.keras"

CONFIDENCE_THRESHOLD = 0.50
IOU_THRESHOLD = 0.30


def load_model():

    print("Loading trained model...")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("Model loaded successfully!")

    return model


def detect_objects(model, image):

    processed = preprocess(image)

    processed = np.expand_dims(processed, axis=0)

    output = model(processed, training=False)[0]

    predictions = tf.sigmoid(output[..., :5]).numpy()

    class_probs = tf.nn.softmax(
        output[..., 5:], axis=-1
    ).numpy()

    boxes = []
    scores = []
    classes = []

    for i in range(GRID):

        for j in range(GRID):

            cell = predictions[i, j]

            objectness = cell[0]

            class_id = int(np.argmax(class_probs[i, j]))

            class_probability = class_probs[i, j, class_id]

            confidence = float(
                objectness * class_probability
            )

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            x1, y1, x2, y2 = corners(i, j, cell)

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([y1, x1, y2, x2])
            scores.append(confidence)
            classes.append(class_id)

    if not boxes:
        return []

    boxes = np.array(boxes, dtype=np.float32)
    scores = np.array(scores, dtype=np.float32)
    classes = np.array(classes)

    detections = []

    for class_id in np.unique(classes):

        indices = np.where(classes == class_id)[0]

        selected = tf.image.non_max_suppression(
            boxes[indices],
            scores[indices],
            max_output_size=20,
            iou_threshold=IOU_THRESHOLD
        ).numpy()

        for index in indices[selected]:

            detections.append({
                "label": LABELS[classes[index]],
                "confidence": float(scores[index]),
                "box": boxes[index]
            })

    return sorted(
        detections,
        key=lambda item: item["confidence"],
        reverse=True
    )


def draw_detections(image, detections):

    image = image.copy()

    height, width = image.shape[:2]

    for detection in detections:

        ymin, xmin, ymax, xmax = detection["box"]

        x1 = int(xmin * width)
        y1 = int(ymin * height)
        x2 = int(xmax * width)
        y2 = int(ymax * height)

        label = detection["label"]
        confidence = detection["confidence"]

        text = f"{label} {confidence:.1%}"

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            text,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    return image


if __name__ == "__main__":

    model = load_model()

    os.makedirs("predictions_filtered", exist_ok=True)

    dataset = tfds.load(
        "voc/2007",
        split="validation",
        shuffle_files=False
    )

    for index, example in enumerate(dataset.take(10)):

        image = example["image"].numpy()

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

        detections = detect_objects(model, image)

        result = draw_detections(image, detections)

        path = f"predictions_filtered/prediction_{index + 1}.jpg"

        if not cv2.imwrite(path, result):
            raise IOError(f"Could not save {path}")

        print(f"\nImage {index + 1}")

        if not detections:
            print("No objects above threshold")

        for detection in detections:

            print(
                detection["label"],
                f"{detection['confidence']:.2%}"
            )

    print("\nPrediction completed successfully!")