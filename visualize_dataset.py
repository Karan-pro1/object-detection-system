import cv2
import os
from load_dataset import load_dataset

dataset, class_names = load_dataset()

os.makedirs("samples", exist_ok=True)

for index, example in enumerate(dataset.take(10)):

    image = example["image"].numpy()
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    height, width = image.shape[:2]

    boxes = example["objects"]["bbox"].numpy()
    labels = example["objects"]["label"].numpy()

    for box, label in zip(boxes, labels):

        ymin, xmin, ymax, xmax = box

        x1 = int(xmin * width)
        y1 = int(ymin * height)
        x2 = int(xmax * width)
        y2 = int(ymax * height)

        class_name = class_names[label]

        cv2.rectangle(image, (x1, y1), (x2, y2),
                      (0, 255, 0), 2)

        cv2.putText(image, class_name,
                    (x1, max(y1 - 5, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

    output_path = f"samples/image_{index + 1}.jpg"

    if not cv2.imwrite(output_path, image):
        raise IOError(f"Could not save {output_path}")

    print("Saved:", output_path)

print("Visualization completed successfully!")