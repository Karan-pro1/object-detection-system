import cv2
import numpy as np

image = np.full((500, 800, 3), 255, dtype=np.uint8)

cv2.rectangle(image, (100, 100), (350, 400), (0, 180, 0), 3)

cv2.putText(
    image,
    "Person",
    (100, 90),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 180, 0),
    2
)

cv2.rectangle(image, (450, 200), (700, 400), (255, 0, 0), 3)

cv2.putText(
    image,
    "Car",
    (450, 190),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (255, 0, 0),
    2
)

cv2.imwrite("bounding_boxes.jpg", image)

print("Image generated successfully!")