import cv2
import numpy as np
import tensorflow as tf
from detector import build, loss, preprocess
from boxes import encode

tf.keras.utils.set_random_seed(42)
image = np.zeros((200, 320, 3), np.uint8)
cv2.rectangle(image, (40, 50), (119, 149), (0, 0, 255), -1)
x = preprocess(image)[None]
# Dummy label exercises the training code only.
y = encode([("car", 40, 50, 120, 150)], 320, 200)[None]
model = build()
model.compile(optimizer="adam", loss=loss)
before = model.layers[-1].kernel.numpy().copy()
value = model.train_on_batch(x, y)
assert np.isfinite(value) and np.any(before != model.layers[-1].kernel.numpy())
assert tuple(model(x, training=False).shape) == y.shape
print("PASS | one synthetic training step | output", y.shape)
