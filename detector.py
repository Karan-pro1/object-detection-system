import cv2
import tensorflow as tf
from tensorflow import keras
from boxes import SIZE, LABELS


def preprocess(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (SIZE, SIZE)).astype("float32") / 127.5 - 1


def build(pretrained=False):
    backbone = keras.applications.MobileNetV2(
        input_shape=(SIZE, SIZE, 3), include_top=False,
        weights="imagenet" if pretrained else None)
    features = backbone.get_layer("block_13_expand_relu").output
    base = keras.Model(backbone.input, features)
    base.trainable = not pretrained
    x = keras.layers.Conv2D(128, 3, padding="same", activation="relu")(base.output)
    out = keras.layers.Conv2D(5 + len(LABELS), 1)(x)
    return keras.Model(base.input, out)


def loss(target, logits):
    mask = target[..., 0]
    count = tf.maximum(tf.reduce_sum(mask), 1.)
    obj = tf.nn.weighted_cross_entropy_with_logits(mask, logits[..., 0], 10.)
    box = tf.reduce_sum(tf.abs(target[..., 1:5] - tf.sigmoid(logits[..., 1:5])), -1)
    cls = tf.nn.softmax_cross_entropy_with_logits(target[..., 5:], logits[..., 5:])
    return tf.reduce_mean(obj) + tf.reduce_sum(mask * (5 * box + cls)) / count
