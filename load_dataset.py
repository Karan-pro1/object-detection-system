import tensorflow_datasets as tfds


def load_dataset():
    print("Loading Pascal VOC 2007 dataset...")

    dataset, info = tfds.load(
        "voc/2007",
        split="train",
        with_info=True,
        shuffle_files=False
    )

    print("\nDataset loaded successfully!")

    print("\nDataset Information")

    print("Dataset name:", info.name)
    print("Training images:", info.splits["train"].num_examples)
    print("Validation images:", info.splits["validation"].num_examples)
    print("Testing images:", info.splits["test"].num_examples)

    class_names = info.features["objects"]["label"].names

    print("\nTotal classes:", len(class_names))

    print("\nObject Classes:")

    for index, name in enumerate(class_names):
        print(index, "-", name)

    return dataset, class_names


if __name__ == "__main__":
    dataset, class_names = load_dataset()

    for example in dataset.take(1):
        image = example["image"]
        objects = example["objects"]

        print("\nSample Image Information")
        print("Image shape:", image.shape)
        print("Number of objects:", len(objects["label"]))

        print("\nBounding boxes:")
        print(objects["bbox"].numpy())

        print("\nDetected annotations:")

        for label in objects["label"].numpy():
            print(class_names[label])