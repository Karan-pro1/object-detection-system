import csv
import os
import matplotlib.pyplot as plt

epochs = []
training_loss = []
validation_loss = []
learning_rates = []

with open("runs/training/training_log.csv") as file:

    reader = csv.DictReader(file)

    for row in reader:
        epochs.append(int(row["epoch"]) + 1)
        training_loss.append(float(row["loss"]))
        validation_loss.append(float(row["val_loss"]))
        learning_rates.append(float(row["learning_rate"]))

best_epoch = epochs[
    validation_loss.index(min(validation_loss))
]

os.makedirs("results", exist_ok=True)

plt.style.use("ggplot")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

fig.suptitle(
    "Object Detection System - Training Performance",
    fontsize=18,
    fontweight="bold"
)

axes[0].plot(
    epochs, training_loss,
    marker="o",
    color="#2563EB",
    label="Training Loss"
)

axes[0].plot(
    epochs, validation_loss,
    marker="o",
    color="#DC2626",
    label="Validation Loss"
)

axes[0].axvline(
    best_epoch,
    color="green",
    linestyle="--",
    label=f"Best Epoch: {best_epoch}"
)

axes[0].set_title("Training vs Validation Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(
    epochs,
    learning_rates,
    marker="o",
    color="#7C3AED"
)

axes[1].set_title("Learning Rate Schedule")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Learning Rate")
axes[1].set_yscale("log")

plt.tight_layout()

plt.savefig(
    "results/training_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Total epochs:", len(epochs))
print("Best epoch:", best_epoch)
print("Best validation loss:", min(validation_loss))
print("Training graphs generated successfully!")