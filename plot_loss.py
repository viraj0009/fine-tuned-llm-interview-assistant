import json
import matplotlib.pyplot as plt


json_path = r"E:\temp_results\training_matrics.json"

with open(json_path, "r") as f:
    data = json.load(f)

epochs = [log["epoch"] for log in data if "loss" in log]
losses = [log["loss"] for log in data if "loss" in log]

plt.figure(figsize=(10, 6))
plt.plot(epochs, losses, label="Training Loss", color="blue", linewidth=2)

plt.title("Fine-Tuning Training Loss Curve", fontsize=14, fontweight="bold")
plt.xlabel("Epochs", fontsize=12)
plt.ylabel("Loss", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

output_image_path = r"E:\temp_results\loss_curve.png"
plt.savefig(output_image_path, dpi=300, bbox_inches="tight")
print(f"Success! Loss curve saved to {output_image_path}")

plt.show()