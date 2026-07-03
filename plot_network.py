from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

layers = [
    ("Input", "28×28×1"),
    ("Conv2D", "26×26×32"),
    ("MaxPool", "13×13×32"),
    ("Conv2D", "11×11×64"),
    ("MaxPool", "5×5×64"),
    ("Flatten", "1600"),
    ("Dense", "128"),
    ("Dropout", "128"),
    ("Output", "10"),
]

fig, ax = plt.subplots(figsize=(12, 4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

x_start = 10
x_gap = 10
y_center = 50
box_w = 10
box_h = 14

for i, (name, shape) in enumerate(layers):
    x = x_start + i * x_gap
    rect = Rectangle((x, y_center - box_h / 2), box_w, box_h, facecolor="#d9ecff", edgecolor="#2c7fb8", linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x + box_w / 2, y_center + 3, name, ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(x + box_w / 2, y_center - 4, shape, ha="center", va="center", fontsize=8)

for i in range(len(layers) - 1):
    x1 = x_start + i * x_gap + box_w
    x2 = x_start + (i + 1) * x_gap
    y = y_center
    ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="->", color="#4c4c4c", lw=1.2))

plt.tight_layout()
plt.savefig("models/network_topology.png", dpi=200)
plt.show()
