import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

fig, ax = plt.subplots(figsize=(12, 6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Input image
ax.add_patch(Rectangle((4, 72), 12, 12, facecolor='#f5f5f5', edgecolor='black'))
ax.text(10, 78, 'Input\n28x28x1', ha='center', va='center', fontsize=9)

# Conv1
ax.add_patch(Rectangle((24, 70), 14, 16, facecolor='#dceefb', edgecolor='#2c7fb8'))
ax.text(31, 78, 'Conv2D\n32 filters', ha='center', va='center', fontsize=9)

# Pool1
ax.add_patch(Rectangle((44, 72), 10, 12, facecolor='#e8f5e9', edgecolor='#2e7d32'))
ax.text(49, 78, 'MaxPool', ha='center', va='center', fontsize=9)

# Conv2
ax.add_patch(Rectangle((60, 70), 14, 16, facecolor='#dceefb', edgecolor='#2c7fb8'))
ax.text(67, 78, 'Conv2D\n64 filters', ha='center', va='center', fontsize=9)

# Pool2
ax.add_patch(Rectangle((80, 72), 10, 12, facecolor='#e8f5e9', edgecolor='#2e7d32'))
ax.text(85, 78, 'MaxPool', ha='center', va='center', fontsize=9)

# Flatten
ax.add_patch(Rectangle((4, 30), 12, 12, facecolor='#fff3cd', edgecolor='#b8860b'))
ax.text(10, 36, 'Flatten', ha='center', va='center', fontsize=9)

# Dense
ax.add_patch(Rectangle((24, 28), 14, 16, facecolor='#f8d7da', edgecolor='#c0392b'))
ax.text(31, 36, 'Dense\n128 nodes', ha='center', va='center', fontsize=9)

# Output
ax.add_patch(Circle((67, 36), 8, facecolor='#e2d9f3', edgecolor='#6c5ce7'))
ax.text(67, 36, 'Output\n10 classes', ha='center', va='center', fontsize=9)

# Arrows
arrow_props = dict(arrowstyle='->', lw=1.2, color='gray')
ax.annotate('', xy=(24, 78), xytext=(16, 78), arrowprops=arrow_props)
ax.annotate('', xy=(38, 78), xytext=(34, 78), arrowprops=arrow_props)
ax.annotate('', xy=(54, 78), xytext=(50, 78), arrowprops=arrow_props)
ax.annotate('', xy=(74, 78), xytext=(70, 78), arrowprops=arrow_props)
ax.annotate('', xy=(90, 78), xytext=(86, 78), arrowprops=arrow_props)
ax.annotate('', xy=(10, 72), xytext=(10, 42), arrowprops=arrow_props)
ax.annotate('', xy=(24, 36), xytext=(16, 36), arrowprops=arrow_props)
ax.annotate('', xy=(67, 28), xytext=(67, 44), arrowprops=arrow_props)

plt.tight_layout()
plt.savefig('models/cnn_structure.png', dpi=200)
plt.show()
