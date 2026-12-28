import numpy as np
import matplotlib.pyplot as plt

methods = [
    "A. Fixed\nEAR",
    "B. EAR +\nTemp.",
    "C. EAR +\nMAR",
    "D. EAR + MAR\n+ Pose",
    "E. Adapt. +\nTemp. + CNN"
]

accuracy = [66.86, 75.60, 74.94, 76.75, 76.34]
macro_f1 = [66.60, 75.30, 74.70, 76.60, 76.10]
far      = [42.50, 13.20, 14.50, 14.50, 13.20]

x = np.arange(len(methods))
width = 0.25

fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=300)

rects1 = ax.bar(x - width, accuracy, width, label="Accuracy (%)", color="#1f77b4")
rects2 = ax.bar(x,         macro_f1, width, label="Macro-F1 (%)", color="#2ca02c")
rects3 = ax.bar(x + width, far,      width, label="False Alarm Rate (%)", color="#d62728")

# Bars ke upar exact values show karne ke liye
for rects in [rects1, rects2, rects3]:
    for rect in rects:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=7)

ax.set_ylabel("Percentage (%)", fontsize=10)
ax.set_title("End-to-End Drowsiness Detection Performance (Methods A–E)", fontsize=10.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=8.5)
ax.set_ylim(0, 90)
ax.grid(axis="y", linestyle="--", alpha=0.45)
ax.legend(loc="upper right", fontsize=8.5, frameon=True)

plt.tight_layout()
plt.savefig("ablation_comparison.png", dpi=300, bbox_inches="tight")
print("Saved: ablation_comparison.png")