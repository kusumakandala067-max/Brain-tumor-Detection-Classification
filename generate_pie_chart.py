import matplotlib.pyplot as plt
import os

# --- 1. DATASET COUNTS ---
# Replace these numbers with the actual counts from your dataset folders
class_names = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
image_counts = [300, 306, 405, 300]  # Based on your Screenshot (494) support values
colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99']
explode = (0.05, 0.05, 0.05, 0.05)  # "Explode" slices for better visibility

# --- 2. GENERATE PIE CHART ---
plt.figure(figsize=(8, 8))
plt.pie(image_counts, explode=explode, labels=class_names, colors=colors,
        autopct='%1.1f%%', shadow=True, startangle=140)

plt.title('Distribution of Test Dataset Classes', fontsize=14, fontweight='bold')
plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.

# --- 3. SAVE TO REPORTS ---
REPORT_DIR = 'reports'
if not os.path.exists(REPORT_DIR):
    os.makedirs(REPORT_DIR)

plt.savefig(os.path.join(REPORT_DIR, 'dataset_distribution_pie.png'), dpi=300)
print("✅ Pie chart saved to reports/dataset_distribution_pie.png")
plt.show()