import matplotlib.pyplot as plt
import numpy as np
import os
import tensorflow as tf
import keras
import builtins

# --- THE SURGICAL FIX FOR THE LAMBDA ERROR ---
builtins.keras = keras

model_path = 'models/brain_tumor_model.keras'
test_dir = os.path.join('data', 'classification', 'training')
class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# Load and repair model
if os.path.exists(model_path):
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={'keras': keras},
        safe_mode=False
    )
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Lambda):
            layer.function.__globals__['keras'] = keras
    print("✅ Model loaded for Error Analysis.")
else:
    print(f"❌ Error: Model not found!")
    exit()

def analyze_errors(num_to_show=12):
    errors = []
    
    # 1. Collect all images
    all_images = []
    for root, _, files in os.walk(test_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                all_images.append(os.path.join(root, f))

    print("🔍 Scanning for misclassifications...")
    
    # 2. Find mistakes
    for path in all_images:
        actual_name = os.path.basename(os.path.dirname(path))
        
        img = tf.keras.utils.load_img(path, target_size=(224, 224))
        arr = tf.keras.utils.img_to_array(img)
        img_batch = np.expand_dims(arr, axis=0)
        
        preds = model.predict(img_batch, verbose=0)
        pred_idx = np.argmax(preds)
        pred_name = class_names[pred_idx]

        if actual_name.lower() != pred_name.lower():
            errors.append({
                'path': path,
                'actual': actual_name,
                'predicted': pred_name,
                'conf': np.max(preds) * 100
            })
        
        if len(errors) >= num_to_show:
            break

    # 3. Plot the "Hall of Shame"
    if not errors:
        print("👏 No errors found in the scanned sample!")
        return

    plt.figure(figsize=(15, 12))
    plt.suptitle("Error Analysis: The 'Hall of Shame' (Misclassifications)", fontsize=20, color='red')

    for i, err in enumerate(errors):
        plt.subplot(3, 4, i + 1)
        img = tf.keras.utils.load_img(err['path'])
        plt.imshow(img)
        
        # Everything here is Red because these are all mistakes
        plt.title(f"TRUE: {err['actual']}\nPRED: {err['predicted']}\n({err['conf']:.1f}%)", 
                  color='red', fontsize=10, fontweight='bold')
        plt.axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    os.makedirs('reports', exist_ok=True)
    plt.savefig('reports/error_analysis.png')
    print(f"🚀 Found {len(errors)} errors. Saved to reports/error_analysis.png")
    plt.show()

if __name__ == "__main__":
    analyze_errors()