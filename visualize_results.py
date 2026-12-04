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
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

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
    print("✅ Model loaded successfully!")
else:
    print(f"❌ Error: Model not found!")
    exit()

def show_comparison_grid(num_images=36):
    # Large figure for 36 images like the reference
    plt.figure(figsize=(20, 22))
    plt.suptitle("Comparison Predictions vs Actual Labels (36 images)", fontsize=20)
    
    all_images = []
    for root, _, files in os.walk(test_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                all_images.append(os.path.join(root, f))

    samples = np.random.choice(all_images, num_images, replace=False)

    for i, path in enumerate(samples):
        # 1. Get Actual Label from folder name
        actual_name = os.path.basename(os.path.dirname(path))
        
        # 2. Process Image
        img = tf.keras.utils.load_img(path, target_size=(224, 224))
        arr = tf.keras.utils.img_to_array(img)
        img_batch = np.expand_dims(arr, axis=0)
        
        # 3. Predict
        preds = model.predict(img_batch, verbose=0)
        pred_idx = np.argmax(preds)
        pred_name = class_names[pred_idx]

        # 4. COLOR LOGIC: One color for the whole title
        is_correct = actual_name.lower() == pred_name.lower()
        text_color = 'green' if is_correct else 'red'
        
        # 5. Plotting (6x6 grid)
        plt.subplot(6, 6, i + 1)
        plt.imshow(img)
        
        # Clear, single-color titles
        # 'True' matches the Kaggle style
        plt.title(f"True: {actual_name}\nPred: {pred_name}", 
                  color=text_color, fontsize=10, fontweight='bold')
        
        # Ensure no text is drawn INSIDE the image axis
        plt.axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    os.makedirs('reports', exist_ok=True)
    plt.savefig('reports/final_comparison_grid.png')
    print("🚀 DONE! Check the window for the 36-image grid.")
    plt.show()

if __name__ == "__main__":
    show_comparison_grid()