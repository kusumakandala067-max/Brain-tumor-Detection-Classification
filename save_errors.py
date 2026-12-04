import os
import numpy as np
import tensorflow as tf
import keras
import builtins
import matplotlib.pyplot as plt

# --- THE FIX FOR THE LAMBDA ERROR ---
builtins.keras = keras

model_path = 'models/brain_tumor_model.keras'
test_path = os.path.join('data', 'classification', 'testing') 
class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# Load and repair model
model = tf.keras.models.load_model(model_path, custom_objects={'keras': keras}, safe_mode=False)
for layer in model.layers:
    if isinstance(layer, tf.keras.layers.Lambda):
        layer.function.__globals__['keras'] = keras

def save_misclassified():
    # 1. Setup Output Folder
    output_dir = 'reports/misclassified_images'
    os.makedirs(output_dir, exist_ok=True)
    print(f"📂 Saving errors to: {output_dir}")

    # 2. Load Data (Shuffle=False is CRITICAL here)
    datagen = tf.keras.preprocessing.image.ImageDataGenerator()
    test_loader = datagen.flow_from_directory(
        test_path,
        target_size=(224, 224),
        batch_size=1, # Process one by one to capture every image
        class_mode='categorical',
        shuffle=False
    )

    count = 0
    print("🔎 Searching for the 81 mispredictions...")

    for i in range(len(test_loader)):
        img, label = test_loader[i]
        prediction = model.predict(img, verbose=0)
        
        pred_idx = np.argmax(prediction)
        true_idx = np.argmax(label)

        if pred_idx != true_idx:
            count += 1
            filename = os.path.basename(test_loader.filenames[i])
            
            # Create a descriptive title for the image
            plt.figure(figsize=(5,5))
            plt.imshow(img[0].astype('uint8'))
            plt.title(f"Actual: {class_names[true_idx]}\nPredicted: {class_names[pred_idx]}")
            plt.axis('off')
            
            # Save the image with a name that tells the story
            save_name = f"error_{count}_{class_names[true_idx]}_as_{class_names[pred_idx]}.png"
            plt.savefig(os.path.join(output_dir, save_name))
            plt.close()

    print(f"✅ Done! {count} misclassified images saved.")

if __name__ == "__main__":
    save_misclassified()