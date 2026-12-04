import os
import numpy as np
import tensorflow as tf
import keras
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# --- PATH SETUP ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.normpath(os.path.join(BASE_DIR, 'models', 'brain_tumor_model.keras'))
# Using the TESTING folder for the final confusion matrix
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, 'data', 'classification', 'testing'))
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

def evaluate():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        return

    print("📂 Loading model and performing 'Layer Surgery'...")
    full_model = keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False)

    # --- 1. MODEL SURGERY (To avoid Lambda NameError) ---
    try:
        # This name must match the internal MobileNet layer name
        base_layer = full_model.get_layer('mobilenetv2_1.00_224') 
        new_input = keras.layers.Input(shape=(224, 224, 3))
        x = base_layer(new_input)
        
        # Re-attach subsequent layers
        start_index = full_model.layers.index(base_layer) + 1
        for i in range(start_index, len(full_model.layers)):
            x = full_model.layers[i](x)
            
        model = keras.Model(inputs=new_input, outputs=x)
        print("✅ Surgery successful! Broken layer bypassed.")
    except Exception as e:
        print(f"⚠️ Surgery failed ({e}), using full model (preprocess manually).")
        model = full_model

    # --- 2. LOAD TEST DATA ---
    # Keras loads folders in ALPHABETICAL order
    print(f"📂 Loading data from {DATA_DIR}...")
    test_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR,
        image_size=(224, 224),
        batch_size=32,
        label_mode='categorical',
        shuffle=False # DO NOT SHUFFLE for Confusion Matrix
    )

    # --- 3. PREDICTION LOOP ---
    print("🧠 AI is calculating predictions...")
    all_preds = []
    all_labels = []

    for images, labels in test_ds:
        # Manual Preprocessing (matches training)
        processed_imgs = keras.applications.mobilenet_v2.preprocess_input(images.numpy())
        
        preds = model.predict_on_batch(processed_imgs)
        
        all_preds.extend(np.argmax(preds, axis=1))
        all_labels.extend(np.argmax(labels.numpy(), axis=1))

    # --- 4. GENERATE METRICS ---
    # Order: Glioma, Meningioma, No Tumor, Pituitary
    labels_names = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
    cm = confusion_matrix(all_labels, all_preds)
    
    # Calculate percentages for the heatmap
    cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # --- 5. PLOTTING ---
    plt.figure(figsize=(12, 9))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels_names, yticklabels=labels_names,
                cbar=False)
    
    plt.title("Brain Tumor Classification: Confusion Matrix", fontsize=16)
    plt.xlabel("Predicted Diagnosis", fontsize=12)
    plt.ylabel("Actual Diagnosis", fontsize=12)
    
    if not os.path.exists(REPORTS_DIR): os.makedirs(REPORTS_DIR)
    plt.savefig(os.path.join(REPORTS_DIR, "confusion_matrix.png"))
    
    print(f"\n✅ Success! Matrix saved to: {os.path.join(REPORTS_DIR, 'confusion_matrix.png')}")
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(all_labels, all_preds, target_names=labels_names))

if __name__ == "__main__":
    evaluate()