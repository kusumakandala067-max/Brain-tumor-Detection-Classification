import matplotlib.pyplot as plt
import numpy as np
import os
import tensorflow as tf
import keras
import builtins

# --- THE FIX FOR THE LAMBDA ERROR ---
builtins.keras = keras

model_path = 'models/brain_tumor_model.keras'
train_path = os.path.join('data', 'classification', 'training')
test_path = os.path.join('data', 'classification', 'testing') 

# Load and repair model
model = tf.keras.models.load_model(model_path, custom_objects={'keras': keras}, safe_mode=False)
for layer in model.layers:
    if isinstance(layer, tf.keras.layers.Lambda):
        layer.function.__globals__['keras'] = keras

def get_accuracy_stats(directory):
    if not os.path.exists(directory):
        return None, None
    
    datagen = tf.keras.preprocessing.image.ImageDataGenerator()
    data_loader = datagen.flow_from_directory(
        directory,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )
    
    predictions = model.predict(data_loader, verbose=0)
    pred_labels = np.argmax(predictions, axis=1)
    true_labels = data_loader.classes
    
    correct = np.sum(pred_labels == true_labels)
    incorrect = data_loader.samples - correct
    return correct, incorrect, data_loader.samples

def plot_comparison():
    print("🧠 Auditing Training Data...")
    train_c, train_i, train_total = get_accuracy_stats(train_path)
    
    print("🧪 Auditing Testing Data (Unseen Images)...")
    test_c, test_i, test_total = get_accuracy_stats(test_path)

    if test_c is None:
        print("❌ Error: Testing folder not found!")
        return

    # Create Side-by-Side Plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9))
    
    # Custom function to show both % and raw numbers on slices
    def make_autopct(values):
        def my_autopct(pct):
            total = sum(values)
            val = int(round(pct*total/100.0))
            return '{p:.1f}%\n({v:d} images)'.format(p=pct, v=val)
        return my_autopct

    # Training Pie
    ax1.pie([train_c, train_i], 
            labels=['Correct', 'Incorrect'], 
            autopct=make_autopct([train_c, train_i]), 
            colors=['#2ca02c', '#d62728'], 
            startangle=140, 
            explode=(0.1, 0),
            shadow=True)
    ax1.set_title(f"Training Performance\nTotal: {train_total} Images", fontsize=15, fontweight='bold')

    # Testing Pie
    ax2.pie([test_c, test_i], 
            labels=['Correct', 'Incorrect'], 
            autopct=make_autopct([test_c, test_i]), 
            colors=['#2ca02c', '#d62728'], 
            startangle=140, 
            explode=(0.1, 0),
            shadow=True)
    ax2.set_title(f"Testing Performance (Unseen)\nTotal: {test_total} Images", fontsize=15, fontweight='bold')

    plt.suptitle("Brain Tumor Model: Training vs Testing Comparison", fontsize=22, y=1.05)
    
    os.makedirs('reports', exist_ok=True)
    plt.savefig('reports/detailed_comparison_report.png', bbox_inches='tight')
    print(f"🚀 Success! Detailed chart saved with image counts.")
    plt.show()

if __name__ == "__main__":
    plot_comparison()