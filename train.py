import os
import pickle
import tensorflow as tf
import keras
from keras import layers, models
from keras.applications import MobileNetV2

# --- MANDATORY MEMORY FIXES ---
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# --- ROBUST PATH SETUP ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(BASE_DIR, 'data', 'classification', 'training'))

# --- CONFIGURATION ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 16 

if not os.path.exists(DATA_DIR):
    print(f"❌ ERROR: Path not found! {DATA_DIR}")
else:
    # 1. LOAD DATASET
    train_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="training", seed=123,
        image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='categorical'
    )

    val_ds = keras.utils.image_dataset_from_directory(
        DATA_DIR, validation_split=0.2, subset="validation", seed=123,
        image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='categorical'
    )

    # 2. BUILD MODEL (Phase 1: Frozen Base)
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False 

    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        layers.Lambda(lambda x: keras.applications.mobilenet_v2.preprocess_input(x)),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3), # Increased slightly to prevent overfitting
        layers.Dense(4, activation='softmax') 
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # 3. PHASE 1: INITIAL TRAINING (10 Epochs)
    print("\n--- Starting Phase 1: Training Top Layers (Frozen Base) ---")
    history1 = model.fit(train_ds, validation_data=val_ds, epochs=10)

    # 4. PHASE 2: FINE-TUNING (Unfreezing for 95% target)
    print("\n--- Starting Phase 2: Fine-Tuning (Unfreezing last 20 layers) ---")
    base_model.trainable = True
    for layer in base_model.layers[:-20]: # Keep everything frozen except last 20
        layer.trainable = False

    # RE-COMPILE with microscopic learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), 
        loss='categorical_crossentropy', 
        metrics=['accuracy']
    )

    history2 = model.fit(train_ds, validation_data=val_ds, epochs=10)

    # 5. SAVE EVERYTHING
    SAVE_DIR = os.path.join(BASE_DIR, 'models')
    os.makedirs(SAVE_DIR, exist_ok=True)
    model.save(os.path.join(SAVE_DIR, 'brain_tumor_model.keras'))
    
    # Merge histories for plotting
    full_history = {}
    for key in history1.history.keys():
        full_history[key] = history1.history[key] + history2.history[key]

    REPORT_DIR = os.path.join(BASE_DIR, 'reports')
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(REPORT_DIR, 'training_history.pkl'), 'wb') as f:
        pickle.dump(full_history, f)
        
    print(f"\n✅ Success! Phase 2 Complete. Final accuracy should be significantly higher.")