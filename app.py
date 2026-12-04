import os
import gradio as gr
import cv2
import numpy as np
import tensorflow as tf
import keras

# --- 1. MODEL LOADING ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'brain_tumor_model.keras')

def load_clean_model():
    base_model = keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=None)
    inputs = keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(4, activation='softmax')(x)
    clean_model = keras.Model(inputs, outputs)
    try:
        clean_model.load_weights(MODEL_PATH)
    except: pass
    return clean_model

model = load_clean_model()
LABELS = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# --- 2. CLINICAL INSIGHTS ---
CLINICAL_DATA = {
    "Glioma": "⚠️ MALIGNANT: Aggressive tumor of glial cells. Requires urgent intervention.",
    "Meningioma": "ℹ️ BENIGN: Slow-growing tumor on brain membranes. Usually non-cancerous.",
    "No Tumor": "✅ HEALTHY: No abnormal mass detected in this MRI slice.",
    "Pituitary": "ℹ️ BENIGN: Tumor on the pituitary gland. Can affect hormones and vision."
}

# --- 3. OVERLAY LOGIC ---
def predict_and_segment(img):
    if img is None: return None, {}, "0.00 mm²", "Please upload a scan.", "N/A"

    # AI Classification
    img_resized = cv2.resize(img, (224, 224))
    img_array = np.expand_dims(img_resized, axis=0).astype('float32')
    processed = keras.applications.mobilenet_v2.preprocess_input(img_array)
    preds = model.predict(processed, verbose=0)[0]
    
    max_idx = np.argmax(preds)
    current_diagnosis = LABELS[max_idx]
    confidences = {LABELS[i]: float(preds[i]) for i in range(len(LABELS))}
    insight_text = CLINICAL_DATA.get(current_diagnosis, "")

    # Create the output using the ORIGINAL IMAGE as the base
    # We work on a copy so we don't modify the input variable
    output_overlay = img.copy() 
    area_mm2 = "0.00 mm²"

    if current_diagnosis != "No Tumor":
        # Process the image to find the tumor mask
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        # Identify bright tumor pixels (Threshold 165)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        _, tumor_mask = cv2.threshold(blur, 165, 255, cv2.THRESH_BINARY)
        
        # Identify the brain boundaries to keep highlight inside the head
        _, brain_mask = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
        tumor_mask = cv2.bitwise_and(tumor_mask, brain_mask)

        # Apply Royal Blue highlight (RGB: 65, 105, 225) directly on the copy
        # Note: Gradio uses RGB, so we color it accordingly
        output_overlay[tumor_mask > 0] = [65, 105, 225] 
        
        # Calculate Area
        contours, _ = cv2.findContours(tumor_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area_val = sum(cv2.contourArea(c) for c in contours) * 0.15
        area_mm2 = f"{area_val:.2f} mm²"

    return output_overlay, confidences, area_mm2, insight_text, f"Detected: {current_diagnosis}"

# --- 4. INTERFACE ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.HTML("<h1 style='text-align: center;'>🧠 NeuralPath AI: Clinical Diagnostic Suite</h1>")
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(label="Input Patient MRI")
            btn = gr.Button("ANALYZE SCAN", variant="primary")
            
        with gr.Column():
            out_diag = gr.Textbox(label="System Diagnosis")
            out_insight = gr.Textbox(label="Clinical Insight & Status")
            out_area = gr.Textbox(label="Estimated Tumor Size (mm²)")
            out_img = gr.Image(label="Overlay View: Royal Blue Tumor Highlight")
            out_label = gr.Label(label="Model Confidence")
    
    btn.click(predict_and_segment, input_img, [out_img, out_label, out_area, out_insight, out_diag])

if __name__ == "__main__":
    demo.launch()