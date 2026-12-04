# 🧠 Brain Tumor Detection and Classification Using Deep Learning

## 📌 Project Overview

This project focuses on detecting and classifying brain tumors from MRI (Magnetic Resonance Imaging) images using Deep Learning.

The system uses the MobileNetV2 Convolutional Neural Network (CNN) architecture to classify MRI images into four categories: Glioma, Meningioma, No Tumor, and Pituitary.

The project also includes model evaluation, prediction visualization, error analysis and an interactive Gradio-based application.

## 🎯 Project Objectives

- Develop a deep learning-based MRI image classification system.
- Classify brain MRI images into four categories.
- Evaluate model performance using classification metrics.
- Visualize training performance and prediction results.
- Analyze incorrectly classified images.
- Build an interactive interface for image prediction.

## 🧠 Classification Categories

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- OpenCV
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Gradio

## ⚙️ Project Workflow

1. Dataset preparation
2. Image resizing and preprocessing
3. MobileNetV2 model development
4. Model training and fine-tuning
5. Model evaluation
6. Confusion matrix generation
7. Error analysis
8. Prediction visualization
9. Interactive application development

## 📂 Project Structure

- `app.py` – Gradio-based image prediction application.
- `train.py` – Model training and fine-tuning.
- `evaluate.py` – Model evaluation and confusion matrix.
- `error_analysis.py` – Analysis of misclassified images.
- `generate_pie_chart.py` – Dataset distribution visualization.
- `plot_metrics.py` – Training and validation metrics.
- `save_errors.py` – Saving misclassified images.
- `side_by_side_comparison.py` – Training and testing performance comparison.
- `visualize_results.py` – Actual versus predicted image visualization.
- `models/` – Trained model files.
- `data/` – Dataset directory.
- `reports/` – Generated evaluation reports.
- `screenshots/` – Project output screenshots.

## 🚀 Installation and Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Brain-Tumor-Detection-Classification.git
```

Navigate to the project folder:

```bash
cd Brain-Tumor-Detection-Classification
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset in the expected directory structure and provide the trained model in the models directory.

## ▶️ Running the Project

To train the model:

```bash
python train.py
```

To evaluate the model:

```bash
python evaluate.py
```

To launch the interactive application:

```bash
python app.py
```

Additional scripts are provided for visualizations and error analysis.

## 📊 Model Evaluation

The project includes:

- Accuracy and loss visualization
- Confusion matrix
- Classification report
- Misclassification analysis
- Training versus testing comparison

Actual evaluation results should be added after running the final model on the test dataset.

## 🌱 Future Enhancements

- Improve model generalization.
- Enhance prediction visualization.
- Explore Grad-CAM for model explainability.
- Improve the user interface.
- Evaluate performance on additional MRI datasets.

## ⚠️ Disclaimer

This project is developed for academic and educational purposes only. It is not a clinically validated medical diagnostic system and must not be used for actual medical decisions.

## 👩‍💻 Author

**Kandala Kusuma Geethanjali**

BCA | Artificial Intelligence | Deep Learning

LinkedIn: [Connect with me](https://www.linkedin.com/in/kandala-kusuma-geethanjali-8633b7408)