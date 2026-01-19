# Modular ML Project Pipeline

A complete, modular Machine Learning project structure demonstrating best practices in MLOps, from Data Ingestion to Prediction.

## 🚀 Overview
This project simulates an end-to-end ML lifecycle for a binary classification problem. It is designed to be **modular**, ensuring that each step (Data Loading, Preprocessing, Training, Evaluation) is handled by a dedicated component.

### Key Features
- **Modular Codebase**: Clean separation of concerns in `src/`.
- **Pipeline Orchestration**: `main.py` connects all components.
- **Robust Preprocessing**: Handles missing values, scaling, and class imbalance (SMOTE).
- **Hyperparameter Tuning**: Automates model selection via GridSearchCV.
- **Educational References**: Extensive in-code documentation explaining "Why" and "How".

## 📂 Project Structure
```
ml_project/
├── data/                   # Generated Training and Test CSVs
├── models/                 # Saved Models (.joblib)
├── src/                    # Source Code Modules
│   ├── data_ingestion.py   # synthetic data generation & splitting
│   ├── data_preprocessing.py # pipelines, scaling, SMOTE
│   ├── model_training.py   # GridSearch for LR, RF, XGB, SVC
│   ├── model_evaluation.py # Accuracy, F1, Overfitting checks
│   ├── prediction.py       # Inference pipeline
├── main.py                 # Entry point script
├── requirements.txt        # Python dependencies
├── steps.txt               # Workflow content guide
└── README.md               # Project documentation
```

## 🛠️ Installation

1. **Clone the repository** (or download the files).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## ▶️ Usage

Run the complete pipeline with a single command:
```bash
python main.py
```

### What Happens?
1. **Ingestion**: Generates synthetic data and splits it into `data/train.csv` and `data/test.csv`.
2. **Preprocessing**: Learns transformations on `train` and applies them to `test`.
3. **Training**: Compares Logistic Regression, Random Forest, XGBoost, and SVC to find the best model.
4. **Evaluation**: Prints accuracy metrics and checks for **Overfitting** (Train vs Test gap).
5. **Prediction**: Shows a demo prediction on a sample data point.

## 📊 Model Performance
The system evaluates models based on:
- **Accuracy**: General correctness.
- **F1-Score**: Balance between Precision and Recall (crucial for imbalanced data).
- **Generalization Gap**: Difference between Training and Test accuracy to detect overfitting.

---
*Created for educational purposes to demonstrate Modular ML Architecture.*
