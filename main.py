"""
ML Project Pipeline Entry Point
===============================
This script serves as the orchestrator for the entire Machine Learning pipeline.
It connects the modular components (Ingestion, Preprocessing, Training, Evaluation, Prediction)
in a linear sequence to demonstrate the end-to-end workflow.

Workflow:
1. Data Ingestion: Load raw data (or generate it) and split into training/testing sets.
2. Data Preprocessing: Clean, scale, and transform features; handle class imbalance.
3. Model Training: Train multiple models (Logistic Regression, RF, XGBoost, SVC) using GridSearch.
4. Model Evaluation: Assess the best model's performance on unseen test data.
5. Prediction: Demonstrate how to use the trained system for a single inference.
"""

from src.data_ingestion import DataIngestion
from src.data_preprocessing import DataPreprocessor
from src.model_training import ModelTrainer
from src.model_evaluation import ModelEvaluator
from src.prediction import Predictor
import pandas as pd
import os

def main():
    print("====================== Starting ML Pipeline ======================")
    
    # ------------------------------------------------------------------------
    # Step 1: Data Ingestion
    # ------------------------------------------------------------------------
    # Responsibility: Sourcing data and creating a stable content for training.
    # We split data securely here to prevent 'data leakage' into the test set.
    print("\n[Step 1] Data Ingestion")
    ingestion = DataIngestion()
    df = ingestion.load_data()
    train_path, test_path = ingestion.split_data(df)
    
    # Reloading the saved CSVs ensures we are using exactly what was stored on disk.
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Separating Features (X) and Target (y)
    # Target is what we want to predict. Features are the input attributes.
    X_train = train_df.drop(columns=['target'])
    y_train = train_df['target']
    X_test = test_df.drop(columns=['target'])
    y_test = test_df['target']
    
    # ------------------------------------------------------------------------
    # Step 2: Data Preprocessing
    # ------------------------------------------------------------------------
    # Responsibility: Transforming raw data into a format suitable for algorithms.
    # This includes handling missing values, scaling numbers, and fixing imbalances.
    print("\n[Step 2] Data Preprocessing")
    preprocessor = DataPreprocessor()
    
    # fit_transform() is used on TRAINING data to learn the stats (mean, std) and apply them.
    X_train_res, y_train_res = preprocessor.fit_transform(X_train, y_train)
    
    # transform() is used on TEST data to apply the *already learned* stats.
    # We NEVER fit on test data to avoid bias.
    X_test_processed = preprocessor.transform(X_test)
    
    # ------------------------------------------------------------------------
    # Step 3: Model Training
    # ------------------------------------------------------------------------
    # Responsibility: Finding the best mathematical relationship between X and y.
    # We try multiple algorithms and settings (hyperparameters) to find the winner.
    print("\n[Step 3] Model Training")
    trainer = ModelTrainer()
    best_model = trainer.train(X_train_res, y_train_res)
    
    # ------------------------------------------------------------------------
    # Step 4: Model Evaluation
    # ------------------------------------------------------------------------
    # Responsibility: Unbiased assessment of how the model performs on new data.
    # We use metrics like Accuracy and F1-Score to judge quality.
    print("\n[Step 4] Model Evaluation")
    evaluator = ModelEvaluator()
    # We pass Training Data (X_train_res, y_train_res) to check for Overfitting/Generalization Gap
    evaluator.evaluate(best_model, X_test_processed, y_test, X_train_res, y_train_res)
    
    # ------------------------------------------------------------------------
    # Step 5: Prediction (Demo)
    # ------------------------------------------------------------------------
    # Responsibility: Using the artifacts (model + preprocessor) for real-world tasks.
    print("\n[Step 5] Prediction Demo")
    predictor = Predictor()
    
    # Simulate receiving a fresh data point (taking the first row of test set)
    sample_data = X_test.iloc[0].to_dict()
    print(f"Input Data: {sample_data}")
    
    prediction = predictor.predict(sample_data)
    print(f"Prediction: {prediction[0]}")
    
    print("\n====================== Pipeline Completed ======================")

if __name__ == "__main__":
    main()
