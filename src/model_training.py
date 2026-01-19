import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

class ModelTrainer:
    def __init__(self, save_dir="models"):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.best_model = None
        self.best_score = 0
        self.best_model_name = ""

    def get_models_and_params(self):
        """
        Defines the candidate models and their hyperparameter search spaces.
        
        Models Selected:
        - Logistic Regression: Simple linear baseline, easy to interpret.
        - Random Forest: Ensemble method (bagging), robust to overfitting, handles non-linearities.
        - XGBoost: Gradient Boosting, state-of-the-art for tabular data.
        - SVC (Support Vector Classifier): Effective in high-dimensional spaces.
        
        Updated for Regularization:
        - Stricter constraints added (lower C, max_depth, node size limits) to mitigate overfitting.
        
        :return: Dictionary of models and params.
        """
        models = {
            "LogisticRegression": {
                "model": LogisticRegression(solver='saga', max_iter=5000),
                # Using default penalty (L2).
                # Regularization: Small 'C' = Stronger Regularization.
                "params": {
                    "C": [0.001, 0.01, 0.1, 1, 10]
                }
            },
            "RandomForest": {
                "model": RandomForestClassifier(),
                "params": {
                    "n_estimators": [50, 100], 
                    "max_depth": [5, 10], # Removed None to prevent infinite growth
                    "min_samples_split": [5, 10], # Require more samples to split
                    "min_samples_leaf": [2, 4]    # Require more samples in leaves
                }
            },
            "XGBoost": {
                "model": XGBClassifier(eval_metric='logloss'), 
                "params": {
                    "learning_rate": [0.01, 0.05, 0.1],
                    "n_estimators": [50, 100],
                    "max_depth": [3, 5],
                    # Regularization to prevent overfitting
                    "reg_alpha": [0, 0.1, 0.5], # L1 regularization
                    "reg_lambda": [1, 1.5, 2],  # L2 regularization
                    "subsample": [0.8],         # Train on 80% of data per tree
                    "colsample_bytree": [0.8]   # Train on 80% of features per tree
                }
            },
            "SVC": {
                "model": SVC(probability=True), 
                "params": {
                    "C": [0.1, 0.5, 1], # Reduced upper limit to avoid narrow margins (overfitting)
                    "kernel": ["linear", "rbf"] 
                }
            }
        }
        return models

    def train(self, X_train, y_train):
        """
        Trains models using GridSearchCV to find the best hyperparameters.
        
        GridSearchCV Explained:
        - Systematically works through multiple combinations of parameter tunes.
        - Cross-Validation (cv=5): INCREASED from 3 to 5. 
          Splits data into 5 parts, training on 4 and validating on 1.
          This provides a much more robust estimate of model performance.
          
        :param X_train: Training features.
        :param y_train: Training labels.
        :return: The best performing trained model object.
        """
        models = self.get_models_and_params()
        
        print("\nStarting Model Training and Hyperparameter Tuning...")
        
        for name, config in models.items():
            print(f"Training {name}...")
            model = config["model"]
            params = config["params"]
            
            # n_jobs=-1 uses all available CPU cores
            # cv=5 for robust evaluation
            grid = GridSearchCV(model, params, cv=5, n_jobs=-1, scoring='accuracy', verbose=1)
            grid.fit(X_train, y_train)
            
            print(f"Best params for {name}: {grid.best_params_}")
            print(f"Best score for {name}: {grid.best_score_:.4f}")
            
            if grid.best_score_ > self.best_score:
                self.best_score = grid.best_score_
                self.best_model = grid.best_estimator_
                self.best_model_name = name
                
        print(f"\nTraining Completed.")
        print(f"Best Model: {self.best_model_name} with Accuracy: {self.best_score:.4f}")
        
        self.save_model()
        return self.best_model

    def save_model(self):
        if self.best_model:
            path = os.path.join(self.save_dir, "best_model.joblib")
            joblib.dump(self.best_model, path)
            print(f"Best model saved to {path}")
        else:
            print("No model trained yet.")

if __name__ == "__main__":
    # Mock data for testing
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=100, random_state=42)
    trainer = ModelTrainer()
    trainer.train(X, y)
