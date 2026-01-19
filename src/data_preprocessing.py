import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from imblearn.over_sampling import SMOTE
import os

class DataPreprocessor:
    def __init__(self, save_dir="models"):
        self.save_dir = save_dir
        self.preprocessor = None
        os.makedirs(self.save_dir, exist_ok=True)
        
    def get_preprocessor_object(self, numerical_cols, categorical_cols):
        """
        Creates a ColumnTransformer to handle different types of data columns.
        
        Components:
        1. Numerical Pipeline:
           - SimpleImputer(median): Fills missing values with the median (robust to outliers).
           - StandardScaler: Scales data to have mean=0 and std=1 (crucial for algorithms like SVM/LogisticReg).
        2. Categorical Pipeline (Concept):
           - OneHotEncoder: Converts categories into binary vectors (0s and 1s).
        
        :param numerical_cols: List of column names for numerical data.
        :param categorical_cols: List of column names for categorical data.
        :return: configured ColumnTransformer object.
        """
        # Numerical Pipeline
        num_pipeline = ColumnTransformer([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ], remainder='passthrough')
        
        # In this synthetic example, we primarily focus on numerical data.
        # However, a robust system must handle both.
        
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", SimpleImputer(strategy="median"), numerical_cols),
                ("scale", StandardScaler(), numerical_cols),
                # ("cat", OneHotEncoder(), categorical_cols) # Uncomment if using categorical data
            ],
            remainder="passthrough"
        )
        
        # Advanced: Ideally, we use Pipeline objects for cleaner chaining
        # (This section is for educational reference on how a full pipeline looks)
        from sklearn.pipeline import Pipeline
        
        num_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        
        cat_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        
        # Final preprocessor combining both
        self.preprocessor = ColumnTransformer(transformers=[
            ("num", num_pipeline, numerical_cols),
            ("cat", cat_pipeline, categorical_cols)
        ])
        
        return self.preprocessor

    def fit_transform(self, X_train, y_train):
        """
        Fits the preprocessor on training data and applies SMOTE.
        
        Process:
        1. Fit & Transform: Learn means/medians from X_train and transform it.
        2. Save: Persist the preprocessor object to use later on test data/real inputs.
        3. SMOTE (Synthetic Minority Over-sampling Technique): 
           - Generates synthetic samples for the minority class to balance the dataset.
           - Crucial for imbalanced datasets (e.g., fraud detection) where one class is rare.
        
        :return: Resampled (balanced) X and y.
        """
        print("Preprocessing training data...")
        
        # Identify col types dynamically
        numerical_cols = X_train.select_dtypes(include=['float64', 'int64']).columns
        categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns
        
        print(f"Num cols: {len(numerical_cols)}, Cat cols: {len(categorical_cols)}")
        
        preprocessor = self.get_preprocessor_object(numerical_cols, categorical_cols)
        
        # 1. Transform X (Handle missing values + Scaling)
        X_train_processed = preprocessor.fit_transform(X_train)
        
        # Save preprocessor for consistency during prediction
        joblib.dump(preprocessor, os.path.join(self.save_dir, "preprocessor.joblib"))
        
        # 2. Handle Imbalance (SMOTE)
        print("Applying SMOTE to handle imbalance...")
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_processed, y_train)
        
        return X_train_resampled, y_train_resampled

    def transform(self, X_test):
        """
        Transforms test data using the ALREADY FITTED preprocessor.
        
        Important:
        - We do NOT fit on test data. We only transform.
        - We do NOT apply SMOTE to test data. Test data should reflect the real world distribution.
        """
        print("Preprocessing test data...")
        preprocessor = joblib.load(os.path.join(self.save_dir, "preprocessor.joblib"))
        X_test_processed = preprocessor.transform(X_test)
        return X_test_processed

if __name__ == "__main__":
    # Test run
    # Mock data
    df = pd.DataFrame({
        'feat1': [1, 2, np.nan, 4, 5], 
        'feat2': ['a', 'b', 'a', 'b', 'a']
    })
    target = pd.Series([0, 0, 0, 1, 1])
    
    dp = DataPreprocessor()
    X_res, y_res = dp.fit_transform(df, target)
    print("Resampled shape:", X_res.shape)
