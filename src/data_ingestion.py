import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

class DataIngestion:
    def __init__(self, data_path: str = None, save_path: str = "data"):
        """
        Initializes the DataIngestion class.
        :param data_path: Path to the CSV file (optional). If None, generates synthetic data.
        :param save_path: Directory to save the processed data.
        """
        self.data_path = data_path
        self.save_path = save_path
        os.makedirs(self.save_path, exist_ok=True)

    def load_data(self):
        """
        Loads data from a CSV file or generates a synthetic dataset if no file is provided.
        
        Synthetic Data Explained:
        - make_classification: Creates a random dataset suitable for classification problems.
        - n_informative: Number of features that actually predict the target.
        - n_redundant: Features that are just linear combinations of others (noise/complexity).
        - weights=[0.7, 0.3]: Creates a class imbalance (70% class 0, 30% class 1).
        
        :return: pandas DataFrame containing features and target.
        """
        if self.data_path and os.path.exists(self.data_path):
            print(f"Loading data from {self.data_path}...")
            df = pd.read_csv(self.data_path)
        else:
            print("No data path provided or file not found. Generating synthetic classification data...")
            # Generating a dataset to simulate a real-world scenario (Imbalance + Redundancy)
            X, y = make_classification(
                n_samples=1000, 
                n_features=20, 
                n_informative=2, 
                n_redundant=10, 
                n_classes=2, 
                weights=[0.7, 0.3], # Simulate 70/30 Class Imbalance
                random_state=42
            )
            df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
            df['target'] = y
            
            # Artificially introducing missing values (NaN) to test our Imputer later
            print("Injecting artificial missing values for demonstration...")
            mask = np.random.choice([True, False], size=df.shape, p=[0.05, 0.95])
            df = df.mask(mask)
            # Ensure target has no missing values (Ground Truth must be known)
            df['target'] = y 
            
            print("Synthetic data generated.")

        return df

    def split_data(self, df, test_size=0.2, random_state=42):
        """
        Splits data into Training and Testing sets.
        
        Why Split?
        - Train Set: Used to teach the model patterns.
        - Test Set: Kept hidden (hold-out) to evaluate how well the model generalizes.
        
        :param df: The full dataframe.
        :param test_size: Proportion of data to keep for testing (0.2 = 20%).
        """
        print("Splitting data into train and test sets...")
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)
        
        train_path = os.path.join(self.save_path, "train.csv")
        test_path = os.path.join(self.save_path, "test.csv")
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        print(f"Train data saved to {train_path}")
        print(f"Test data saved to {test_path}")
        
        return train_path, test_path

if __name__ == "__main__":
    ingestion = DataIngestion()
    df = ingestion.load_data()
    ingestion.split_data(df)
