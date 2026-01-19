import joblib
import os
import pandas as pd

class Predictor:
    def __init__(self, model_path="models/best_model.joblib", preprocessor_path="models/preprocessor.joblib"):
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.model = None
        self.preprocessor = None
        self.load_artifacts()

    def load_artifacts(self):
        """
        Loads the trained model and preprocessor from disk.
        
        Why Load?
        - We don't want to retrain the model every time we need a prediction.
        - We must use the SAME preprocessor fitted during training to ensure data consistency.
        """
        if os.path.exists(self.model_path) and os.path.exists(self.preprocessor_path):
            self.model = joblib.load(self.model_path)
            self.preprocessor = joblib.load(self.preprocessor_path)
        else:
            raise FileNotFoundError("Model or preprocessor not found. Please train the model first.")

    def predict(self, data):
        """
        Runs the full inference pipeline on new data.
        
        Steps:
        1. Preprocess: Transform raw input using the loaded preprocessor.
        2. Predict: Pass processed data to the model to get the class label.
        
        :param data: Input data (dict or DataFrame).
        :return: Prediction result.
        """
        if isinstance(data, dict):
            # Convert single dictionary to a DataFrame (1 row)
            data = pd.DataFrame([data])
        
        print("Preprocessing input data...")
        data_processed = self.preprocessor.transform(data)
        
        print("Making predictions...")
        prediction = self.model.predict(data_processed)
        return prediction

if __name__ == "__main__":
    # Test usually requires trained models, so this might fail if run standalone before training
    # Fake run for logic check
    pass
