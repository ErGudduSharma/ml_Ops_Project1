from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import pandas as pd

class ModelEvaluator:
    def __init__(self):
        pass

    def evaluate(self, model, X_test, y_test, X_train=None, y_train=None):
        """
        Calculates and prints performance metrics for the model.
        Also checks for overfitting if training data is provided.
        
        Metrics Explained:
        - Accuracy: Overall correctness (TP + TN) / Total. Good for balanced data.
        - Precision: "Of all predicted positives, how many are actually positive?" (Low False Positives)
        - Recall (Sensitivity): "Of all actual positives, how many did we catch?" (Low False Negatives)
        - F1 Score: The harmonic mean of Precision and Recall. Best single metric for imbalanced data.
        - ROC AUC: Area Under the Receiver Operating Characteristic Curve. 
          Measures ability to distinguish between classes (1.0 = perfect, 0.5 = random).
          
        :param model: Trained model object.
        :param X_test: Test features.
        :param y_test: Ground truth labels.
        :param X_train: (Optional) Training features to check overfitting.
        :param y_train: (Optional) Training labels.
        """
        print("\nEvaluating Best Model...")
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Overfitting Check
        if X_train is not None and y_train is not None:
             train_pred = model.predict(X_train)
             train_acc = accuracy_score(y_train, train_pred)
             print(f"Training Accuracy: {train_acc:.4f}")
             print(f"Test Accuracy:     {acc:.4f}")
             print(f"Generalization Gap: {train_acc - acc:.4f}")
             
             if train_acc - acc > 0.10:
                 print("WARNING: High risk of Overfitting (Gap > 10%)")
             elif train_acc - acc > 0.05:
                 print("NOTE: Mild Overfitting (Gap > 5%)")
             else:
                 print("Result: Good Generalization (Gap < 5%)")
        else:
            print(f"Accuracy: {acc:.4f}")

        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        if y_prob is not None and len(set(y_test)) == 2: # ROC only for binary for now
            roc = roc_auc_score(y_test, y_prob)
            print(f"ROC AUC: {roc:.4f}")
        
        print("\nConfusion Matrix:")
        # Shows:
        # [[True Neg, False Pos],
        #  [False Neg, True Pos]]
        print(confusion_matrix(y_test, y_pred))
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1
        }
