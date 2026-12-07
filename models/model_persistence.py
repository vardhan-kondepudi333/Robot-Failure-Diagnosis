import os
import json
import joblib

class ModelPersistence:
    def __init__(self, base_dir='models/saved'):
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)
        
    def save_model(self, model, model_name, dataset_name, feature_set_name, scaler, feature_names, class_labels, metrics):
        """
        Saves a trained model with its associated scaler and metadata.
        """
        filename = f"{dataset_name.lower()}_{feature_set_name.lower()}_{model_name.lower()}"
        model_path = os.path.join(self.base_dir, f"{filename}.joblib")
        meta_path = os.path.join(self.base_dir, f"{filename}_metadata.json")
        
        payload = {
            'model': model,
            'scaler': scaler,
            'feature_names': feature_names,
            'class_labels': class_labels
        }
        joblib.dump(payload, model_path)
        
        meta = {
            'model_name': model_name,
            'dataset_name': dataset_name,
            'feature_set_name': feature_set_name,
            'feature_count': len(feature_names),
            'classes': list(class_labels),
            'metrics': metrics,
            'file_path': model_path
        }
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
            
        return model_path, meta_path
        
    def load_model(self, model_path):
        """
        Loads a saved model bundle.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        payload = joblib.load(model_path)
        return payload
