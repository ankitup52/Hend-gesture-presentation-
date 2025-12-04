import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
import yaml

class SimpleGestureModel:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=10
        )
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_data(self, data_dir="data/raw"):
        """Load all CSV files from data directory"""
        data = []
        labels = []
        
        for filename in os.listdir(data_dir):
            if filename.endswith('.csv'):
                gesture_name = filename.split('_')[0]
                filepath = os.path.join(data_dir, filename)
                
                try:
                    df = pd.read_csv(filepath, header=None)
                    data.extend(df.values)
                    labels.extend([gesture_name] * len(df))
                    print(f"Loaded {len(df)} samples from {filename}")
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
                
        return np.array(data), np.array(labels)
    
    def train(self):
        """Train the model"""
        # Load data
        print("Loading training data...")
        data, labels = self.load_data()
        
        if len(data) == 0:
            print("❌ No training data found! Please run data collection first.")
            print("Run: python simple_data_collection.py")
            return False
        
        print(f"✅ Loaded {len(data)} samples with {len(np.unique(labels))} classes")
        print(f"📊 Classes: {np.unique(labels)}")
        
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Scale features
        scaled_data = self.scaler.fit_transform(data)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            scaled_data, encoded_labels, test_size=0.2, random_state=42, stratify=encoded_labels
        )
        
        # Train model
        print("Training model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        train_accuracy = accuracy_score(y_train, self.model.predict(X_train))
        test_accuracy = accuracy_score(y_test, self.model.predict(X_test))
        
        print(f"✅ Training Accuracy: {train_accuracy:.4f}")
        print(f"✅ Test Accuracy: {test_accuracy:.4f}")
        
        # Save model
        os.makedirs("models", exist_ok=True)
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder
        }
        
        with open("models/simple_gesture_model.pkl", 'wb') as f:
            pickle.dump(model_data, f)
        
        print("✅ Model saved as 'models/simple_gesture_model.pkl'")
        return True

if __name__ == "__main__":
    trainer = SimpleGestureModel()
    success = trainer.train()
    if success:
        print("\n🎉 Training completed successfully!")
    else:
        print("\n❌ Training failed!")
