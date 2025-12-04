import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_data(self, data_dir):
        """Load all CSV files from data directory"""
        data = []
        labels = []
        
        for filename in os.listdir(data_dir):
            if filename.endswith('.csv'):
                gesture_name = filename.split('_')[0]
                filepath = os.path.join(data_dir, filename)
                
                df = pd.read_csv(filepath, header=None)
                data.extend(df.values)
                labels.extend([gesture_name] * len(df))
                
        return np.array(data), np.array(labels)
    
    def preprocess_data(self, data, labels):
        """Preprocess the loaded data"""
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Scale features
        scaled_data = self.scaler.fit_transform(data)
        
        # Reshape for LSTM/CNN
        scaled_data = scaled_data.reshape(scaled_data.shape[0], scaled_data.shape[1], 1)
        
        return scaled_data, encoded_labels
    
    def split_data(self, X, y, test_size=0.2, val_size=0.2):
        """Split data into train, validation, and test sets"""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=42, stratify=y_train
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
