import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import numpy as np
import yaml
import os

class GestureModel:
    def __init__(self, config_path="../config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.build_model()
    
    def build_model(self):
        """Build LSTM model for gesture recognition"""
        model_config = self.config['model']
        
        self.model = Sequential([
            Conv1D(64, 3, activation='relu', input_shape=tuple(model_config['input_shape'])),
            MaxPooling1D(2),
            Conv1D(128, 3, activation='relu'),
            MaxPooling1D(2),
            LSTM(128, return_sequences=True),
            Dropout(0.3),
            LSTM(64),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(model_config['num_classes'], activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(self.model.summary())
    
    def train(self, X_train, X_val, y_train, y_val):
        """Train the model"""
        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ModelCheckpoint('../models/best_gesture_model.h5', save_best_only=True)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config['model']['epochs'],
            batch_size=self.config['model']['batch_size'],
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def save_model(self, filepath):
        """Save the trained model"""
        self.model.save(filepath)
    
    def load_model(self, filepath):
        """Load a pre-trained model"""
        self.model = tf.keras.models.load_model(filepath)

if __name__ == "__main__":
    import sys
    sys.path.append('..')
    from src.preprocessor import DataPreprocessor
    
    # Create models directory
    os.makedirs('../models', exist_ok=True)
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    data, labels = preprocessor.load_data("../data/raw")
    
    if len(data) == 0:
        print("No data found! Please run data collection first.")
        exit(1)
        
    X, y = preprocessor.preprocess_data(data, labels)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    
    # Train model
    gesture_model = GestureModel()
    history = gesture_model.train(X_train, X_val, y_train, y_val)
    
    # Evaluate model
    test_loss, test_accuracy = gesture_model.model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Save model
    gesture_model.save_model("../models/gesture_recognition_model.h5")
    print("Model saved successfully!")
