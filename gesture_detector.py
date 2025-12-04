import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from collections import deque
import yaml

class GestureDetector:
    def __init__(self, model_path, config_path="config/config.yaml"):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load trained model
        self.model = tf.keras.models.load_model(model_path)
        
        # Load gesture mappings
        with open("config/gestures_mapping.yaml", 'r') as f:
            self.gesture_mapping = yaml.safe_load(f)
        
        self.landmark_sequence = deque(maxlen=self.config['gesture']['sequence_length'])
        self.prediction_count = 0
        
    def extract_landmarks(self, frame):
        """Extract hand landmarks from frame"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        
        landmarks = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract all 21 landmarks (x, y, z coordinates)
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])
                
                # Draw landmarks on frame
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
        
        return np.array(landmarks), frame
    
    def predict_gesture(self):
        """Predict gesture from landmark sequence"""
        if len(self.landmark_sequence) < self.config['gesture']['sequence_length']:
            return None, 0.0
        
        sequence_array = np.array(self.landmark_sequence)
        sequence_array = sequence_array.reshape(1, sequence_array.shape[0], sequence_array.shape[1])
        
        predictions = self.model.predict(sequence_array, verbose=0)
        confidence = np.max(predictions)
        predicted_class = np.argmax(predictions)
        
        if confidence < self.config['gesture']['confidence_threshold']:
            return None, confidence
        
        gesture_name = self.gesture_mapping['gestures'][str(predicted_class)]
        return gesture_name, confidence
    
    def process_frame(self, frame):
        """Process a single frame for gesture detection"""
        landmarks, annotated_frame = self.extract_landmarks(frame)
        
        if len(landmarks) == 63:  # 21 landmarks * 3 coordinates
            self.landmark_sequence.append(landmarks)
            
            self.prediction_count += 1
            if self.prediction_count >= self.config['gesture']['prediction_interval']:
                gesture, confidence = self.predict_gesture()
                self.prediction_count = 0
                
                if gesture:
                    cv2.putText(annotated_frame, f"Gesture: {gesture} ({confidence:.2f})", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    return annotated_frame, gesture, confidence
        
        return annotated_frame, None, 0.0
