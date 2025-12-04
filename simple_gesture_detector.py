import cv2
import mediapipe as mp
import numpy as np
import pickle
from collections import deque
import yaml

class SimpleGestureDetector:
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
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.label_encoder = model_data['label_encoder']
        
        self.landmark_sequence = deque(maxlen=10)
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
        if len(self.landmark_sequence) < 5:
            return None, 0.0
        
        # Use the most recent landmarks
        recent_landmarks = self.landmark_sequence[-1]
        
        # Scale the features
        scaled_landmarks = self.scaler.transform([recent_landmarks])
        
        # Predict
        prediction = self.model.predict(scaled_landmarks)[0]
        probabilities = self.model.predict_proba(scaled_landmarks)[0]
        confidence = np.max(probabilities)
        
        if confidence < self.config['gesture']['confidence_threshold']:
            return None, confidence
        
        gesture_name = self.label_encoder.inverse_transform([prediction])[0]
        return gesture_name, confidence
    
    def process_frame(self, frame):
        """Process a single frame for gesture detection"""
        landmarks, annotated_frame = self.extract_landmarks(frame)
        
        if len(landmarks) == 63:  # 21 landmarks * 3 coordinates
            self.landmark_sequence.append(landmarks)
            
            self.prediction_count += 1
            if self.prediction_count >= 5:
                gesture, confidence = self.predict_gesture()
                self.prediction_count = 0
                
                if gesture:
                    cv2.putText(annotated_frame, f"Gesture: {gesture} ({confidence:.2f})", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    return annotated_frame, gesture, confidence
        
        return annotated_frame, None, 0.0
