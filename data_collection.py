import cv2
import mediapipe as mp
import numpy as np
import os
import csv
from datetime import datetime

class DataCollector:
    def __init__(self, output_dir="data/raw"):
        self.output_dir = output_dir
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.create_directories()
        
    def create_directories(self):
        os.makedirs(self.output_dir, exist_ok=True)
        
    def collect_gesture_data(self, gesture_name, num_samples=100):
        """Collect hand landmark data for a specific gesture"""
        cap = cv2.VideoCapture(0)
        data = []
        count = 0
        
        print(f"Collecting data for gesture: {gesture_name}")
        print("Press 's' to start recording, 'q' to quit")
        
        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                continue
                
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    
                    data.append(landmarks)
                    count += 1
                    
                    self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
            
            cv2.putText(frame, f"Gesture: {gesture_name} - Samples: {count}/{num_samples}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Data Collection', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Save data
        filename = f"{gesture_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(data)
            
        print(f"Data saved to {filepath}")
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    collector = DataCollector()
    gestures = ["next_slide", "previous_slide", "start_presentation", "end_presentation", "volume_up", "volume_down", "mouse_control"]
    
    for gesture in gestures:
        print(f"Ready to collect {gesture}? Press any key to continue...")
        input()
        collector.collect_gesture_data(gesture, num_samples=50)
