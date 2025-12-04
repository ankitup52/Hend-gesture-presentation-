import cv2
import mediapipe as mp
import numpy as np
import os
import csv
from datetime import datetime

class SimpleDataCollector:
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
        os.makedirs(self.output_dir, exist_ok=True)
        
    def collect_all_gestures(self):
        gestures = {
            "next_slide": "👉 Point RIGHT with index finger",
            "previous_slide": "👈 Point LEFT with index finger", 
            "start_presentation": "✊ Make a FIST",
            "end_presentation": "✋ Open PALM",
            "volume_up": "👍 THUMBS UP",
            "volume_down": "👎 THUMBS DOWN",
            "mouse_control": "🤟 I LOVE YOU sign or any unique gesture"
        }
        
        for gesture_name, instruction in gestures.items():
            print(f"\n{'='*50}")
            print(f"Next Gesture: {gesture_name}")
            print(f"Instruction: {instruction}")
            print(f"{'='*50}")
            input("Get ready! Press ENTER when you're ready to start recording...")
            
            self.collect_single_gesture(gesture_name, num_samples=30)
            
        print("\n🎉 All gestures collected! Now you can train the model.")
        
    def collect_single_gesture(self, gesture_name, num_samples=30):
        cap = cv2.VideoCapture(0)
        data = []
        count = 0
        
        print(f"Collecting {num_samples} samples for {gesture_name}...")
        print("Press 'q' to stop early")
        
        while count < num_samples:
            ret, frame = cap.read()
            if not ret:
                continue
                
            # Flip frame for mirror view
            frame = cv2.flip(frame, 1)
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
            
            # Display info
            cv2.putText(frame, f"Gesture: {gesture_name}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Samples: {count}/{num_samples}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'q' to quit", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Data Collection', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Save data
        if data:
            filename = f"{gesture_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            filepath = os.path.join(self.output_dir, filename)
            
            with open(filepath, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(data)
                
            print(f"✅ Saved {len(data)} samples to {filename}")
        else:
            print("❌ No data collected!")
            
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    collector = SimpleDataCollector()
    collector.collect_all_gestures()
