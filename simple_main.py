import cv2
import sys
import os
from src.simple_gesture_detector import SimpleGestureDetector
from src.presentation_controller import PresentationController

def main():
    # Initialize components
    model_path = "models/simple_gesture_model.pkl"
    
    if not os.path.exists(model_path):
        print("❌ Trained model not found. Please train the model first.")
        print("💡 Run: python training/simple_train_model.py")
        sys.exit(1)
    
    detector = SimpleGestureDetector(model_path)
    controller = PresentationController()
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print("🤖 Hand Gesture Presentation Control Started")
    print("============================================")
    print("Available gestures:")
    print("- 👉 next_slide: Move to next slide")
    print("- 👈 previous_slide: Move to previous slide") 
    print("- ✋ start_presentation: Start presentation (F5)")
    print("- ✊ end_presentation: End presentation (ESC)")
    print("- 👍 volume_up: Increase volume")
    print("- 👎 volume_down: Decrease volume")
    print("- 🤟 mouse_control: Toggle mouse control")
    print("============================================")
    print("Press 'q' to quit")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame")
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process frame for gesture detection
            annotated_frame, gesture, confidence = detector.process_frame(frame)
            
            # Execute command if gesture detected
            if gesture:
                controller.execute_gesture_command(gesture)
            
            # Display instructions
            cv2.putText(annotated_frame, "Press 'q' to quit", 
                       (10, annotated_frame.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Display frame
            cv2.imshow('Hand Gesture Control', annotated_frame)
            
            # Exit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nShutting down...")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
