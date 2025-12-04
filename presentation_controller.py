import pyautogui
import time

class PresentationController:
    def __init__(self):
        self.is_presentation_active = False
        self.last_action_time = 0
        
    def execute_gesture_command(self, gesture):
        """Execute presentation control based on detected gesture"""
        current_time = time.time()
        
        # Prevent too frequent actions
        if current_time - self.last_action_time < 1.0:
            return
        
        self.last_action_time = current_time
        
        gesture_actions = {
            "next_slide": self.next_slide,
            "previous_slide": self.previous_slide,
            "start_presentation": self.start_presentation,
            "end_presentation": self.end_presentation,
            "volume_up": self.volume_up,
            "volume_down": self.volume_down,
            "mouse_control": self.toggle_mouse_control
        }
        
        if gesture in gesture_actions:
            gesture_actions[gesture]()
            print(f"🎯 Executed: {gesture}")
    
    def next_slide(self):
        """Go to next slide"""
        pyautogui.press('right')
    
    def previous_slide(self):
        """Go to previous slide"""
        pyautogui.press('left')
    
    def start_presentation(self):
        """Start presentation mode"""
        pyautogui.hotkey('f5')
        self.is_presentation_active = True
    
    def end_presentation(self):
        """End presentation"""
        pyautogui.press('esc')
        self.is_presentation_active = False
    
    def volume_up(self):
        """Increase system volume"""
        pyautogui.press('volumeup')
    
    def volume_down(self):
        """Decrease system volume"""
        pyautogui.press('volumedown')
    
    def toggle_mouse_control(self):
        """Toggle mouse control"""
        print("Mouse control toggled (feature in development)")
