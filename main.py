import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import os
import urllib.request

pyautogui.PAUSE = 0 # Remove default delay for smoother mouse movement

def map_value(value, in_min, in_max, out_min, out_max):
    return (value - in_min) * (out_max - out_min) / (in_max - in_min) + out_min

def download_model(model_path):
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    if not os.path.exists(model_path):
        print("Downloading hand landmarker model...")
        urllib.request.urlretrieve(url, model_path)
        print("Download complete!")

def count_fingers(hand_landmarks):
    """
    Returns the number of fingers extended (0 to 5)
    and a list of booleans indicating which fingers are up
    [Thumb, Index, Middle, Ring, Pinky]
    """
    # Landmarks for tips and PIPs (or IP for thumb)
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    
    fingers_up = [False] * 5
    
    # Thumb (index 0)
    # Checking if the thumb tip is further away from the hand center (landmark 0) than the thumb IP
    # Using distance from the pinky base (17) for robustness
    dist_tip = np.hypot(hand_landmarks[4].x - hand_landmarks[17].x, hand_landmarks[4].y - hand_landmarks[17].y)
    dist_ip = np.hypot(hand_landmarks[3].x - hand_landmarks[17].x, hand_landmarks[3].y - hand_landmarks[17].y)
    if dist_tip > dist_ip:
        fingers_up[0] = True

    # Other 4 fingers: tip y-coordinate should be significantly higher (lower value) than PIP y-coordinate
    for i in range(1, 5):
        if hand_landmarks[tips[i]].y < hand_landmarks[pips[i]].y:
            fingers_up[i] = True
            
    return sum(fingers_up), fingers_up

def main():
    model_path = "hand_landmarker.task"
    download_model(model_path)
    
    # Initialize MediaPipe Hand tracking using Tasks API
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7
    )
    
    # Get screen resolution
    screen_width, screen_height = pyautogui.size()
    
    # Initialize variables for smoothing
    smoothening = 7  # Increased for smoother movement
    prev_x, prev_y = 0, 0
    curr_x, curr_y = 0, 0
    
    # Variables for click debounce
    last_click_time = 0
    click_delay = 0.5 # Seconds between allowed clicks

    # Variables for State Machine
    mode = 'cursor'  # can be 'cursor' or 'tabs'
    tabs_gesture_start_time = 0
    last_finger_count = 0
    thumbs_up_start_time = 0
    two_fingers_start_time = 0

    # Swipe logic variables
    x_history = []
    last_swipe_time = 0
    swipe_cooldown = 1.0

    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Starting Finger Cursor Control. Press 'q' to quit.")

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            success, img = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            # Flip the image horizontally for a selfie-view display
            img = cv2.flip(img, 1)
            h, w, c = img.shape
            
            # Convert the BGR image to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Process the image and find hands
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            frame_timestamp_ms = int(time.time() * 1000)
            
            results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    # Draw simple landmarks manually
                    for landmark in hand_landmarks:
                        cx, cy = int(landmark.x * w), int(landmark.y * h)
                        cv2.circle(img, (cx, cy), 2, (0, 255, 0), cv2.FILLED)
                    
                    # Convert HandLandmark objects to a simple list for easier access
                    landmarks = hand_landmarks
                    
                    # Get the number of extended fingers
                    num_fingers, fingers_up = count_fingers(landmarks)
                    current_time = time.time()
                    
                    # -----------------------------
                    # Thumbs Up Exit Logic
                    # -----------------------------
                    if num_fingers == 1 and fingers_up[0]:
                        if thumbs_up_start_time == 0:
                            thumbs_up_start_time = current_time
                        elif current_time - thumbs_up_start_time > 1.0: # Hold for 1 second
                            print("Thumbs up detected! Exiting program...")
                            cap.release()
                            cv2.destroyAllWindows()
                            return
                    else:
                        thumbs_up_start_time = 0

                    # -----------------------------
                    # Two Fingers Close Tab Logic
                    # -----------------------------
                    if num_fingers == 2:
                        if two_fingers_start_time == 0:
                            two_fingers_start_time = current_time
                        elif current_time - two_fingers_start_time > 1.0: # Hold for 1 second
                            print("Two fingers detected! Closing tab...")
                            pyautogui.hotkey('ctrl', 'w')
                            two_fingers_start_time = current_time # Require another 1s hold to close again
                    else:
                        two_fingers_start_time = 0
                        
                    # -----------------------------
                    # Task View & Mode Logic
                    # -----------------------------
                    if mode == 'cursor' and num_fingers == 5:
                        if current_time - last_click_time > 1.0: # Cooldown
                            print("5 fingers detected - Opening Task View!")
                            pyautogui.hotkey('win', 'tab')  # Show all open windows
                            mode = 'task_view'
                            tabs_gesture_start_time = current_time
                            last_click_time = current_time
                            
                    elif mode == 'task_view':
                        # If the user closes their hand completely (0 fingers), exit task view
                        if num_fingers == 0:
                            if current_time - tabs_gesture_start_time > 0.5:
                                print("Exiting Task View")
                                pyautogui.press('esc')
                                mode = 'cursor'
                                last_click_time = current_time
                        else:
                            tabs_gesture_start_time = current_time

                    if mode == 'cursor':
                        cv2.putText(img, "CURSOR MODE (5 fingers for Task View)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    else:
                        cv2.putText(img, "TASK VIEW (0 fingers to exit)", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

                    # -----------------------------
                    # Cursor Movement & Clicking
                    # -----------------------------
                    # Index finger tip for movement
                    index_finger_tip = landmarks[8]
                    ix, iy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
                    
                    # Highlight the index tip
                    cv2.circle(img, (ix, iy), 10, (0, 255, 0), cv2.FILLED)
                    
                    # Check if index finger is bent (Click condition)
                    # Bending index finger down means tip (8) y is greater than PIP (6) y
                    is_clicking = landmarks[8].y > landmarks[6].y
                    
                    if is_clicking:
                        cv2.circle(img, (ix, iy), 15, (0, 0, 255), cv2.FILLED)
                        if current_time - last_click_time > click_delay:
                            pyautogui.click()
                            last_click_time = current_time
                            print("Clicked!")
                            
                            # If we click while in task view, assume a window was selected
                            if mode == 'task_view':
                                print("Window selected, returning to cursor mode")
                                mode = 'cursor'
                    else:
                        # -----------------------------
                        # Swipe Gesture for Tabs
                        # -----------------------------
                        if mode == 'cursor':
                            x_history.append(ix)
                            if len(x_history) > 5:
                                x_history.pop(0)
                            
                            if current_time - last_swipe_time > swipe_cooldown:
                                if len(x_history) == 5:
                                    dx = x_history[-1] - x_history[0]
                                    if dx > 80:  # Fast movement to the right
                                        print("Swiped Right! Next Tab")
                                        pyautogui.hotkey('ctrl', 'tab')
                                        last_swipe_time = current_time
                                        x_history.clear()
                                    elif dx < -80: # Fast movement to the left
                                        print("Swiped Left! Previous Tab")
                                        pyautogui.hotkey('ctrl', 'shift', 'tab')
                                        last_swipe_time = current_time
                                        x_history.clear()
                        else:
                            x_history.clear()

                        # Only move the cursor when NOT clicking, preventing jumping
                        # Map the camera coordinates to screen coordinates
                        screen_x = np.interp(ix, (0, w), (0, screen_width))
                        screen_y = np.interp(iy, (0, h), (0, screen_height))
                        
                        # Smooth the values
                        curr_x = prev_x + (screen_x - prev_x) / smoothening
                        curr_y = prev_y + (screen_y - prev_y) / smoothening
                        
                        # Move Mouse
                        try:
                            pyautogui.moveTo(curr_x, curr_y)
                        except pyautogui.FailSafeException:
                            pass # Ignore if we hit the corner to avoid crashing
                        
                        prev_x, prev_y = curr_x, curr_y

            # Display the image
            cv2.imshow("Finger Cursor", img)

            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()