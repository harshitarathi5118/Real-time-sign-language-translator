
import cv2
import mediapipe as mp
import csv
import os

# Create dataset folder if it does not exist
os.makedirs("dataset", exist_ok=True)

# CSV file where samples will be stored
csv_file = "dataset/sign_landmarks.csv"

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Create CSV column names
columns = ["label"]

for hand in range(2):
    for point in range(21):
        columns.extend([
            f"hand{hand}_x{point}",
            f"hand{hand}_y{point}",
            f"hand{hand}_z{point}"
        ])

# Check whether CSV already exists
file_exists = os.path.exists(csv_file)

camera = None

try:
    with open(csv_file, "a", newline="") as file:

        writer = csv.writer(file)

        # Write headers only once
        if not file_exists or os.path.getsize(csv_file) == 0:
            writer.writerow(columns)

        # Open webcam
        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            print("Error: Camera could not be opened!")
            raise SystemExit

        print("\n================================")
        print(" ISL DATASET COLLECTION STARTED")
        print("================================")
        print("Show a hand sign in front of camera.")
        print("Press matching letter A-Z to save.")
        print("Press ESC to quit.\n")

        while True:

            success, frame = camera.read()

            if not success:
                print("Error: Cannot read camera frame.")
                break

            # Mirror camera
            frame = cv2.flip(frame, 1)

            # Convert frame to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Detect hands
            results = hands.process(rgb_frame)

            hand_data = []

            if results.multi_hand_landmarks:

                for hand_landmarks in results.multi_hand_landmarks:

                    # Draw hand landmarks
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    landmarks = []

                    for point in hand_landmarks.landmark:
                        landmarks.extend([
                            point.x,
                            point.y,
                            point.z
                        ])

                    hand_data.append(landmarks)

                # Sort hands by horizontal position
                hand_data.sort(key=lambda h: h[0])

            # Prepare features for two hands
            features = []

            for i in range(2):

                if i < len(hand_data):
                    features.extend(hand_data[i])

                else:
                    # Fill missing hand with zeros
                    features.extend([0.0] * 63)

            # Display instructions
            cv2.putText(
                frame,
                "A-Z: Save Sample | ESC: Quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Display detected hands
            cv2.putText(
                frame,
                f"Hands detected: {len(hand_data)}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            # Show camera window
            cv2.imshow("ISL Dataset Collection", frame)

            # Read keyboard input
            key = cv2.waitKey(30) & 0xFF

            # ESC key exits the program
            if key == 27:
                print("\nExiting dataset collection...")
                break

            # Support both uppercase and lowercase keyboard input
            if ord("A") <= key <= ord("Z"):
                key = key + 32

            # Save sample when A-Z is pressed
            if ord("a") <= key <= ord("z"):

                if len(hand_data) > 0:

                    label = chr(key).upper()

                    writer.writerow([label] + features)
                    file.flush()

                    print(f"Saved one sample for: {label}")

                else:
                    print("No hand detected! Show your hand first.")

finally:
    # Release resources safely
    if camera is not None:
        camera.release()

    hands.close()
    cv2.destroyAllWindows()

print("\nDataset collection completed!")
