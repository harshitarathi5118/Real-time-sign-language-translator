
import cv2

# Step 1: Open the laptop camera
camera = cv2.VideoCapture(0)

# Step 2: Check whether camera is working
if not camera.isOpened():
    print("Error: Camera could not be opened!")
    exit()

print("Camera started successfully!")
print("Press Q to close the camera.")

# Step 3: Continuously capture video
while True:

    success, frame = camera.read()

    if not success:
        print("Unable to capture video")
        break

    # Step 4: Display the captured video
    cv2.imshow("Sign Language Translator - Camera", frame)

    # Step 5: Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Step 6: Release camera
camera.release()

# Step 7: Close all windows
cv2.destroyAllWindows()

print("Camera closed successfully!")
