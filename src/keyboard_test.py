import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not opening!")
    exit()

print("Camera started. Click the camera window.")
print("Press Q to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Cannot read camera.")
        break

    frame = cv2.flip(frame, 1)

    cv2.putText(
        frame,
        "Press Q to quit",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Keyboard Test", frame)

    key = cv2.waitKey(30) & 0xFF

    if key == ord("q"):
        print("Q detected. Closing camera.")
        break

camera.release()
cv2.destroyAllWindows()