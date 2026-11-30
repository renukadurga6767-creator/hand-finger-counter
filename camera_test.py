import cv2

# Open the laptop camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open camera")
    exit()

print("Camera started. Press 'q' to quit.")

while True:
    success, frame = camera.read()

    if not success:
        print("Failed to capture frame")
        break

    cv2.imshow("Laptop Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()