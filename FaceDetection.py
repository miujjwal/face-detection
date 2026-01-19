import cv2

# Load Haar Cascade properly
alg = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
cascade = cv2.CascadeClassifier(alg)

# Start camera
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("❌ Camera not accessible")
    exit()

while True:
    ret, img = cam.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    # Convert to grayscale
    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = cascade.detectMultiScale(grayImg, scaleFactor=1.3, minNeighbors=5)

    # Draw rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("FaceDetect", img)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
