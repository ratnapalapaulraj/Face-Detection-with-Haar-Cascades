# EXPERIMENT: FACE DETECTION USING HAAR CASCADES WITH OPENCV AND MATPLOTLIB
## Reg No: 212225100037
## Name: Ratnapala P
## AIM

To write a Python program using OpenCV to perform the following image manipulations:

i) Extract ROI (Region of Interest) from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## SOFTWARE REQUIRED

1. Anaconda - Python 3.7 or above
2. OpenCV library (opencv-python)
3. Matplotlib library (matplotlib)
4. NumPy library
5. Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## ALGORITHM

### I) Load and Display Images

Step 1: Import necessary packages: numpy, cv2, matplotlib.pyplot.

Step 2: Load grayscale images using cv2.imread() with flag 0.

Step 3: Display images using plt.imshow() with cmap='gray'.

### II) Load Haar Cascade Classifiers

Step 1: Load face and eye cascade XML files.

### III) Perform Face Detection in Images

Step 1: Define a function detect_face() that copies the input image.

Step 2: Use face_cascade.detectMultiScale() to detect faces.

Step 3: Draw white rectangles around detected faces with thickness 10.

Step 4: Return the processed image with rectangles.

### IV) Perform Eye Detection in Images

Step 1: Define a function detect_eyes() that copies the input image.

Step 2: Use eye_cascade.detectMultiScale() to detect eyes.

Step 3: Draw white rectangles around detected eyes with thickness 10.

Step 4: Return the processed image with rectangles.

### V) Display Detection Results on Images

Step 1: Call detect_face() or detect_eyes() on loaded images.

Step 2: Use plt.imshow() with cmap='gray' to display images with detected regions highlighted.

### VI) Perform Face Detection on Real-Time Webcam Video

Step 1: Capture video from webcam using cv2.VideoCapture(0).

Step 2: Loop to continuously read frames from webcam.

Step 3: Apply face detection on each frame.

Step 4: Display the video frame with rectangles around detected faces and labels.

Step 5: Exit loop and close windows when ESC key (key code 27) is pressed.

Step 6: Release video capture and destroy all OpenCV windows.

## PROGRAM

```
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load Haar Cascade Classifiers
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

print("Haar Cascade Classifiers Loaded Successfully")

# Load Image
img = cv2.imread('face.jpg', 0)

if img is None:
    raise FileNotFoundError("Image not found. Place face.jpg in the project folder.")

# Display Original Image
plt.figure(figsize=(6, 6))
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')
plt.show()


# Extract ROI
roi = img[50:250, 50:250]

plt.figure(figsize=(6, 6))
plt.imshow(roi, cmap='gray')
plt.title("Region of Interest (ROI)")
plt.axis('off')
plt.show()


# Function for Face Detection
def detect_face(image):
    image_copy = image.copy()

    faces = face_cascade.detectMultiScale(
        image_copy,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            image_copy,
            (x, y),
            (x + w, y + h),
            (255, 255, 255),
            10
        )

    return image_copy


# Perform Face Detection
face_result = detect_face(img)

plt.figure(figsize=(7, 7))
plt.imshow(face_result, cmap='gray')
plt.title("Face Detection")
plt.axis('off')
plt.show()


# Function for Eye Detection
def detect_eyes(image):
    image_copy = image.copy()

    eyes = eye_cascade.detectMultiScale(
        image_copy,
        scaleFactor=1.1,
        minNeighbors=5
    )

    for (x, y, w, h) in eyes:
        cv2.rectangle(
            image_copy,
            (x, y),
            (x + w, y + h),
            (255, 255, 255),
            10
        )

    return image_copy


# Perform Eye Detection
eye_result = detect_eyes(img)

plt.figure(figsize=(7, 7))
plt.imshow(eye_result, cmap='gray')
plt.title("Eye Detection")
plt.axis('off')
plt.show()


# Real-Time Face Detection Using Webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to access webcam")
else:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Unable to read webcam frame")
            break

        # Convert frame into grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect Faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5
        )

        # Draw rectangles and labels
        for (x, y, w, h) in faces:

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Face Detected",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

        # Display Webcam Output
        cv2.imshow("Real-Time Face Detection", frame)

        # Press ESC to Exit
        if cv2.waitKey(1) == 27:
            break

    # Release Webcam and Close Windows
    cap.release()
    cv2.destroyAllWindows()

print("Face Detection Experiment Completed Successfully")
```
OUTPUT

## Original grayscale image is displayed.
<img width="422" height="287" alt="image" src="https://github.com/user-attachments/assets/87a35e88-1b93-462b-bb1f-ee891de95cfe" />
<img width="425" height="283" alt="image" src="https://github.com/user-attachments/assets/ab60eee5-d492-4e68-a495-27e493025557" />
<img width="406" height="283" alt="image" src="https://github.com/user-attachments/assets/6c893150-65b1-4134-b4a8-2bc0cbe77b2f" />

## Face detection is performed with white rectangles around detected faces.
<img width="425" height="290" alt="image" src="https://github.com/user-attachments/assets/cf771728-6354-4e31-a571-caa0d481ce29" />
<img width="421" height="292" alt="image" src="https://github.com/user-attachments/assets/ae26c9ac-e648-4490-8eae-d9d5ef4fe06f" />
<img width="427" height="297" alt="image" src="https://github.com/user-attachments/assets/f9d9fde0-3080-4c8b-af11-4a4ccde19dc4" />

## Eye detection is performed with white rectangles around detected eyes.
<img width="427" height="291" alt="image" src="https://github.com/user-attachments/assets/f89c1e93-c47d-4291-bc99-749048b9a13e" />
<img width="425" height="262" alt="image" src="https://github.com/user-attachments/assets/adda7f21-f598-46cd-b3c8-6538d966bbd4" />
<img width="431" height="288" alt="image" src="https://github.com/user-attachments/assets/fa1b01ef-40c5-4b0e-aec2-7375ff7f92cc" />

## ROI (Region of Interest) is extracted and displayed.
<img width="952" height="900" alt="image" src="https://github.com/user-attachments/assets/71ffb3e1-8070-4e01-96b5-2c455a1b08a8" />



RESULT

Thus, the Python program was successfully executed using OpenCV and Matplotlib to extract ROI, perform face detection and eye detection using Haar Cascade classifiers, and detect faces with labels in real-time webcam video.
