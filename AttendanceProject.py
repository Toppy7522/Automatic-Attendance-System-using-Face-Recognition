import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

# Path to the folder containing images and the attendance CSV file
path = r"C:\Users\Prasana\Downloads\Images 2"
file_path = r"C:\Users\Prasana\Downloads\Images 2\Attendance.csv"

# List for storing images and their corresponding names
images = []
classNames = []

# Load the images and their names
for cls in os.listdir(path):
    if cls.lower().endswith(('.png', '.jpg', '.jpeg')):
        curImg = cv2.imread(f"{path}/{cls}")
        if curImg is not None:
            images.append(curImg)
            classNames.append(os.path.splitext(cls)[0])

# Function to find encodings for the images
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)
        if encode:
            encodeList.append(encode[0])
    return encodeList

# Function to mark attendance
def mark_attendance(name, status):
    now = datetime.now()
    dtString = now.strftime('%Y-%m-%d %H:%M:%S')
    with open(file_path, 'a', encoding='utf-8') as f:
        f.write(f"{name},{status},{dtString}\n")
    print(f"{status} marked for {name} at {dtString}")

# Encoding faces in the images
encodeListKnown = findEncodings(images)
known_faces = dict(zip(classNames, encodeListKnown))

# Initialize video capture for both cameras
cap_laptop = cv2.VideoCapture(0)  # Attendance camera
cap_webcam = cv2.VideoCapture(1)  # Exit detection camera

while True:
    success_laptop, img_laptop = cap_laptop.read()
    success_webcam, img_webcam = cap_webcam.read()

    # Process Laptop Camera for Attendance
    img_laptop_small = cv2.resize(img_laptop, (0, 0), None, 0.25, 0.25)
    img_laptop_rgb = cv2.cvtColor(img_laptop_small, cv2.COLOR_BGR2RGB)
    faces_laptop = face_recognition.face_locations(img_laptop_rgb)
    encodes_laptop = face_recognition.face_encodings(img_laptop_rgb, faces_laptop)

    for encode_face, face_loc in zip(encodes_laptop, faces_laptop):
        matches = face_recognition.compare_faces(list(known_faces.values()), encode_face)
        face_distances = face_recognition.face_distance(list(known_faces.values()), encode_face)
        
        if matches and len(face_distances) > 0:
            match_index = np.argmin(face_distances)
            if matches[match_index]:
                name = list(known_faces.keys())[match_index]
                mark_attendance(name, "Present")

                # Draw green rectangle and label
                y1, x2, y2, x1 = face_loc
                y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
                cv2.rectangle(img_laptop, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.rectangle(img_laptop, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
                cv2.putText(img_laptop, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

    # Process Webcam for Exit Detection
    img_webcam_small = cv2.resize(img_webcam, (0, 0), None, 0.25, 0.25)
    img_webcam_rgb = cv2.cvtColor(img_webcam_small, cv2.COLOR_BGR2RGB)
    faces_webcam = face_recognition.face_locations(img_webcam_rgb)
    encodes_webcam = face_recognition.face_encodings(img_webcam_rgb, faces_webcam)

    for encode_face, face_loc in zip(encodes_webcam, faces_webcam):
        matches = face_recognition.compare_faces(list(known_faces.values()), encode_face)
        face_distances = face_recognition.face_distance(list(known_faces.values()), encode_face)
        
        if matches and len(face_distances) > 0:
            match_index = np.argmin(face_distances)
            if matches[match_index]:
                name = list(known_faces.keys())[match_index]
                mark_attendance(name, "Absent")

                # Draw green rectangle and label
                y1, x2, y2, x1 = face_loc
                y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
                cv2.rectangle(img_webcam, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.rectangle(img_webcam, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
                cv2.putText(img_webcam, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

    # Show both video streams
    cv2.imshow('Attendance Camera', img_laptop)
    cv2.imshow('Exit Detection Camera', img_webcam)

    if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to exit the loop
        break

cap_laptop.release()
cap_webcam.release()
cv2.destroyAllWindows()
