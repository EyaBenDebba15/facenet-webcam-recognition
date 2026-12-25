"""Find faces with OpenCV and turn them into FaceNet embeddings."""
import cv2
import numpy as np
from keras_facenet import FaceNet

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
embedder = FaceNet()


def find_faces(image):
    """Return one (x, y, w, h) box per face."""
    return detector.detectMultiScale(image, 1.3, 5)


def embed(image, box):
    """Return the 512 numbers that describe the face inside the box."""
    x, y, w, h = box
    face = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (160, 160)).astype("float32")
    return embedder.embeddings(np.expand_dims(face, axis=0))[0]
