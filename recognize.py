"""Name the faces seen by the webcam. Press "q" to stop."""
import cv2
import numpy as np

from faces import embed, find_faces
from matching import identify

GREEN, RED, WHITE = (0, 255, 0), (0, 0, 255), (255, 255, 255)


def main():
    data = np.load("references.npz")
    references, labels = data["embeddings"], data["labels"]
    video = cv2.VideoCapture(0)

    while True:
        ok, frame = video.read()
        if not ok:
            break
        for box in find_faces(frame):
            x, y, w, h = box
            name, ratio = identify(embed(frame, box), references, labels)
            color = RED if name == "Unknown" else GREEN
            text = name if name == "Unknown" else f"{name} {ratio:.0%}"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
            cv2.rectangle(frame, (x, y - 40), (x + w, y), color, -1)
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_COMPLEX, 0.75, WHITE, 1, cv2.LINE_AA)
        cv2.imshow("Face recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
