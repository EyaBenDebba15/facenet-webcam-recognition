"""Build the reference file from photos stored as people/<name>/<photo>."""
from pathlib import Path

import cv2
import numpy as np

from faces import embed, find_faces

PEOPLE = Path("people")


def main():
    embeddings, labels = [], []
    for photo in sorted(PEOPLE.glob("*/*")):
        image = cv2.imread(str(photo))
        boxes = find_faces(image) if image is not None else []
        if len(boxes) != 1:
            print(f"Skipped {photo}: {len(boxes)} faces found, 1 expected")
            continue
        embeddings.append(embed(image, boxes[0]))
        labels.append(photo.parent.name)

    if not embeddings:
        raise SystemExit("No usable photo. Add some in people/<name>/.")
    np.savez("references.npz", embeddings=np.array(embeddings), labels=np.array(labels))
    print(f"Saved {len(labels)} photos of {len(set(labels))} people")


if __name__ == "__main__":
    main()
