# Webcam Face Recognition with FaceNet

This program recognises people on a webcam from a few reference photos, without training a model.

I built it in June 2024, during my internship at the Digital Research Center of Sfax (CRNS), while testing face recognition methods for a home surveillance system.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[Face detection<br/>Haar cascade]
    B --> C[FaceNet<br/>512 numbers]
    C --> D[Comparison with<br/>reference photos]
    D --> E[Name or Unknown]
```

1. OpenCV finds the faces in each frame.
2. A pretrained FaceNet model turns each face into an embedding of 512 numbers.
3. The embedding is compared with every reference photo. A photo matches if the cosine similarity is above 0.6.
4. The face gets a name only if more than 70% of that person's photos match. Otherwise it is shown as "Unknown".

Adding a person only takes a few photos, because FaceNet is already trained.

## Run it

You need Python 3 and a webcam.

```bash
pip install -r requirements.txt
```

Put a few photos of each person in their own folder, with one face per photo:

```
people/
  alice/
    1.jpg
    2.jpg
  karim/
    1.jpg
```

Then:

```bash
python enroll.py       # computes the reference embeddings
python recognize.py    # opens the webcam, press "q" to stop
```

The matching rules can be tested without a camera or a model: `python -m pytest`

## Limits

- It was tried on two people only, and its accuracy was not measured on a test set.
- The Haar cascade misses faces that are turned or badly lit.
- There is no liveness check: a printed photo could pass as a real face.

## About this version

The original was a notebook. In December 2026 I split it into scripts and added `enroll.py` and the tests. This version has not been re-tested with a webcam yet.

Face photos and embeddings are biometric data, so none are included. Do not commit `people/` or `references.npz`.
