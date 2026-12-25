import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from matching import identify, match_ratios

REFERENCES = np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.1, 0.9, 0.0]])
LABELS = np.array(["person_a", "person_a", "person_b", "person_b"])


def test_known_face():
    assert identify(np.array([1.0, 0.05, 0.0]), REFERENCES, LABELS) == ("person_a", 1.0)


def test_unknown_face():
    assert identify(np.array([0.0, 0.0, 1.0]), REFERENCES, LABELS) == ("Unknown", 0.0)


def test_half_of_the_photos_is_not_enough():
    references = np.array([[1.0, 0.0], [0.0, 1.0]])
    labels = np.array(["person_a", "person_a"])
    assert match_ratios(np.array([1.0, 0.0]), references, labels) == {"person_a": 0.5}
    assert identify(np.array([1.0, 0.0]), references, labels)[0] == "Unknown"
