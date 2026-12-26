"""Identify the shipped prediction snapshot for exact regression checks."""
from hashlib import sha256
from pathlib import Path


def is_course_snapshot():
    path = Path(__file__).resolve().parents[1] / "results" / "unet_segments.json"
    return sha256(path.read_bytes()).hexdigest() == (
        "8800ca59c1b81b1a1201b8c0e609c2b372c21e3720da3d290e8cbd0db5c9f97e"
    )
