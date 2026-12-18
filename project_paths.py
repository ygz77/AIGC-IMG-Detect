"""Resolve project files independently of the current working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "Dataset"
COURSE = DATASET / "AIGC-IMG"
SAMPLE = DATASET / "sample_submission.csv"


def sample_path(course):
    local = course / "sample_submission.csv"
    return local if course != COURSE and local.is_file() else course.parent / "sample_submission.csv"
