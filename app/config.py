from pathlib import Path

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "best.pt"
MAX_CONTENT_LENGTH = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
