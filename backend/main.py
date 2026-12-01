"""Backend Server Entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import create_app
from app.core.config import API_HOST, API_PORT

app = create_app()

if __name__ == "__main__":
    app.run(host=API_HOST, port=API_PORT, debug=False)
