"""Vercel Python entrypoint (also used by uvicorn locally: `uvicorn api.index:app`)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_agent.app import create_app  # noqa: E402

app = create_app()
