"""
Entrypoint for hosting platforms (Vercel looks for `app` in app.py at the project root).

Local:  uvicorn app:app --reload --port 8000
"""

from src.api.main import app  # noqa: F401
