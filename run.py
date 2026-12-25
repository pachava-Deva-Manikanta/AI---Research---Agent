"""Starts the web server, on your laptop and on Render."""

import os

import uvicorn

from app.db import run_async

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    # Render sets PORT and needs 0.0.0.0. Locally, only your computer can connect.
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    server = uvicorn.Server(uvicorn.Config("app.main:app", host=host, port=port))
    run_async(server.serve())