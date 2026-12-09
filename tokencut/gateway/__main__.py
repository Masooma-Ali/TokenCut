"""Run the gateway:  python -m tokencut.gateway   (listens on 127.0.0.1:8787 by default)."""

import os

import uvicorn

from tokencut.gateway.app import create_app

# [#1] GATEWAY START  (index of all [#N] steps: docs/CODE_WALKTHROUGH.md)
#   What: `python -m tokencut.gateway` lands here. `tokencut` (launch.py [#72]) runs this same
#         command as a child process.
#   How:  create_app() [#3] reads the settings from environment variables [#2] and builds a
#         FastAPI web app; uvicorn (a web server) then listens on 127.0.0.1:8787.
#   Why local only: the gateway sees the user's code and logins, so by default only programs
#         on this machine can reach it (and with TOKENCUT_KEY they also need the key, [#5]).
#   Next: every agent request arrives at forward() in app.py [#5].
if __name__ == "__main__":
    uvicorn.run(
        create_app(),
        host=os.environ.get("TOKENCUT_HOST", "127.0.0.1"),  # local only unless asked otherwise
        port=int(os.environ.get("TOKENCUT_PORT", "8787")),
    )
