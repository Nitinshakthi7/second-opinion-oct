"""Start the demo website on this laptop only. From Backend/:
    python -m app [--data FOLDER] [--port 8000] [--no-browser]
--data: a Backend/ folder whose models/ and results/ are READ (default: this one).
Ctrl+C stops it.
"""
import argparse
import threading
import webbrowser
from pathlib import Path

import uvicorn

from app import core, create_app


def main(argv=None):
    parser = argparse.ArgumentParser(description="Second Opinion demo website (offline, CPU)")
    parser.add_argument("--data", default=str(core.BACKEND),
                        help="Backend/ folder to read models/ and results/ from")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    core.DATA_DIR = Path(args.data).resolve()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Website: {url}  (reading {core.DATA_DIR}; Ctrl+C stops it)", flush=True)
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
