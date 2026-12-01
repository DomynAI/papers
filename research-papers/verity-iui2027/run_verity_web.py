#!/usr/bin/env python
# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0
"""Launch the VERITY review workspace.

    python run_verity_web.py                 # http://127.0.0.1:5001
    python run_verity_web.py --demo          # stub formalisation with recorded responses

Every screen — the ledger, the triage bench, the co-review session, inspection,
the provenance field, authoring, and sealing — is reachable from the header nav.
Nothing is behind a flag.

"""

from __future__ import annotations

import argparse
import os


def main() -> None:
    """Parse the command line and serve the review workspace."""
    parser = argparse.ArgumentParser(description="VERITY review workspace")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--demo", action="store_true", help="stub the formalisation LLM with recorded responses")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.demo:
        os.environ["VERITY_DEMO"] = "1"

    from verity_web.app import create_app

    app = create_app()
    print(f"VERITY review workspace → http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=args.debug)


if __name__ == "__main__":
    main()
