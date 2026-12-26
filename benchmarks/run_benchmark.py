"""Run the OrbitSense benchmark from a source checkout."""

from __future__ import annotations

import sys

from orbitsense.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
