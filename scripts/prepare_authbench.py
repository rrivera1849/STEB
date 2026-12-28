"""
Prepares AuthBench for STEB. The code lives in ``steb.downloads.authbench``,
so that ``steb download`` can run it without a clone of the repository.

Usage:
    python scripts/prepare_authbench.py --help
"""
import sys

from steb.downloads.authbench import *  # noqa: F401,F403 (re-exported for scripts and tests)
from steb.downloads.authbench import main

if __name__ == "__main__":
    sys.exit(main())
