"""Kept so that ``python src/run.py`` goes on working. It is now ``quoits run``."""

import sys

from quoits.run import main

if __name__ == "__main__":
    sys.exit(main())
