"""Raccourci : python benchmarks/bench.py [--quick] [--profile METHODE] ≡ catqubit bench …"""

import sys

from catqubit.cli import main

if __name__ == "__main__":
    main(["bench", *sys.argv[1:]], prog_name="catqubit")
