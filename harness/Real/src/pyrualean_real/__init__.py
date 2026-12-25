"""Real-robot extension of the adjacent, unmodified PyRUA-Lean checkout."""
import sys

sys.dont_write_bytecode = True

from .bootstrap import configure

configure()
