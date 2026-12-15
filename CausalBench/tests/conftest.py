import sys
from pathlib import Path

# The generator imports core, services and agents as top-level packages.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
