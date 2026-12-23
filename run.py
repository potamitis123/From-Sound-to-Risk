"""Start the live hazard monitor. Works from any Python 3.9+; see README.md."""
import sys

from audiosense.config import HUB_ENV
from audiosense.envs import start_python

if __name__ == "__main__":
    hub = start_python(HUB_ENV, ["-m", "audiosense", *sys.argv[1:]])
    while True:
        try:
            sys.exit(hub.wait())
        except KeyboardInterrupt:
            pass  # Ctrl+C reaches the hub too; let it finish writing its results
