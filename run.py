"""Entry point: `python run.py run --name baseline`. See README."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from numerai_lab.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
