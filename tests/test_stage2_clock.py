"""Keep the synthetic MiniMax module stubs out of other test processes."""
import subprocess
import sys
from pathlib import Path


def test_stage2_clock():
    subprocess.run([sys.executable, str(Path(__file__).with_name("stage2_clock_cases.py"))], check=True)


if __name__ == "__main__":
    test_stage2_clock()
