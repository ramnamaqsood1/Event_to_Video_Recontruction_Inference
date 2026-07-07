#!/usr/bin/env python3
"""
Legacy inference script — use run_inference.py for the unified pipeline.

  python run_inference.py -i
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == '__main__':
    from run_inference import main
    main()
