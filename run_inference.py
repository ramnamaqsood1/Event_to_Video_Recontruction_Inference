#!/usr/bin/env python3
"""Unified event-to-video inference entry point."""

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _configure_device(gpu_id=None):
  try:
      import torch
  except ImportError as exc:
      raise SystemExit(
          "PyTorch is required. Install dependencies with: pip install -r requirements.txt"
      ) from exc

  if gpu_id is not None:
      os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
      return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

  if not torch.cuda.is_available():
      return torch.device('cpu')

  try:
      import GPUtil
      gpus = GPUtil.getGPUs()
      if gpus:
          chosen = min(gpus, key=lambda gpu: gpu.memoryUtil)
          os.environ['CUDA_VISIBLE_DEVICES'] = str(chosen.id)
          print(f"Using GPU {chosen.id} ({chosen.name})")
  except Exception:
      pass

  return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def main():
    from inference.config import build_parser, resolve_paths, run_interactive_setup
    from inference.reconstructor import Reconstructor

    parser = build_parser()
    if len(sys.argv) == 1:
        args = run_interactive_setup(parser)
    elif '--interactive' in sys.argv or '-i' in sys.argv:
        args = run_interactive_setup(parser)
    else:
        args = resolve_paths(parser.parse_args())

    device = _configure_device(args.gpu_id)
    print(f'Device: {device}')
    print(
        f'Method: {args.method} | Strategy: {args.strategy} ({args.test_data_mode}) | '
        f'Events: {args.num_events}'
    )

    reconstructor = Reconstructor(args, device)
    reconstructor()


if __name__ == '__main__':
    main()
