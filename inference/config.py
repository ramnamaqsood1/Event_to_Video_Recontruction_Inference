import argparse
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ECD_DIR = ROOT_DIR / 'ECD'
CHECKPOINTS_DIR = ROOT_DIR / 'checkpoints'
OUTPUT_DIR = ROOT_DIR / 'output'

METHODS = ('dstfn-e2v', 'mswt', 'wavee2vid')
METHOD_ALIASES = {
    'dstfn': 'dstfn-e2v',
    'dsftn-e2v': 'dstfn-e2v',
    'dsftn': 'dstfn-e2v',
    'dstfn-e2v': 'dstfn-e2v',
    'mswt': 'mswt',
    'wavee2vid': 'wavee2vid',
    'wave': 'wavee2vid',
}

STRATEGIES = {
    'between_frame': 'real',
    'between-frame': 'real',
    'real': 'real',
    'k15k': 'upsampled',
    'k_accumulate': 'upsampled',
    'upsampled': 'upsampled',
}

EVENT_COUNTS = (2000, 15000, 25000)

CHECKPOINT_EXTENSIONS = ('.pth.tar', '.pth', '.pt', '.ckpt', '.tar')
CHECKPOINT_DIR_NAMES = {
    'dstfn-e2v': ('dstfn-e2v', 'dsftn-e2v', 'DSTFN-E2V'),
    'mswt': ('mswt', 'MSWT'),
    'wavee2vid': ('wavee2vid', 'WaveE2VID'),
}
PREFERRED_CHECKPOINT_NAMES = (
    'model.pth.tar',
    'model.pth',
    'model.pt',
    'checkpoint.pth.tar',
    'checkpoint.pth',
    'best.pth.tar',
    'best.pth',
    'latest.pth.tar',
    'latest.pth',
)


def _checkpoint_search_dirs(method):
    dirs = []
    for name in CHECKPOINT_DIR_NAMES.get(method, (method,)):
        candidate = CHECKPOINTS_DIR / name
        if candidate.is_dir():
            dirs.append(candidate)
    fallback = CHECKPOINTS_DIR / method
    if fallback.is_dir() and fallback not in dirs:
        dirs.append(fallback)
    return dirs


def _is_checkpoint_file(path):
    if not path.is_file():
        return False
    name = path.name.lower()
    return any(name.endswith(ext) for ext in CHECKPOINT_EXTENSIONS)


def find_checkpoint(method, explicit_path=None):
    """Resolve a checkpoint path from CLI arg or checkpoints/<method>/."""
    if explicit_path:
        path = Path(explicit_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return str(path.resolve())

    search_dirs = _checkpoint_search_dirs(method)
    if not search_dirs:
        search_dirs = [CHECKPOINTS_DIR / method]

    for directory in search_dirs:
        for preferred_name in PREFERRED_CHECKPOINT_NAMES:
            candidate = directory / preferred_name
            if candidate.is_file():
                return str(candidate.resolve())

        matches = sorted(
            (p for p in directory.iterdir() if _is_checkpoint_file(p)),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if len(matches) == 1:
            return str(matches[0].resolve())
        if len(matches) > 1:
            return str(matches[0].resolve())

    searched = ', '.join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f'No checkpoint found for method "{method}".\n'
        f'Searched: {searched}\n'
        f'Place a .pth.tar / .pth / .pt file there, or pass --checkpoint explicitly.\n'
        f'Example:\n'
        f'  --checkpoint checkpoints/dstfn-e2v/your_model.pth.tar'
    )


def list_ecd_datasets(data_root=None):
    data_root = Path(data_root or ECD_DIR)
    if not data_root.exists():
        return []
    return sorted(
        d.name for d in data_root.iterdir()
        if d.is_dir() and not d.name.startswith('.')
    )


def normalize_method(name):
    key = name.strip().lower().replace('_', '-')
    if key not in METHOD_ALIASES:
        raise ValueError(f"Unknown method '{name}'. Choose from: {', '.join(METHODS)}")
    return METHOD_ALIASES[key]


def normalize_strategy(name):
    key = name.strip().lower().replace(' ', '_')
    if key not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy '{name}'. Use between_frame (real) or k15k (upsampled)."
        )
    return STRATEGIES[key]


def build_parser():
    parser = argparse.ArgumentParser(
        description='Event-to-video reconstruction inference for DSTFN-E2V, MSWT, and WaveE2VID.'
    )
    parser.add_argument(
        '--method', type=str, default=None,
        choices=list(METHODS),
        help='Reconstruction method to evaluate.'
    )
    parser.add_argument(
        '--checkpoint', type=str, default=None,
        help='Path to trained weights (.pth.tar / .pth / .pt). '
             'Auto-detected from checkpoints/<method>/ when omitted.'
    )
    parser.add_argument(
        '--data_root', type=str, default=str(ECD_DIR),
        help='Root folder containing ECD sequences (default: ECD/)'
    )
    parser.add_argument(
        '--dataset', type=str, default=None,
        help='Single sequence folder name (e.g. slider_depth). If omitted, run all sequences.'
    )
    parser.add_argument(
        '--strategy', type=str, default='between_frame',
        help='between_frame (split events between GT frames) or k15k (accumulate events until count)'
    )
    parser.add_argument(
        '--num_events', type=int, default=15000, choices=list(EVENT_COUNTS),
        help='Target event count per reconstruction (2000, 15000, or 25000)'
    )
    parser.add_argument(
        '--num_bins', type=int, default=5,
        help='Number of bins in the event voxel grid'
    )
    parser.add_argument(
        '--max_frames', type=int, default=550,
        help='Maximum frames to process per sequence'
    )
    parser.add_argument(
        '--image_dim', nargs=2, type=int, default=None,
        metavar=('HEIGHT', 'WIDTH'),
        help='Optional crop size [H W]. Auto-detected from data when omitted.'
    )
    parser.add_argument(
        '--output_folder', '-o', type=str, default=str(OUTPUT_DIR),
        help='Folder to save reconstructed frames and metrics'
    )
    parser.add_argument(
        '--time_unit', type=str, default='s',
        help='Timestamp unit in images.txt (s, ms, us, ns)'
    )
    parser.add_argument(
        '--device', type=str, default=None,
        help='Torch device (default: cuda if available else cpu)'
    )
    parser.add_argument(
        '--no_metrics', action='store_true',
        help='Skip PSNR/SSIM/LPIPS computation'
    )
    parser.add_argument(
        '--no_save_images', action='store_true',
        help='Do not write reconstructed PNG files'
    )
    parser.add_argument(
        '--interactive', '-i', action='store_true',
        help='Launch interactive prompts for method, dataset, strategy, and event count'
    )
    parser.add_argument(
        '--gpu_id', type=int, default=None,
        help='CUDA device index (overrides auto GPU selection)'
    )
    return parser


def resolve_paths(args):
    if args.method is None:
        raise ValueError(
            "Method is required. Pass --method or run `python run_inference.py` for interactive mode."
        )
    args.method = normalize_method(args.method)
    args.test_data_mode = normalize_strategy(args.strategy)

    if args.checkpoint is None:
        args.checkpoint = find_checkpoint(args.method)
    else:
        args.checkpoint = find_checkpoint(args.method, args.checkpoint)
    print(f'Using checkpoint: {args.checkpoint}')

    args.path_to_test_data = args.data_root
    args.path_to_test_model = args.checkpoint
    args.test_data_name = args.dataset
    args.test_img_num = args.max_frames
    args.output_folder = args.output_folder
    args.reader_type = 'image_reader'
    args.is_write_image = not args.no_save_images
    args.is_write_emap = False
    args.is_write_event = False
    args.compute_metrics = not args.no_metrics

    if args.image_dim is not None:
        args.image_dim = list(args.image_dim)
    else:
        args.image_dim = [0, 0]

    return args


def prompt_choice(title, options, default_index=0):
    print(f"\n{title}")
    for idx, option in enumerate(options, start=1):
        marker = ' (default)' if idx - 1 == default_index else ''
        print(f"  {idx}. {option}{marker}")
    while True:
        raw = input(f"Select [1-{len(options)}] (default {default_index + 1}): ").strip()
        if not raw:
            return options[default_index]
        if raw.isdigit():
            choice = int(raw)
            if 1 <= choice <= len(options):
                return options[choice - 1]
        print("Invalid selection, try again.")


def run_interactive_setup(parser):
    args = parser.parse_args([])

    method_options = ['DSTFN-E2V', 'MSWT', 'WaveE2VID']
    method_pick = prompt_choice('Select reconstruction method:', method_options)
    args.method = normalize_method(method_pick)

    datasets = list_ecd_datasets(ECD_DIR)
    if not datasets:
        raise FileNotFoundError(f"No datasets found under {ECD_DIR}")
    dataset_options = datasets + ['All sequences']
    dataset_pick = prompt_choice('Select ECD dataset:', dataset_options, default_index=0)
    args.dataset = None if dataset_pick == 'All sequences' else dataset_pick

    strategy_options = [
        'between_frame (events between consecutive GT frames)',
        'k15k (accumulate events until target count)',
    ]
    strategy_pick = prompt_choice('Select event window strategy:', strategy_options)
    args.strategy = 'between_frame' if strategy_pick.startswith('between_frame') else 'k15k'

    event_options = [str(n) for n in EVENT_COUNTS]
    event_pick = prompt_choice('Select target event count:', event_options, default_index=1)
    args.num_events = int(event_pick)

    try:
        default_ckpt = find_checkpoint(args.method)
    except FileNotFoundError:
        default_ckpt = str(CHECKPOINTS_DIR / args.method)
    ckpt_in = input(
        f"\nCheckpoint path [{default_ckpt}]: "
    ).strip()
    args.checkpoint = ckpt_in or default_ckpt

    out_in = input(f"Output folder [{OUTPUT_DIR}]: ").strip()
    args.output_folder = out_in or str(OUTPUT_DIR)

    args.interactive = True
    return resolve_paths(args)
