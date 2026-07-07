import os
import pickle
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[1]

# Modules referenced by pickled training checkpoints but not needed at inference.
_TRAINING_MODULE_STUBS = (
    'parse_config',
    'config',
    'configs',
    'utils.config',
    'utils.configs',
    'model.config',
    'base',
    'logger',
    'trainer',
)

def _make_stub_class(name):
    return type(name, (), {
        '__init__': lambda self, *a, **kw: None,
        '__repr__': lambda self: f'<stub {name}>',
    })


def _make_stub_module(mod_name):
    module = types.ModuleType(mod_name)

    def __getattr__(name):  # PEP 562: called for any missing attribute
        return _make_stub_class(name)

    module.__getattr__ = __getattr__
    return module


def _register_training_stubs():
    for mod_name in _TRAINING_MODULE_STUBS:
        existing = sys.modules.get(mod_name)
        if existing is None or not hasattr(existing, '__getattr__'):
            sys.modules[mod_name] = _make_stub_module(mod_name)


def _safe_torch_load(checkpoint_path, map_location):
    """Load a checkpoint without requiring the original training codebase."""
    load_kwargs = {'map_location': map_location}

    # PyTorch 2.0+: load tensors only when the file format allows it.
    try:
        return torch.load(checkpoint_path, weights_only=True, **load_kwargs)
    except TypeError:
        pass
    except Exception:
        pass

    _register_training_stubs()

    class SafeUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            try:
                return super().find_class(module, name)
            except (AttributeError, ModuleNotFoundError, KeyError):
                return type(
                    name,
                    (),
                    {'__init__': lambda self, *args, **kwargs: None},
                )

    class SafePickleModule:
        Unpickler = SafeUnpickler
        load = pickle.load
        loads = pickle.loads
        dump = pickle.dump
        dumps = pickle.dumps

    return torch.load(
        checkpoint_path,
        pickle_module=SafePickleModule,
        **load_kwargs,
    )


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ('state_dict', 'model_state_dict', 'model', 'net', 'weights'):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        tensor_items = {
            k: v for k, v in checkpoint.items()
            if isinstance(v, torch.Tensor)
        }
        if tensor_items:
            return tensor_items
        return checkpoint

    if isinstance(checkpoint, nn.Module):
        return checkpoint.state_dict()

    raise ValueError(
        'Unsupported checkpoint format. Expected a dict with a state_dict key '
        'or a raw state_dict mapping.'
    )


def _clean_state_dict(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key.startswith('module.'):
            key = key[7:]
        cleaned[key] = value
    return cleaned


def _ensure_import_paths():
    """Ensure project root (and DSTFN-E2V) are importable."""
    root = str(ROOT_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)

    # Folder name contains a hyphen, so it cannot be a normal Python package.
    dstfn_path = str(ROOT_DIR / 'DSTFN-E2V')
    if dstfn_path not in sys.path:
        sys.path.insert(0, dstfn_path)


class InferenceModelAdapter(nn.Module):
    """Wraps each architecture behind a common (evs, prev_image, states) API."""

    def __init__(self, core, method):
        super().__init__()
        self.core = core
        self.method = method
        self.uses_prev_image = method == 'dstfn-e2v'

    def reset_states(self):
        if hasattr(self.core, 'reset_states'):
            self.core.reset_states()

    def forward(self, event_tensor, prev_image=None, states=None):
        if self.method == 'dstfn-e2v':
            if prev_image is None:
                _, _, height, width = event_tensor.shape
                prev_image = torch.zeros(
                    (1, 1, height, width),
                    dtype=torch.float32,
                    device=event_tensor.device,
                )
            image, states = self.core(event_tensor, prev_image, states)
            return image, image.detach(), states

        if self.method == 'mswt':
            if states is not None:
                self.core.states = states
            image = self.core.func(event_tensor)
            return image, None, self.core._states

        if self.method == 'wavee2vid':
            image, states = self.core(event_tensor, states)
            return image, None, states

        raise RuntimeError(f'Unsupported method in adapter: {self.method}')


def build_dstfn_model(num_bins=5):
    _ensure_import_paths()
    from models.dsftn_e2v.three_layer_model_latest.main import UNetmain

    return InferenceModelAdapter(UNetmain(num_bins=num_bins), 'dstfn-e2v')


def build_mswt_model(num_bins=5):
    _ensure_import_paths()
    from models.MSWT.u_trans import mls_tpa

    return InferenceModelAdapter(mls_tpa(num_bins=num_bins, norm=None), 'mswt')


def build_wavee2vid_model(num_bins=5):
    _ensure_import_paths()
    from models.WaveE2VID.model import WaveE2VID

    return InferenceModelAdapter(WaveE2VID(), 'wavee2vid')


MODEL_BUILDERS = {
    'dstfn-e2v': build_dstfn_model,
    'mswt': build_mswt_model,
    'wavee2vid': build_wavee2vid_model,
}


def _checkpoint_basename(checkpoint_path):
    name = os.path.basename(checkpoint_path)
    for ext in ('.pth.tar', '.pth', '.pt', '.ckpt'):
        if name.endswith(ext):
            return name[: -len(ext)]
    return os.path.splitext(name)[0]


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = _safe_torch_load(checkpoint_path, device)
    state_dict = _clean_state_dict(_extract_state_dict(checkpoint))

    load_targets = [model, getattr(model, 'core', None)]
    last_error = None
    for target in load_targets:
        if target is None:
            continue
        try:
            target.load_state_dict(state_dict, strict=True)
            return _checkpoint_basename(checkpoint_path)
        except RuntimeError as exc:
            last_error = exc

    raise RuntimeError(
        f'Failed to load checkpoint "{checkpoint_path}". '
        f'Last error: {last_error}'
    )


def create_model(method, num_bins, checkpoint_path, device):
    method = method.lower()
    if method not in MODEL_BUILDERS:
        raise ValueError(f"Unsupported method: {method}")

    model = MODEL_BUILDERS[method](num_bins=num_bins)
    model_name = load_checkpoint(model, checkpoint_path, device)
    model.to(device)
    model.eval()
    return model, model_name
