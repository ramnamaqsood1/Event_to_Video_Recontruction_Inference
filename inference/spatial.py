"""Spatial padding helpers for wavelet-based reconstruction models."""

import torch

from utils.image_process import CropParameters, crop_spatial, pad_chw_tensor

# Number of stride-2 DWT stages in each architecture.
DWT_STAGES = {
    'mswt': 3,
    'wavee2vid': 2,
}


def needs_wavelet_padding(method):
    return method in DWT_STAGES


def build_crop_params(method, height, width):
    stages = DWT_STAGES.get(method)
    if stages is None:
        return None
    return CropParameters(width=width, height=height, num_encoders=stages)


def maybe_log_padding(crop_params, height, width, method):
    if crop_params is None:
        return
    stages = DWT_STAGES.get(method, '?')
    if (
        crop_params.height_crop_size != height
        or crop_params.width_crop_size != width
    ):
        print(
            f'Padding event tensors from {height}x{width} to '
            f'{crop_params.height_crop_size}x{crop_params.width_crop_size} '
            f'({stages} DWT stages require divisibility by 2^{stages})'
        )


def pad_event_voxel(voxel, crop_params):
    if crop_params is None:
        return voxel
    tensor = torch.from_numpy(voxel).float() if not torch.is_tensor(voxel) else voxel.float()
    return pad_chw_tensor(tensor, crop_params).cpu().numpy()


def crop_model_output(prediction, crop_params):
    if crop_params is None:
        return prediction
    return crop_spatial(prediction, crop_params)
