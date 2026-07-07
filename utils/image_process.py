'''Some '''

import numpy as np
import torch
from math import sqrt, ceil, floor
from torch.nn import ReflectionPad2d



def normalize_image(image):
    ''' For torch.tensor'''
    # images = torch.stack([item for item in sequence], dim=0)
    mini = np.percentile(torch.flatten(image), 1)
    maxi= np.percentile(torch.flatten(image), 99)
    image = (image - mini) / (maxi - mini + 1e-5)
    image = torch.clamp(image, 0, 1)
    return image

def optimal_crop_size(max_size, max_subsample_factor):
    """ Find the optimal crop size for a given max_size and subsample_factor.
        The optimal crop size is the smallest integer which is greater or equal than max_size,
        while being divisible by 2^max_subsample_factor.
    """
    crop_size = int(pow(2, max_subsample_factor) * ceil(max_size / pow(2, max_subsample_factor)))
    return crop_size


class CropParameters:
    """ Helper class to compute and store useful parameters for pre-processing and post-processing
        of images in and out of E2VID.
        Pre-processing: finding the best image size for the network, and padding the input image with zeros
        Post-processing: Crop the output image back to the original image size
    """

    def __init__(self, width, height, num_encoders):

        self.height = height
        self.width = width
        self.num_encoders = num_encoders
        self.width_crop_size = optimal_crop_size(self.width, num_encoders)
        self.height_crop_size = optimal_crop_size(self.height, num_encoders)

        self.padding_top = ceil(0.5 * (self.height_crop_size - self.height))
        self.padding_bottom = floor(0.5 * (self.height_crop_size - self.height))
        self.padding_left = ceil(0.5 * (self.width_crop_size - self.width))
        self.padding_right = floor(0.5 * (self.width_crop_size - self.width))
        self.pad = ReflectionPad2d((self.padding_left, self.padding_right, self.padding_top, self.padding_bottom))

        self.cx = floor(self.width_crop_size / 2)
        self.cy = floor(self.height_crop_size / 2)

        self.ix0 = self.cx - floor(self.width / 2)
        self.ix1 = self.cx + ceil(self.width / 2)
        self.iy0 = self.cy - floor(self.height / 2)
        self.iy1 = self.cy + ceil(self.height / 2)

    def crop(self, img):
        """Crop a BCHW tensor back to the original spatial size."""
        return img[..., self.iy0:self.iy1, self.ix0:self.ix1]


def pad_chw_tensor(tensor, crop_params):
    """Pad a CHW tensor to the network-compatible spatial size."""
    if tensor.ndim == 3:
        return crop_params.pad(tensor.unsqueeze(0)).squeeze(0)
    if tensor.ndim == 4:
        return crop_params.pad(tensor)
    raise ValueError(f'Expected CHW or BCHW tensor, got shape {tuple(tensor.shape)}')


def crop_spatial(tensor, crop_params):
    """Crop a HW/CHW/BCHW tensor back to the original spatial size."""
    if tensor.ndim == 2:
        return tensor[crop_params.iy0:crop_params.iy1, crop_params.ix0:crop_params.ix1]
    if tensor.ndim == 3:
        return tensor[:, crop_params.iy0:crop_params.iy1, crop_params.ix0:crop_params.ix1]
    if tensor.ndim == 4:
        return crop_params.crop(tensor)
    raise ValueError(f'Unsupported tensor rank for cropping: {tensor.ndim}')

