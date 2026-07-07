import os

import cv2
import numpy as np
import torch
import torch.nn as nn

from data_readers.video_readers import ImageReader
from inference.models import create_model
from inference.spatial import (
    build_crop_params,
    crop_model_output,
    maybe_log_padding,
    pad_event_voxel,
)
from utils.data_io import EvalWriter, ImageWriter
from utils.evaluate import PerceptualLoss, mse, psnr, ssim
from utils.image_process import normalize_image


class Reconstructor(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self.args = args
        self.device = device
        self.image_dim = args.image_dim
        self.test_data_name = args.test_data_name
        self.limit_num_events = args.num_events
        self.test_data_mode = args.test_data_mode
        self.num_load_frames = args.test_img_num
        self.compute_metrics = args.compute_metrics

        self.path_to_sequences = self._discover_sequences(args.path_to_test_data)
        self.model, self.model_name = create_model(
            args.method, args.num_bins, args.path_to_test_model, device
        )
        self.uses_prev_image = getattr(self.model, 'uses_prev_image', False)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Loaded {args.method} from {args.path_to_test_model}")
        print(f"Total parameters: {total_params:,}")

        if self.compute_metrics:
            self.lpips_fn = PerceptualLoss(net='vgg', device=device)

    def _discover_sequences(self, data_root):
        sequences = []
        for folder_name in os.listdir(data_root):
            full_path = os.path.join(data_root, folder_name)
            if os.path.isdir(full_path):
                sequences.append(full_path)
        sequences.sort()
        return sequences

    def _make_reader(self):
        return ImageReader(
            self.image_dim,
            num_bins=self.args.num_bins,
            is_with_events=True,
            time_unit=self.args.time_unit,
        )

    def evaluate(self, pred_image, gt_image):
        test_mse = mse(pred_image / 255.0, gt_image)
        test_psnr = psnr(pred_image / 255.0, gt_image)
        test_ssim = ssim(pred_image / 255.0, gt_image)
        pred = torch.from_numpy(pred_image / 255.0).float().to(self.device)
        gt = torch.from_numpy(gt_image).float().to(self.device)
        test_lpips = self.lpips_fn(pred, gt, normalize=True).item()
        return [test_mse, test_psnr, test_ssim, test_lpips]

    def _predict_window(self, evs, prev_image, states):
        pred_image, prev_image, states = self.model(evs, prev_image, states)
        if self.uses_prev_image:
            prev_image = pred_image.detach()
        return pred_image, prev_image, states

    def forward(self):
        with torch.no_grad():
            for path_to_sequence_folder in self.path_to_sequences:
                dataset_name = os.path.basename(path_to_sequence_folder.rstrip('/\\'))
                if self.test_data_name and dataset_name != self.test_data_name:
                    continue

                video_renderer = self._make_reader()
                video_renderer.initialize(path_to_sequence_folder, self.num_load_frames)
                if self.image_dim == [0, 0]:
                    self.image_dim = [video_renderer.height, video_renderer.width]

                crop_params = build_crop_params(
                    self.args.method,
                    video_renderer.height,
                    video_renderer.width,
                )
                maybe_log_padding(
                    crop_params, video_renderer.height, video_renderer.width, self.args.method
                )

                states = None
                prev_image = None
                if hasattr(self.model, 'reset_states'):
                    self.model.reset_states()

                image_writer = ImageWriter(self.args, self.model_name, dataset_name)
                eval_writer = EvalWriter(self.args, self.model_name, dataset_name)
                all_test_results = []
                frame_idx = 0

                print(
                    f"\nProcessing {dataset_name}: "
                    f"strategy={self.test_data_mode}, num_events={self.limit_num_events}"
                )

                while not video_renderer.ending:
                    events, gt_frame = video_renderer.update_event_frame_pack(
                        self.limit_num_events, self.test_data_mode
                    )

                    for evs in events:
                        evs = pad_event_voxel(evs, crop_params)
                        evs = torch.unsqueeze(torch.from_numpy(evs), axis=0).to(self.device)
                        pred_image, prev_image, states = self._predict_window(
                            evs, prev_image, states
                        )

                    pred_image = crop_model_output(pred_image.squeeze(), crop_params)
                    pred_image_numpy = pred_image.cpu().numpy()
                    pred_image_numpy = np.uint8(
                        cv2.normalize(pred_image_numpy, None, 0, 255, cv2.NORM_MINMAX)
                    )

                    gt_image_norm = normalize_image(torch.from_numpy(gt_frame).float())
                    gt_image_norm = gt_image_norm.squeeze().cpu().numpy()

                    image_writer(pred_image_numpy, frame_idx + 1)
                    if self.compute_metrics:
                        all_test_results.append(self.evaluate(pred_image_numpy, gt_image_norm))
                    frame_idx += 1

                if self.compute_metrics and all_test_results:
                    all_test_results = np.array(all_test_results)
                    mean_test_results = all_test_results.mean(0)
                    mean_results = [eval_writer.dataset_name] + list(
                        np.array(mean_test_results).round(4)
                    ) + [len(all_test_results)]
                    print(
                        f"\n{dataset_name}: MSE={mean_test_results[0]:.4f}, "
                        f"PSNR={mean_test_results[1]:.4f}, SSIM={mean_test_results[2]:.4f}, "
                        f"LPIPS={mean_test_results[3]:.4f} ({len(all_test_results)} frames)"
                    )
                    name_results = ['Dataset', 'MSE', 'PSNR', 'SSIM', 'LPIPS', 'N_frames']
                    eval_writer(name_results, mean_results)

                print(f"Saved reconstructions to: {image_writer.output_data_folder}")
