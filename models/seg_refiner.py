import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import ndimage


class NoiseFilterModule(nn.Module):
    def __init__(self, min_connected_area=30, connectivity_radius=5):
        super().__init__()
        self.min_connected_area = min_connected_area
        self.connectivity_radius = connectivity_radius

    def forward(self, pred_mask, confidence_map=None):
        batch_size = pred_mask.shape[0]
        cleaned_masks = []

        for i in range(batch_size):
            mask_single = pred_mask[i]  # [1, H, W]

            if confidence_map is not None:
                if len(confidence_map[i].shape) == 3:
                    conf_single = confidence_map[i].squeeze(0)
                else:
                    conf_single = confidence_map[i]

                binary_mask = (mask_single > 0.5).float()
                binary_mask = binary_mask * (conf_single > 0.3).float().unsqueeze(0)
            else:
                binary_mask = (mask_single > 0.5).float()

            mask_np = binary_mask.squeeze().cpu().numpy()  # [H, W]

            labeled_mask, num_features = ndimage.label(mask_np)

            cleaned_mask = np.zeros_like(mask_np)

            for label in range(1, num_features + 1):
                component_mask = (labeled_mask == label)
                area = np.sum(component_mask)

                if area < self.min_connected_area:
                    if self._is_isolated_component(component_mask, labeled_mask, label):
                        continue

                cleaned_mask[component_mask] = 1.0

            cleaned_mask_tensor = torch.from_numpy(cleaned_mask).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
            cleaned_masks.append(cleaned_mask_tensor)

        return torch.cat(cleaned_masks, dim=0).to(pred_mask.device)

    def _is_isolated_component(self, component_mask, labeled_mask, current_label):
        dilated_component = ndimage.binary_dilation(
            component_mask, structure=np.ones((self.connectivity_radius, self.connectivity_radius))
        )
        connected_labels = set()
        for label in range(1, np.max(labeled_mask) + 1):
            if label == current_label:
                continue
            other_component = (labeled_mask == label)
            if np.any(dilated_component & other_component):
                connected_labels.add(label)

        if len(connected_labels) == 0:
            return True

        all_small = True
        for label in connected_labels:
            other_area = np.sum(labeled_mask == label)
            if other_area >= self.min_connected_area:
                all_small = False
                break

        return all_small


class SegRefiner(nn.Module):
    def __init__(self, base_unet: nn.Module, timesteps: int = 16, beta_schedule: str = "linear",
                 enable_noise_filter: bool = True, noise_filter_params: dict = None):
        super().__init__()

        self.timesteps = timesteps
        self.base_unet = base_unet
        self.enable_noise_filter = enable_noise_filter

        if enable_noise_filter:
            filter_params = noise_filter_params or {}
            self.noise_filter = NoiseFilterModule(
                min_connected_area=filter_params.get('min_connected_area', 30),
                connectivity_radius=filter_params.get('connectivity_radius', 5)
            )

        if beta_schedule == "linear":
            beta_start, beta_end = 0.001, 0.02
            self.beta = torch.linspace(beta_start, beta_end, timesteps)
        else:
            raise ValueError(f"Unsupported beta schedule: {beta_schedule}")
        self.beta_bar = torch.cumprod(1 - self.beta + 1e-8, dim=0)

        self.lambda_A = nn.Parameter(torch.tensor(1.5))
        self.eta_H = nn.Parameter(torch.tensor(0.5))
        self.tau_b = nn.Parameter(torch.tensor(0.2))
        self.tau_h = nn.Parameter(torch.tensor(0.7))
        self.alpha = nn.Parameter(torch.tensor(2.0))

        self.dilate_kernel = torch.tensor([
            [1, 1, 1],
            [1, 1, 1],
            [1, 1, 1]
        ], dtype=torch.float32).reshape(1, 1, 3, 3)

    def _sobel_gradient(self, mask: torch.Tensor) -> torch.Tensor:
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               device=mask.device, dtype=torch.float32).reshape(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               device=mask.device, dtype=torch.float32).reshape(1, 1, 3, 3)

        grad_x = F.conv2d(mask, sobel_x, padding=1)
        grad_y = F.conv2d(mask, sobel_y, padding=1)
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        return grad_mag / (grad_mag.max() + 1e-8)  # (B,1,H,W)

    def _morphological_close(self, mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
        kernel = torch.ones(1, 1, kernel_size, kernel_size,
                            device=mask.device, dtype=torch.float32)
        dilated = F.conv2d(mask, kernel, padding=kernel_size // 2)
        dilated = (dilated > 0).float()
        eroded = F.conv2d(dilated, kernel, padding=kernel_size // 2)
        return (eroded > 0).float()  # (B,1,H,W)

    def _distance_transform(self, mask: torch.Tensor) -> torch.Tensor:
        B, C, H, W = mask.shape
        device = mask.device
        assert C == 1, f"{C}"

        dist = torch.where(mask == 1,
                           torch.tensor(0.0, device=device),
                           torch.tensor(1e6, device=device))  # (B,1,H,W)

        kernel = self.dilate_kernel.to(device)

        max_iter = int(torch.sqrt(torch.tensor(H ** 2 + W ** 2, device=device))) + 1
        for _ in range(max_iter):
            dilated = F.conv2d(dist, kernel, padding=1, groups=1)
            dist = torch.min(dist, dilated + 1.0)

        dist = torch.sqrt(dist)
        return dist / (dist.max() + 1e-8)

    def compute_boundary_attention(self, m_prev: torch.Tensor) -> torch.Tensor:
        grad_mag = self._sobel_gradient(m_prev)  # (B,1,H,W)
        edge_mask = (grad_mag > 0.2).float()
        dilated_edge = F.max_pool2d(edge_mask, kernel_size=7, stride=1, padding=3)
        return torch.sigmoid(grad_mag / self.tau_b) * dilated_edge  # (B,1,H,W)

    def compute_hole_attention(self, m_prev: torch.Tensor) -> torch.Tensor:
        closed = self._morphological_close(m_prev)  # (B,1,H,W)
        hole_mask = (m_prev - closed) > 0.5
        hole_mask = hole_mask.float()  # (B,1,H,W)

        dist_in = self._distance_transform(hole_mask)
        dist_out = self._distance_transform(1.0 - hole_mask)
        return torch.sigmoid((dist_in - dist_out) / self.tau_h) * hole_mask  # (B,1,H,W)

    def compute_reverse_transition_matrix(self, confidence: torch.Tensor, m_prev: torch.Tensor,
                                          beta_bar_t_minus_1: float, beta_bar_t: float) -> torch.Tensor:
        B, H_conf, W_conf = confidence.shape
        B_m, C_m, H_m, W_m = m_prev.shape
        assert B == B_m and H_conf == H_m and W_conf == W_m, \
            f"confidence({confidence.shape}) vs m_prev({m_prev.shape})"
        assert C_m == 1, f"{C_m}"

        device = confidence.device
        epsilon = 1e-8

        B_attn = self.compute_boundary_attention(m_prev).squeeze(1)  # (B,H,W)
        H_attn = self.compute_hole_attention(m_prev).squeeze(1)  # (B,H,W)
        A = 1.0 + self.lambda_A * (B_attn + self.eta_H * H_attn)  # (B,H,W)

        grad_m = self._sobel_gradient(m_prev).squeeze(1)  # (B,H,W)
        dist_m = self._distance_transform(m_prev).squeeze(1)  # (B,H,W)
        R = torch.sigmoid(self.alpha * (grad_m + dist_m))  # (B,H,W)

        p0 = confidence  # (B,H,W)
        beta_prev = torch.tensor(beta_bar_t_minus_1, device=device)
        beta_curr = torch.tensor(beta_bar_t, device=device)

        numerator_p01 = p0 * (beta_prev - beta_curr) * R
        numerator_p11 = 1 - p0 * beta_prev * R
        denominator = 1 - p0 * beta_curr * A + epsilon

        p01 = numerator_p01 / denominator
        p11 = numerator_p11 / denominator
        p00 = 1 - p01
        p10 = 1 - p11

        transition_matrix = torch.stack([
            torch.stack([p00, p01], dim=-1),
            torch.stack([p10, p11], dim=-1)
        ], dim=-2)

        assert transition_matrix.shape == (B, H_m, W_m, 2, 2), \
            f"{transition_matrix.shape}"
        return transition_matrix

    def predict_fine_mask(self, image: torch.Tensor, current_mask: torch.Tensor, timestep: torch.Tensor):
        x = image
        features = self.base_unet(x)
        predicted_fine = features[:, 0:1, :, :]
        confidence = features[:, 1, :, :].squeeze(1)
        return predicted_fine, confidence

    def sample_next_state(self, current_state: torch.Tensor, transition_matrix: torch.Tensor):
        B, C, H, W = current_state.shape
        assert C == 2 and transition_matrix.shape == (B, H, W, 2, 2), \
            f"{current_state.shape} / {transition_matrix.shape}"

        current_state_reshaped = current_state.permute(0, 2, 3, 1).unsqueeze(-2)  # (B,H,W,1,2)
        transition_prob = torch.matmul(current_state_reshaped, transition_matrix).squeeze(-2)  # (B,H,W,2)
        transition_prob = transition_prob.permute(0, 3, 1, 2)  # (B,2,H,W)

        next_state_idx = (transition_prob[:, 1] > 0.5).float()  # (B,H,W)
        next_state = torch.zeros_like(current_state)
        next_state[:, 0] = next_state_idx
        next_state[:, 1] = 1 - next_state_idx
        return next_state

    def update_mask(self, current_mask: torch.Tensor, predicted_fine_mask: torch.Tensor, next_state: torch.Tensor):
        fine_mask = next_state[:, 0:1] * predicted_fine_mask
        coarse_mask = next_state[:, 1:2] * current_mask
        return fine_mask + coarse_mask

    def forward(self, image: torch.Tensor, coarse_mask: torch.Tensor):
        B, _, H, W = image.shape
        device = image.device
        beta_bar = self.beta_bar.to(device)

        current_state = torch.zeros(B, 2, H, W, device=device)
        current_state[:, 1] = 1.0
        current_mask = coarse_mask

        for t in range(self.timesteps, 0, -1):
            t_idx = t - 1 if (t - 1) < len(beta_bar) else len(beta_bar) - 1
            timestep_tensor = torch.full((B,), t, dtype=torch.long, device=device)

            predicted_fine, _ = self.predict_fine_mask(image, current_mask, timestep_tensor)

            prev_beta = beta_bar[t_idx - 1].item() if t_idx > 0 else beta_bar[0].item()
            curr_beta = beta_bar[t_idx].item()
            P = self.compute_reverse_transition_matrix(_, current_mask, prev_beta, curr_beta)
            next_state = self.sample_next_state(current_state, P)
            current_mask = self.update_mask(current_mask, predicted_fine, next_state)
            current_state = next_state

            del P, next_state, predicted_fine

        return current_mask

    def forward_with_aux(self, image: torch.Tensor, coarse_mask: torch.Tensor, apply_noise_filter: bool = False):
        B, _, H, W = image.shape
        device = image.device
        beta_bar = self.beta_bar.to(device)

        current_state = torch.zeros(B, 2, H, W, device=device)
        current_state[:, 1] = 1.0
        current_mask = coarse_mask
        last_confidence = None

        for t in range(self.timesteps, 0, -1):
            t_idx = t - 1 if (t - 1) < len(beta_bar) else len(beta_bar) - 1
            timestep_tensor = torch.full((B,), t, dtype=torch.long, device=device)

            predicted_fine, confidence = self.predict_fine_mask(image, current_mask, timestep_tensor)

            if confidence.dim() == 4:
                confidence = confidence.squeeze(1)

            if t == 1:
                last_confidence = confidence

            prev_beta = beta_bar[t_idx - 1].item() if t_idx > 0 else beta_bar[0].item()
            curr_beta = beta_bar[t_idx].item()
            P = self.compute_reverse_transition_matrix(confidence, current_mask, prev_beta, curr_beta)
            next_state = self.sample_next_state(current_state, P)
            current_mask = self.update_mask(current_mask, predicted_fine, next_state)
            current_state = next_state

        return current_mask, last_confidence

    def post_process(self, image: torch.Tensor, coarse_mask: torch.Tensor):
        with torch.no_grad():
            if self.enable_noise_filter and hasattr(self, 'noise_filter'):
                final_mask, confidence = self.forward_with_aux(
                    image, coarse_mask, apply_noise_filter=True
                )
            else:
                final_mask, confidence = self.forward_with_aux(
                    image, coarse_mask, apply_noise_filter=False
                )
            return final_mask, confidence