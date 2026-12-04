"""GRAFT: four-stage region-aware conditional diffusion.

One reverse step (t -> t-1) runs four U-Nets in sequence. Each stage shrinks
the support of the noise that is still present, following the four-region
mask M in {0, 1, 2, 3} built in `data.py`:

    stage 1   full noise            -> noise on M != 0     coarse, non-disease
    stage 2   noise on M != 0       -> noise on M >= 2      fine,   non-disease ROI
    stage 3   noise on M >= 2       -> noise on M == 3      coarse, disease
    stage 4   noise on M == 3       -> next noise level     fine,   disease ROI

Stages 2 and 4 -- the two that resolve QRS complexes -- carry the auxiliary
R-peak position and amplitude losses. Stages 1 and 3 are plain MSE against
the next stage's target state.

With n_T diffusion steps the number of function evaluations is 4 * n_T.
"""

import torch
import numpy as np
import torch.nn as nn
from typing import Dict


def ddpm_schedule(beta1: float, beta2: float, T: int) -> Dict[str, torch.Tensor]:
    """
    Returns pre-computed schedule for DDPM sampling, training process.
    """
    assert beta1 < beta2 < 1.0, "beta1 and beta2 must be in (0, 1)"

    beta_t = (beta2 - beta1) * torch.arange(0, T + 1, dtype=torch.float32) / T + beta1
    sqrt_beta_t = torch.sqrt(beta_t)
    alpha_t = 1 - beta_t
    log_alpha_t = torch.log(alpha_t)
    alphabar_t = torch.cumsum(log_alpha_t, dim=0).exp()

    sqrtab = torch.sqrt(alphabar_t)
    oneover_sqrta = 1 / torch.sqrt(alpha_t)

    sqrtmab = torch.sqrt(1 - alphabar_t)
    mab_over_sqrtmab_inv = (1 - alpha_t) / sqrtmab

    return {
        "alpha_t": alpha_t,  # \alpha_t
        "oneover_sqrta": oneover_sqrta,  # 1/\sqrt{\alpha_t}
        "sqrt_beta_t": sqrt_beta_t,  # \sqrt{\beta_t}
        "alphabar_t": alphabar_t,  # \bar{\alpha_t}
        "sqrtab": sqrtab,  # \sqrt{\bar{\alpha_t}}
        "sqrtmab": sqrtmab,  # \sqrt{1-\bar{\alpha_t}}
        "mab_over_sqrtmab": mab_over_sqrtmab_inv,  # (1-\alpha_t)/\sqrt{1-\bar{\alpha_t}}
        "beta_t": beta_t
    }


class GRAFT(nn.Module):
    """Generative Region-Aware Four-stage Translation."""

    def __init__(
        self,
        model1,
        model2,
        model3,
        model4,
        betas,
        n_T,
        criterion = nn.MSELoss(),
        position_loss_weight: float = 0.1,
        amplitude_loss_weight: float = 0.1,
    ):
        super(GRAFT, self).__init__()
        self.model1 = model1  # non-ROI & non-disease
        self.model2 = model2  # ROI     & non-disease
        self.model3 = model3  # non-ROI & disease
        self.model4 = model4  # ROI     & disease

        self.n_T = n_T
        self.eta = 0
        self.beta1 = betas[0]
        self.beta_diff = betas[1] - betas[0]
        ## register_buffer allows us to freely access these tensors by name. It helps device placement.
        for k, v in ddpm_schedule(self.beta1, self.beta1 + self.beta_diff, n_T).items():
            self.register_buffer(k, v)

        self.criterion = criterion
        self.position_loss_weight = position_loss_weight
        self.amplitude_loss_weight = amplitude_loss_weight

    def _r_peak_position_loss(self, x0_pred, x0_true, masking_array, mask_val):
        """Compare the energy centroid of each QRS segment.

        Within one ROI segment the centre of mass of x^2 stands in for the
        R-peak location; it is differentiable, unlike an argmax. Segments are
        aggregated with scatter_add, so there is no Python loop over beats.
        `local_pos` is the offset inside a segment, obtained with a cummax
        over the segment start markers.

        Args:
            x0_pred:       (B, 1, L) clean ECG recovered from the predicted noise.
            x0_true:       (B, 1, L) clean ECG.
            masking_array: (B, 1, L) four-region mask.
            mask_val:      ROI value to supervise (1 non-disease QRS, 3 disease QRS).

        Returns:
            (loss, stats)
        """
        # Cast up: under float16 autocast the 1e-8 epsilons underflow to 0 and
        # the divisions below produce NaN.
        x0_pred = x0_pred.float()
        x0_true = x0_true.float()

        B, C, L = x0_pred.shape
        device = x0_pred.device

        roi_mask = (masking_array == mask_val).squeeze(1)  # (B, L) bool

        if not roi_mask.any():
            stats = {'centers_pred': [], 'centers_true': [], 'energies': [], 'count': 0}
            return torch.tensor(0.0, device=device), stats

        roi_float = roi_mask.float()  # (B, L)
        positions = torch.arange(L, dtype=torch.float32, device=device)  # (L,)

        # Mark where each segment starts.
        prepend = torch.zeros(B, 1, device=device)
        start_marker = (torch.diff(roi_float, dim=1, prepend=prepend) > 0).float()  # (B, L)

        # positions is monotone, so a cummax over the masked starts fills each
        # sample with the position of its own segment start.
        start_positions = positions.unsqueeze(0) * start_marker           # (B, L)
        seg_start_filled, _ = torch.cummax(start_positions, dim=1)        # (B, L)
        local_pos = (positions.unsqueeze(0) - seg_start_filled) * roi_float  # (B, L)

        # Global segment ids, offset so batch elements do not collide.
        seg_id_local = torch.cumsum(start_marker, dim=1).long()           # (B, L) 1-indexed
        max_n_segs   = int(seg_id_local.max().item()) + 1
        batch_offset = (torch.arange(B, device=device) * max_n_segs).unsqueeze(1)  # (B, 1)

        b_idx, l_idx = roi_mask.nonzero(as_tuple=True)                    # (N_roi,)
        if b_idx.numel() == 0:
            stats = {'centers_pred': [], 'centers_true': [], 'energies': [], 'count': 0}
            return torch.tensor(0.0, device=device), stats

        seg_ids = seg_id_local[b_idx, l_idx] - 1 + batch_offset.squeeze(1)[b_idx]  # (N_roi,) 0-indexed
        lp      = local_pos[b_idx, l_idx]                                 # (N_roi,)
        p_sq    = x0_pred.squeeze(1)[b_idx, l_idx] ** 2                   # (N_roi,)
        t_sq    = x0_true.squeeze(1)[b_idx, l_idx] ** 2                   # (N_roi,)
        ones    = torch.ones(b_idx.numel(), device=device)

        max_sid = int(seg_ids.max().item()) + 1

        t_energy  = torch.zeros(max_sid, device=device).scatter_add(0, seg_ids, t_sq)
        p_energy  = torch.zeros(max_sid, device=device).scatter_add(0, seg_ids, p_sq)
        t_wpos    = torch.zeros(max_sid, device=device).scatter_add(0, seg_ids, t_sq * lp)
        p_wpos    = torch.zeros(max_sid, device=device).scatter_add(0, seg_ids, p_sq * lp)
        seg_len   = torch.zeros(max_sid, device=device).scatter_add(0, seg_ids, ones)

        # Skip degenerate segments: a centroid over one sample, or over a
        # segment with no real energy, carries no information.
        valid = (seg_len >= 2) & (t_energy > 1e-4)
        if not valid.any():
            stats = {'centers_pred': [], 'centers_true': [], 'energies': [], 'count': 0}
            return torch.tensor(0.0, device=device), stats

        t_center = t_wpos[valid] / (t_energy[valid] + 1e-8)
        p_center = p_wpos[valid] / (p_energy[valid] + 1e-8)
        loss     = ((p_center - t_center) ** 2).mean()

        count = int(valid.sum().item())
        stats = {
            'centers_pred': p_center.tolist(),
            'centers_true': t_center.tolist(),
            'energies':     p_energy[valid].tolist(),
            'count':        count,
        }
        return loss, stats

    def _r_peak_amplitude_loss(self, x0_pred, x0_true, masking_array, mask_val):
        """Compare the peak energy of each QRS segment.

        Segment maxima are taken with scatter_reduce(amax), so every R-peak is
        supervised individually rather than through a batch average. The error
        is measured in log1p space, which keeps a tall beat from dominating.

        Args:
            x0_pred:       (B, 1, L) clean ECG recovered from the predicted noise.
            x0_true:       (B, 1, L) clean ECG.
            masking_array: (B, 1, L) four-region mask.
            mask_val:      ROI value to supervise (1 non-disease QRS, 3 disease QRS).

        Returns:
            Scalar loss.
        """
        x0_pred = x0_pred.float()
        x0_true = x0_true.float()

        B, C, L = x0_pred.shape
        device = x0_pred.device

        roi_mask = (masking_array == mask_val).squeeze(1)  # (B, L) bool

        if not roi_mask.any():
            return torch.tensor(0.0, device=device)

        roi_float = roi_mask.float()  # (B, L)

        # Segment ids, exactly as in _r_peak_position_loss.
        prepend      = torch.zeros(B, 1, device=device)
        start_marker = (torch.diff(roi_float, dim=1, prepend=prepend) > 0).float()  # (B, L)
        seg_id_local = torch.cumsum(start_marker, dim=1).long()                     # (B, L) 1-indexed
        max_n_segs   = int(seg_id_local.max().item()) + 1
        batch_offset = (torch.arange(B, device=device) * max_n_segs).unsqueeze(1)  # (B, 1)

        b_idx, l_idx = roi_mask.nonzero(as_tuple=True)  # (N_roi,)
        if b_idx.numel() == 0:
            return torch.tensor(0.0, device=device)

        seg_ids = seg_id_local[b_idx, l_idx] - 1 + batch_offset.squeeze(1)[b_idx]  # (N_roi,) 0-indexed
        p_sq    = x0_pred.squeeze(1)[b_idx, l_idx] ** 2   # (N_roi,)
        t_sq    = x0_true.squeeze(1)[b_idx, l_idx] ** 2   # (N_roi,)
        ones    = torch.ones(b_idx.numel(), device=device)

        max_sid  = int(seg_ids.max().item()) + 1
        seg_len  = torch.zeros(max_sid, device=device).scatter_add(0, seg_ids, ones)

        pred_max = torch.zeros(max_sid, device=device)
        true_max = torch.zeros(max_sid, device=device)
        pred_max.scatter_reduce_(0, seg_ids, p_sq, reduce='amax', include_self=True)
        true_max.scatter_reduce_(0, seg_ids, t_sq, reduce='amax', include_self=True)

        valid = (seg_len >= 2) & (true_max > 1e-4)
        if not valid.any():
            return torch.tensor(0.0, device=device)

        loss = (torch.log1p(pred_max[valid]) - torch.log1p(true_max[valid])) ** 2
        return loss.mean()

    def create_noise_by_stage(self, masking_array):
        """Draw one noise field and restrict it to each stage's region.

        All five tensors come from the *same* draw, so the stages form a
        nested sequence of supports rather than independent noise fields:
        what stage k must remove is exactly what stage k-1 was asked to keep.

        Args:
            masking_array: (B, 1, L) four-region mask.

        Returns:
            dict of noise tensors keyed by the region each one covers.
        """
        full_noise = torch.randn_like(masking_array)

        mask_ne0 = (masking_array != 0).float()  # 1, 2, 3
        mask_eq1 = (masking_array == 1).float()  # ROI & non-disease
        mask_ge2 = (masking_array >= 2).float()  # 2, 3: disease
        mask_eq3 = (masking_array == 3).float()  # ROI & disease

        return {
            'full_noise': full_noise,
            'noise_mask_ne0': full_noise * mask_ne0,
            'noise_mask_eq1': full_noise * mask_eq1,
            'noise_mask_ge2': full_noise * mask_ge2,
            'noise_mask_eq3': full_noise * mask_eq3,
        }

    def forward(self, x=None, cond1=None, cond2=None, cond3=None, cond4=None,
                masking_array=None, mode="train", window_size=128*60):
        """
        Args:
            x: (B, 1, L) clean ECG (train mode only)
            cond1, cond2, cond3, cond4: PPG conditions
            masking_array: (B, 1, L) four-region mask (train mode only)
            mode: "train" or "sample"
            window_size: sequence length

        Returns (train):
            dict with loss_stage1..loss_stage4 and total_loss

        Returns (sample):
            generated_ecg: (B, 1, L)
        """

        if mode == "train":
            return self._train_forward(x, cond1, cond2, cond3, cond4, masking_array)
        else:
            return self._sample_forward(cond1, cond2, cond3, cond4, window_size)

    def _train_forward(self, x, cond1, cond2, cond3, cond4, masking_array):
        """Training forward pass."""

        _ts = torch.randint(1, self.n_T + 1, (x.shape[0],)).to(x.device)

        # Generate noise for all stages
        noise_dict = self.create_noise_by_stage(masking_array)

        # Stage 1: from fully noised input, predict the state whose noise is
        # confined to M != 0. Coarse localisation of the non-disease QRS
        # complexes and of the disease region.
        x_t_full = (
            self.sqrtab[_ts, None, None] * x
            + self.sqrtmab[_ts, None, None] * noise_dict['full_noise']
        )
        x_t_stage1_target = (
            self.sqrtab[_ts, None, None] * x
            + self.sqrtmab[_ts, None, None] * noise_dict['noise_mask_ne0']
        )
        pred_stage1, stage1_features = self.model1(x_t_full, cond1, _ts / self.n_T, return_features=True)
        loss_stage1 = self.criterion(pred_stage1.float(), x_t_stage1_target.float())

        # Stage 2: predict the noise on M == 1, i.e. resolve the non-disease
        # QRS complexes. Supervised additionally on R-peak position and
        # amplitude, which need the clean signal, so x0 is recovered first.
        x_t_stage2_input = x_t_stage1_target
        pred_noise_stage2 = self.model2(x_t_stage2_input, cond2, _ts / self.n_T, cross_features=stage1_features)
        x0_pred_s2 = (x_t_stage2_input.float() - self.sqrtmab[_ts, None, None].float() * pred_noise_stage2.float()) \
                     / (self.sqrtab[_ts, None, None].float() + 1e-6)
        x0_pred_s2 = x0_pred_s2.clamp(-10, 10)
        loss_stage2_pos, _ = self._r_peak_position_loss(x0_pred_s2, x, masking_array, mask_val=1)
        loss_stage2_amp    = self._r_peak_amplitude_loss(x0_pred_s2, x, masking_array, mask_val=1)
        loss_stage2 = (self.criterion(pred_noise_stage2, noise_dict['noise_mask_eq1'])
                       + self.position_loss_weight  * loss_stage2_pos
                       + self.amplitude_loss_weight * loss_stage2_amp)

        # Stage 3: coarse pass over the disease region, from noise on M >= 2
        # to noise on M == 3.
        #
        # The sampler re-injects sqrt(beta_t) * z after stage 2 (see
        # _sample_forward), so the same perturbation is mixed into the training
        # input here while the target stays clean. Otherwise model3 would meet
        # an input distribution at inference that it never saw during training.
        #
        # _ts == 1 is excluded: at t = 1, sqrt(beta_1) = 0.1417 is essentially
        # equal to the total noise scale sqrt(1 - abar_1) = 0.1421, so adding it
        # would double the noise of the final step. The sampler likewise skips
        # the injection at i == 1, so the two stay consistent.
        stage3_aug_noise = torch.randn_like(x) * (_ts > 1)[:, None, None].float()
        x_t_stage3_input = (
            self.sqrtab[_ts, None, None] * x
            + self.sqrtmab[_ts, None, None] * noise_dict['noise_mask_ge2']
            + self.sqrt_beta_t[_ts, None, None] * stage3_aug_noise
        )
        x_t_stage3_target = (
            self.sqrtab[_ts, None, None] * x
            + self.sqrtmab[_ts, None, None] * noise_dict['noise_mask_eq3']
        )
        pred_stage3, stage3_features = self.model3(x_t_stage3_input, cond3, _ts / self.n_T, return_features=True)
        loss_stage3 = self.criterion(pred_stage3.float(), x_t_stage3_target.float())

        # Stage 4: predict the noise on M == 3, i.e. resolve the QRS complexes
        # inside the disease interval. Same auxiliary losses as stage 2.
        x_t_stage4_input = x_t_stage3_target
        pred_noise_stage4 = self.model4(x_t_stage4_input, cond4, _ts / self.n_T, cross_features=stage3_features)
        x0_pred_s4 = (x_t_stage4_input.float() - self.sqrtmab[_ts, None, None].float() * pred_noise_stage4.float()) \
                     / (self.sqrtab[_ts, None, None].float() + 1e-6)
        x0_pred_s4 = x0_pred_s4.clamp(-10, 10)
        loss_stage4_pos, stats_stage4_pos = self._r_peak_position_loss(x0_pred_s4, x, masking_array, mask_val=3)
        loss_stage4_amp    = self._r_peak_amplitude_loss(x0_pred_s4, x, masking_array, mask_val=3)
        loss_stage4 = (self.criterion(pred_noise_stage4, noise_dict['noise_mask_eq3'])
                       + self.position_loss_weight  * loss_stage4_pos
                       + self.amplitude_loss_weight * loss_stage4_amp)

        total_loss = loss_stage1 + loss_stage2 + loss_stage3 + loss_stage4

        return {
            'loss_stage1':      loss_stage1,
            'loss_stage2':      loss_stage2,
            'loss_stage3':      loss_stage3,
            'loss_stage4':      loss_stage4,
            'total_loss':       total_loss,
            'loss_stage2_pos':  loss_stage2_pos,
            'loss_stage2_amp':  loss_stage2_amp,
            'loss_stage4_pos':  loss_stage4_pos,
            'loss_stage4_amp':  loss_stage4_amp,
        }

    def _sample_forward(self, cond1, cond2, cond3, cond4, window_size):
        """Sampling forward pass (sequential inference).

        One block of four stages consumes one timestep (t -> t-1). Stochastic
        noise is injected twice per block, at stage 2 and stage 4, and both
        injections match how the networks were trained:

            stage 2   sqrt(beta_t) * z2            == stage3_aug_noise above
            stage 4   sqrt(1 - abar_{t-1}) * z4    == model1's training input
                                                      at the next noise level
        """

        n_sample = cond1["down_conditions"][-1].shape[0]
        device = cond1["down_conditions"][-1].device

        # Start from random noise
        x_i = torch.randn(n_sample, 1, window_size).to(device)

        for i in range(self.n_T, 0, -1):
            t = torch.tensor(i / self.n_T, dtype=torch.float32, device=device).repeat(n_sample)
            # No injection on the last step, matching the _ts > 1 guard in training.
            z2 = torch.randn(n_sample, 1, window_size).to(device) if i > 1 else torch.zeros(n_sample, 1, window_size).to(device)
            z4 = torch.randn(n_sample, 1, window_size).to(device) if i > 1 else torch.zeros(n_sample, 1, window_size).to(device)

            # Stage 1: refine towards noise on M != 0.
            x_i, stage1_features = self.model1(x_i, cond1, t, return_features=True)

            # Stage 2: remove the noise on M == 1, conditioned on stage 1's
            # bottleneck features. This is a contraction of the noise support
            # ({1,2,3} -> {2,3}) within one noise level, not a timestep
            # transition, so the predicted noise is subtracted directly
            # instead of applying a DDPM reverse update:
            #     u2_t = u1_t - sqrt(1 - abar_t) * eps_hat2
            # The sqrt(beta_t) * z2 term that follows is the perturbation
            # model3 was trained to absorb.
            eps2 = self.model2(x_i, cond2, t, cross_features=stage1_features)
            x_i = x_i - self.sqrtmab[i] * eps2 + self.sqrt_beta_t[i] * z2

            # Stage 3: refine towards noise on M == 3.
            x_i, stage3_features = self.model3(x_i, cond3, t, return_features=True)

            # Stage 4: the only timestep transition in the block. Estimate x0
            # and re-noise it to the next level:
            #     x0_hat  = (x_t - sqrt(1 - abar_t) * eps_hat) / sqrt(abar_t)
            #     x_{t-1} = sqrt(abar_{t-1}) * x0_hat + sqrt(1 - abar_{t-1}) * z4
            # Using sqrt(beta_t) here instead would hand the next block's
            # model1 an input less noisy than its training distribution
            # (0.447 against 0.787 at t = 10).
            eps4 = self.model4(x_i, cond4, t, cross_features=stage3_features)
            x0_pred = (x_i - self.sqrtmab[i] * eps4) / (self.sqrtab[i] + 1e-6)
            x_i = self.sqrtab[i - 1] * x0_pred + self.sqrtmab[i - 1] * z4

        return x_i
