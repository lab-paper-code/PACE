"""Load a trained GRAFT checkpoint and generate ECG from PPG."""

import argparse

import torch
import numpy as np
from model import DiffusionUNetCrossAttention, ConditionNet
from diffusion import GRAFT
from data import get_datasets
from torch.utils.data import DataLoader


def load_trained_model(checkpoint_path, epoch, device="cuda:0", num_heads=8, nT=10):
    """Rebuild the model and load the weights of one epoch.

    The architecture must be constructed exactly as in train.py -- in
    particular use_cross_stage on stages 2 and 4 -- or the state dict will not
    match.

    Args:
        checkpoint_path: directory holding checkpoint_epoch*.pth.
        epoch: epoch number to load.
        device: torch device.
        num_heads: attention heads.
        nT: diffusion steps.

    Returns:
        (graft, conditioning_network1, ..., conditioning_network4), all in eval mode.
    """

    graft = GRAFT(
        model1=DiffusionUNetCrossAttention(1, num_heads=num_heads),
        model2=DiffusionUNetCrossAttention(1, num_heads=num_heads, use_cross_stage=True),
        model3=DiffusionUNetCrossAttention(1, num_heads=num_heads),
        model4=DiffusionUNetCrossAttention(1, num_heads=num_heads, use_cross_stage=True),
        betas=(1e-4, 0.2),
        n_T=nT
    ).to(device)

    conditioning_network1 = ConditionNet(in_channels=1).to(device)
    conditioning_network2 = ConditionNet(in_channels=1).to(device)
    conditioning_network3 = ConditionNet(in_channels=1).to(device)
    conditioning_network4 = ConditionNet(in_channels=1).to(device)

    ckpt = torch.load(f"{checkpoint_path}/checkpoint_epoch{epoch}.pth", map_location=device)

    graft.load_state_dict(ckpt["graft"])
    conditioning_network1.load_state_dict(ckpt["cond_net1"])
    conditioning_network2.load_state_dict(ckpt["cond_net2"])
    conditioning_network3.load_state_dict(ckpt["cond_net3"])
    conditioning_network4.load_state_dict(ckpt["cond_net4"])

    graft.eval()
    conditioning_network1.eval()
    conditioning_network2.eval()
    conditioning_network3.eval()
    conditioning_network4.eval()

    print(f"Loaded checkpoint (epoch {epoch})")

    return graft, conditioning_network1, conditioning_network2, conditioning_network3, conditioning_network4


def generate_ecg_from_ppg(graft, conditioning_network1, conditioning_network2,
                          conditioning_network3, conditioning_network4,
                          ppg_signal, device="cuda:0", window_size=None):
    """Generate an ECG window from a PPG window.

    Note that no mask is needed at inference: the four-region mask supervises
    training only, and the sampler runs the four stages unconditionally on it.

    Args:
        graft: loaded GRAFT model.
        conditioning_network1..4: the four condition networks.
        ppg_signal: (L,), (B, L) or (B, 1, L) tensor.
        device: torch device.
        window_size: sequence length; defaults to the PPG length.

    Returns:
        (B, 1, L) generated ECG.
    """

    with torch.no_grad():
        if len(ppg_signal.shape) == 1:
            ppg_signal = ppg_signal.unsqueeze(0).unsqueeze(0)  # (1, 1, L)
        elif len(ppg_signal.shape) == 2:
            ppg_signal = ppg_signal.unsqueeze(1)               # (B, 1, L)

        ppg_signal = ppg_signal.float().to(device)

        if window_size is None:
            window_size = ppg_signal.shape[-1]

        ppg_conditions1 = conditioning_network1(ppg_signal)
        ppg_conditions2 = conditioning_network2(ppg_signal)
        ppg_conditions3 = conditioning_network3(ppg_signal)
        ppg_conditions4 = conditioning_network4(ppg_signal)

        generated_ecg = graft(
            cond1=ppg_conditions1,
            cond2=ppg_conditions2,
            cond3=ppg_conditions3,
            cond4=ppg_conditions4,
            mode="sample",
            window_size=window_size
        )

    return generated_ecg


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Load a checkpoint and generate one window.")
    ap.add_argument("--checkpoint", required=True, help="directory holding checkpoint_epoch*.pth")
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--data-dir", required=True, help="dataset directory")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    graft, cond_net1, cond_net2, cond_net3, cond_net4 = load_trained_model(
        checkpoint_path=args.checkpoint,
        epoch=args.epoch,
        device=args.device,
        num_heads=8,
        nT=10
    )

    _, dataset_test = get_datasets(data_dir=args.data_dir)
    test_dataloader = DataLoader(dataset_test, batch_size=1, shuffle=False)

    for y_ecg, x_ppg, masking_array in test_dataloader:
        print(f"PPG shape: {x_ppg.shape}")
        print(f"ECG shape: {y_ecg.shape}")

        generated_ecg = generate_ecg_from_ppg(graft, cond_net1, cond_net2, cond_net3, cond_net4,
                                              x_ppg, args.device)
        generated_ecg_np = generated_ecg.cpu().numpy()

        print(f"generated ECG shape: {generated_ecg.shape}")
        print(f"  min {generated_ecg_np.min():.4f}  max {generated_ecg_np.max():.4f}")
        break
