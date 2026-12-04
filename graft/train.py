"""Train GRAFT.

    python train.py --config ../configs/sdb.json

Everything that changes between experiments lives in the JSON; the model code
is the same for every run. The defaults below are overwritten by whatever keys
the JSON contains.

Single GPU
    set "device_ids": null and "device": "cuda:0".

Multi GPU (DDP)
    set "device_ids": [0, 1] and launch with
        torchrun --nproc_per_node=2 train.py --config ../configs/sdb.json
    "batch_size" is then the per-GPU batch.

Gradient checkpointing ("use_checkpoint") trades speed for memory. It is on by
default for the single-GPU setting and should be off under DDP.
"""

import json
import argparse
import os
import sys
import datetime
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'

import random
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import glob
from tqdm import tqdm
from model import DiffusionUNetCrossAttention, ConditionNet
from diffusion import GRAFT
from data import get_datasets
from lr_scheduler import CosineAnnealingLRWarmup
from torch.utils.data import DataLoader


def set_deterministic(seed, strict=False):
    """Fix the seeds.

    strict=False (default): seeds only, cudnn.benchmark stays on -- faster.
    strict=True: cudnn.deterministic, benchmark off -- slower, fully reproducible.
    """
    if seed is not None:
        print(f"Seed = {seed}, strict_deterministic = {strict}")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if strict:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True


def find_latest_checkpoint(path):
    """Return (file, epoch) of the most recent checkpoint, or (None, -1)."""
    ckpt_files = glob.glob(os.path.join(path, "checkpoint_epoch*.pth"))
    if not ckpt_files:
        return None, -1
    epochs = []
    for f in ckpt_files:
        try:
            ep = int(os.path.basename(f).replace("checkpoint_epoch", "").replace(".pth", ""))
            epochs.append((ep, f))
        except ValueError:
            continue
    if not epochs:
        return None, -1
    epochs.sort(key=lambda x: x[0])
    latest_ep, latest_file = epochs[-1]
    return latest_file, latest_ep


def get_state_dict(model):
    """state_dict of the bare module, whether or not it is wrapped in DDP."""
    if isinstance(model, (nn.DataParallel, DDP)):
        return model.module.state_dict()
    return model.state_dict()


def train_graft(config):

    # ---- DDP / single GPU ------------------------------------------------
    device_ids    = config.get("device_ids", None)
    use_ddp       = device_ids is not None and len(device_ids) > 1
    use_checkpoint = config.get("use_checkpoint", False)

    if use_ddp:
        rank       = int(os.environ.get("LOCAL_RANK", 0))
        world_size = len(device_ids)
        device     = f"cuda:{device_ids[rank]}"
        torch.cuda.set_device(device)
        dist.init_process_group(backend="nccl", device_id=torch.device(device))
    else:
        rank       = 0
        world_size = 1
        device     = config["device"]
        torch.cuda.set_device(device)

    is_main = (rank == 0)
    set_deterministic(31, strict=config.get("strict_deterministic", False))

    n_epoch     = config["n_epoch"]
    batch_size  = config["batch_size"]   # DDP: per GPU | single: total
    nT          = config["nT"]
    num_heads   = config["attention_heads"]
    alpha1      = config["alpha1"]
    alpha2      = config["alpha2"]
    alpha3      = config["alpha3"]
    alpha4      = config["alpha4"]
    PATH        = config["PATH"]
    resume      = config.get("resume", None)
    num_workers = config.get("num_workers", 8)

    dataset_train, _ = get_datasets(
        data_dir=config["data_dir"],
        window_size=config.get("window_size", 4),
    )

    if use_ddp:
        sampler    = DistributedSampler(dataset_train, num_replicas=world_size, rank=rank, shuffle=True, seed=31)
        dataloader = DataLoader(dataset_train, batch_size=batch_size, sampler=sampler, num_workers=num_workers, persistent_workers=True, pin_memory=True, prefetch_factor=4)
    else:
        dataloader = DataLoader(dataset_train, batch_size=batch_size, shuffle=True, num_workers=num_workers, persistent_workers=True, pin_memory=True, prefetch_factor=4)

    # Stages 2 and 4 read the preceding stage's bottleneck features, so only
    # they are built with use_cross_stage.
    graft = GRAFT(
        model1=DiffusionUNetCrossAttention(1, num_heads=num_heads, use_checkpoint=use_checkpoint),
        model2=DiffusionUNetCrossAttention(1, num_heads=num_heads, use_cross_stage=True, use_checkpoint=use_checkpoint),
        model3=DiffusionUNetCrossAttention(1, num_heads=num_heads, use_checkpoint=use_checkpoint),
        model4=DiffusionUNetCrossAttention(1, num_heads=num_heads, use_cross_stage=True, use_checkpoint=use_checkpoint),
        betas=(1e-4, 0.2),
        n_T=nT,
        position_loss_weight=config.get("position_loss_weight", 0.1),
        amplitude_loss_weight=config.get("amplitude_loss_weight", 0.1),
    )

    # One ConditionNet per stage: each stage needs the PPG framed for its own
    # region, so the four do not share weights.
    Conditioning_network1 = ConditionNet(in_channels=1, use_checkpoint=use_checkpoint).to(device)
    Conditioning_network2 = ConditionNet(in_channels=1, use_checkpoint=use_checkpoint).to(device)
    Conditioning_network3 = ConditionNet(in_channels=1, use_checkpoint=use_checkpoint).to(device)
    Conditioning_network4 = ConditionNet(in_channels=1, use_checkpoint=use_checkpoint).to(device)
    graft.to(device)

    optim     = torch.optim.AdamW([*graft.parameters(), *Conditioning_network1.parameters(), *Conditioning_network2.parameters(), *Conditioning_network3.parameters(), *Conditioning_network4.parameters()], lr=1e-4)
    # T_max is the schedule length, T_warmup the warm-up part of it.
    scheduler = CosineAnnealingLRWarmup(
        optim,
        T_max=config.get("T_max", n_epoch),
        T_warmup=config.get("T_warmup", 2))

    # ---- Resume ----------------------------------------------------------
    start_epoch = 0
    if is_main:
        os.makedirs(PATH, exist_ok=True)
    if use_ddp:
        dist.barrier()  # let rank 0 create the directory first

    if resume == "auto":
        ckpt_file, last_epoch = find_latest_checkpoint(PATH)
        if ckpt_file is not None:
            resume = last_epoch
            if is_main:
                print(f"[Resume] found checkpoint at epoch {resume}")
        else:
            resume = None
            if is_main:
                print("[Resume] no checkpoint found, training from scratch")
    elif isinstance(resume, int):
        ckpt_file = os.path.join(PATH, f"checkpoint_epoch{resume}.pth")
        if not os.path.exists(ckpt_file):
            raise FileNotFoundError(f"[Resume] checkpoint not found: {ckpt_file}")

    if resume is not None:
        ckpt_file = os.path.join(PATH, f"checkpoint_epoch{resume}.pth")
        ckpt = torch.load(ckpt_file, map_location=device)
        graft.load_state_dict(ckpt["graft"])
        Conditioning_network1.load_state_dict(ckpt["cond_net1"])
        Conditioning_network2.load_state_dict(ckpt["cond_net2"])
        Conditioning_network3.load_state_dict(ckpt["cond_net3"])
        Conditioning_network4.load_state_dict(ckpt["cond_net4"])
        optim.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        if is_main:
            print(f"[Resume] resuming from epoch {start_epoch}\n")
    else:
        if is_main:
            print("[Train] starting a new run\n")

    # ---- Wrap in DDP (after loading the checkpoint) ----------------------
    if use_ddp:
        graft                 = DDP(graft,                 device_ids=[device_ids[rank]])
        Conditioning_network1 = DDP(Conditioning_network1, device_ids=[device_ids[rank]])
        Conditioning_network2 = DDP(Conditioning_network2, device_ids=[device_ids[rank]])
        Conditioning_network3 = DDP(Conditioning_network3, device_ids=[device_ids[rank]])
        Conditioning_network4 = DDP(Conditioning_network4, device_ids=[device_ids[rank]])
        if is_main:
            print(f"[DDP] GPUs {device_ids} (batch/GPU={batch_size}, effective batch={batch_size * world_size})\n")

    for i in range(start_epoch, n_epoch):
        if is_main:
            print(f"\n****************** Epoch - {i} *******************\n\n")

        graft.train()
        Conditioning_network1.train()
        Conditioning_network2.train()
        Conditioning_network3.train()
        Conditioning_network4.train()

        if use_ddp:
            sampler.set_epoch(i)

        pbar = tqdm(dataloader) if is_main else dataloader
        nan_skip_count = 0
        epoch_loss_sum, epoch_loss_count = 0.0, 0
        epoch_gnorm_sum, epoch_gnorm_max = 0.0, 0.0

        for batch_idx, (y_ecg, x_ppg, masking_array) in enumerate(pbar):

            optim.zero_grad()
            x_ppg         = x_ppg.float().to(device)
            y_ecg         = y_ecg.float().to(device)
            masking_array = masking_array.float().to(device)

            ppg_conditions1 = Conditioning_network1(x_ppg)
            ppg_conditions2 = Conditioning_network2(x_ppg)
            ppg_conditions3 = Conditioning_network3(x_ppg)
            ppg_conditions4 = Conditioning_network4(x_ppg)

            loss_dict = graft(x=y_ecg, cond1=ppg_conditions1, cond2=ppg_conditions2, cond3=ppg_conditions3, cond4=ppg_conditions4, masking_array=masking_array)

            # alpha2 and alpha4 upweight the two fine QRS stages.
            loss_stage1 = alpha1 * loss_dict['loss_stage1']
            loss_stage2 = alpha2 * loss_dict['loss_stage2']
            loss_stage3 = alpha3 * loss_dict['loss_stage3']
            loss_stage4 = alpha4 * loss_dict['loss_stage4']

            total_loss = loss_stage1 + loss_stage2 + loss_stage3 + loss_stage4

            # Check each stage separately: a NaN in one stage can be hidden
            # when only the total is inspected.
            nan_stages = [name for name, l in [
                ('s1', loss_stage1), ('s2', loss_stage2),
                ('s3', loss_stage3), ('s4', loss_stage4),
            ] if not torch.isfinite(l)]
            if nan_stages or not torch.isfinite(total_loss):
                nan_skip_count += 1
                if is_main:
                    print(f"\n[NaN Skip] Epoch {i}, Batch {batch_idx}: NaN in {nan_stages} | "
                          f"s1={loss_dict['loss_stage1'].item():.4f}, "
                          f"s2={loss_dict['loss_stage2'].item():.4f}, "
                          f"s3={loss_dict['loss_stage3'].item():.4f}, "
                          f"s4={loss_dict['loss_stage4'].item():.4f}, "
                          f"s2_pos={loss_dict['loss_stage2_pos'].item():.4f}, "
                          f"s2_amp={loss_dict['loss_stage2_amp'].item():.4f}, "
                          f"s4_pos={loss_dict['loss_stage4_pos'].item():.4f}, "
                          f"s4_amp={loss_dict['loss_stage4_amp'].item():.4f}")
                optim.zero_grad()
                continue

            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [*graft.parameters(),
                 *Conditioning_network1.parameters(),
                 *Conditioning_network2.parameters(),
                 *Conditioning_network3.parameters(),
                 *Conditioning_network4.parameters()],
                max_norm=100.0
            )
            optim.step()

            epoch_loss_sum   += total_loss.item()
            epoch_loss_count += 1
            # Accumulate the gradient norm so the epoch line can report whether
            # clipping ever fired; the tqdm bar alone does not reach the log file.
            gnorm = float(grad_norm)
            epoch_gnorm_sum += gnorm
            epoch_gnorm_max  = max(epoch_gnorm_max, gnorm)

            if is_main:
                pbar.set_description(f"loss: {total_loss.item():.4f} | gnorm: {grad_norm:.3f}")

            # First few batches of the first epoch: report the scale of the
            # auxiliary losses, to check their weights are sensible.
            if is_main and i == start_epoch and batch_idx < 5:
                s2_pos = loss_dict['loss_stage2_pos'].mean().item()
                s2_amp = loss_dict['loss_stage2_amp'].mean().item()
                s4_pos = loss_dict['loss_stage4_pos'].mean().item()
                s4_amp = loss_dict['loss_stage4_amp'].mean().item()
                print(f"\n[Loss Calibration] Batch {batch_idx}")
                print(f"  Stage2 position loss:  {s2_pos:.6f}")
                print(f"  Stage2 amplitude loss: {s2_amp:.6f}")
                print(f"  Stage4 position loss:  {s4_pos:.6f}")
                print(f"  Stage4 amplitude loss: {s4_amp:.6f}")

        scheduler.step()

        if is_main:
            avg_loss = epoch_loss_sum / epoch_loss_count if epoch_loss_count > 0 else float('nan')
            avg_gnorm = epoch_gnorm_sum / epoch_loss_count if epoch_loss_count > 0 else float('nan')
            print(f"[Epoch {i}] avg_loss: {avg_loss:.4f} | NaN skipped: {nan_skip_count} / {len(dataloader)}"
                  + f" | gnorm mean {avg_gnorm:.3f} max {epoch_gnorm_max:.3f}"
                  + (" (clip 100 not reached)" if epoch_gnorm_max < 100.0 else " (clipped)")
                  + f" | lr: {optim.param_groups[0]['lr']:.3e}")

        # Save from rank 0 only, unwrapped, so the file also loads on one GPU.
        checkpoint_interval = config.get("checkpoint_interval", 5)
        if is_main and i % checkpoint_interval == 0:
            ckpt_path = f"{PATH}/checkpoint_epoch{i}.pth"
            torch.save({
                "epoch":     i,
                "graft":     get_state_dict(graft),
                "cond_net1": get_state_dict(Conditioning_network1),
                "cond_net2": get_state_dict(Conditioning_network2),
                "cond_net3": get_state_dict(Conditioning_network3),
                "cond_net4": get_state_dict(Conditioning_network4),
                "optimizer": optim.state_dict(),
                "scheduler": scheduler.state_dict(),
            }, ckpt_path)
            print(f"[Checkpoint] epoch {i} saved: {ckpt_path}")

    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":

    # Defaults. Any key may be overwritten by the --config JSON.
    config = {
        "checkpoint_interval": 5,
        "data_dir": "./data/sdb",              # holds ecg_/ppg_/masking_*.npy
        "window_size": 4,
        "n_epoch": 51,
        "batch_size": 128,                     # DDP: per GPU | single: total
        "nT": 10,
        "device": "cuda:0",                    # used when device_ids is null
        "device_ids": None,                    # e.g. [0, 1] for DDP
        "use_checkpoint": True,                # gradient checkpointing; turn off under DDP
        "num_workers": 8,
        "attention_heads": 8,
        "alpha1": 1,
        "alpha2": 3,
        "alpha3": 1,
        "alpha4": 3,
        "position_loss_weight": 0.05,
        "amplitude_loss_weight": 0.05,
        "PATH": "./checkpoints/graft_sdb",     # checkpoints and train.log go here
        "resume": "auto",                      # null | "auto" | an epoch number
        "strict_deterministic": False,
    }

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="experiment JSON; overrides the defaults above")
    _args = ap.parse_args()
    if _args.config:
        with open(_args.config) as _f:
            config.update(json.load(_f))

    # Mirror the console output into PATH/train.log. Opened in append mode, so
    # a resumed run keeps the earlier record; "log_file" overrides the path.
    _log_path = config.get("log_file") or os.path.join(config["PATH"], "train.log")
    os.makedirs(os.path.dirname(_log_path), exist_ok=True)
    _log_fh = open(_log_path, "a", buffering=1)
    _log_fh.write(f"\n{'=' * 70}\nstart {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
                  f"config {_args.config}\n"
                  f"{json.dumps(config, indent=2, ensure_ascii=False)}\n{'=' * 70}\n")

    class _Tee:
        """Write to the stream and copy to the log file.

        tqdm draws its bar on stderr with \\r, overwriting the same line, so
        those writes are not copied. Ordinary stderr output, tracebacks
        included, still reaches the file.
        """

        def __init__(self, stream, fh, skip_cr=False):
            self.stream, self.fh, self.skip_cr = stream, fh, skip_cr

        def write(self, s):
            self.stream.write(s)
            if not (self.skip_cr and "\r" in s):
                self.fh.write(s)

        def flush(self):
            self.stream.flush()
            self.fh.flush()

        def __getattr__(self, name):
            return getattr(self.stream, name)

    sys.stdout = _Tee(sys.stdout, _log_fh)
    sys.stderr = _Tee(sys.stderr, _log_fh, skip_cr=True)
    print(f"log: {_log_path}")

    if _args.config:
        print(f"config applied: {_args.config}")
        for _k in ("data_dir", "PATH"):
            if _k in config:
                print(f"  {_k} = {config[_k]}")

    train_graft(config)
