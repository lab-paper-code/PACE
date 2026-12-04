"""Four-region mask construction and the dataset interface for GRAFT.

Each 4 s window is labelled on two orthogonal axes and the two are crossed
into a single mask M in {0, 1, 2, 3}:

    axis 1  disease   whether the sample lies inside an annotated clinical
                      event (an SDB event, or an ectopic-beat interval)
    axis 2  ROI       whether the sample lies inside a QRS complex

        0  non-disease, non-ROI        2  disease, non-ROI
        1  non-disease, ROI            3  disease, ROI

GRAFT denoises these four regions in turn at every noise level, so the mask
is the only extra input the model needs beyond the PPG condition.

Pipeline: R-peaks -> Q/S points -> ROI array -> disease array -> mask.

Note on naming: the disease axis is called `apnea` throughout for historical
reasons. It is generic -- the ectopic-beat experiments feed intervals derived
from beat annotations through the same `apnea_events` argument.
"""

import torch
import numpy as np
import neurokit2 as nk
from torch.utils.data import Dataset


def extract_r_peaks(ecg: np.ndarray, fs: int = 128) -> np.ndarray:
    """Detect R-peaks with NeuroKit2.

    Args:
        ecg: ECG signal.
        fs: sampling rate in Hz.

    Returns:
        Array of R-peak sample indices.
    """
    _, info = nk.ecg_peaks(ecg, sampling_rate=fs, method="neurokit",
                           correct_artifacts=True, show=False)
    r_peaks = info["ECG_R_Peaks"]
    return np.array(r_peaks)


def detect_q_s_points(ecg: np.ndarray, r_peaks: np.ndarray, fs: int = 128) -> tuple:
    """Locate Q and S points from sign changes of the first derivative.

    Q  scanning backwards from R, the first sample where the slope turns
       from positive to negative.
    S  scanning forwards from R, the first sample where the slope turns
       from negative to positive.

    The search is bounded by the midpoint to the neighbouring R-peak, so a
    missed transition cannot run into the adjacent beat.

    Args:
        ecg: ECG signal.
        r_peaks: R-peak sample indices.
        fs: sampling rate in Hz.

    Returns:
        (q_indices, s_indices)
    """
    q_indices = []
    s_indices = []

    ecg_gradient = np.gradient(ecg)

    for i, r_peak in enumerate(r_peaks):
        # Q: scan backwards, bounded by the midpoint to the previous R-peak.
        if i > 0:
            left_limit = (r_peaks[i-1] + r_peak) // 2
        else:
            left_limit = 0

        q_idx = r_peak
        for idx in range(r_peak - 1, left_limit, -1):
            # Slope negative at idx and positive at idx+1 marks the turn.
            if ecg_gradient[idx] <= 0 and ecg_gradient[idx + 1] > 0:
                q_idx = idx
                break

        # S: scan forwards, bounded by the midpoint to the next R-peak.
        if i < len(r_peaks) - 1:
            right_limit = (r_peak + r_peaks[i+1]) // 2
        else:
            right_limit = len(ecg) - 1

        s_idx = r_peak
        for idx in range(r_peak + 1, right_limit):
            if idx < len(ecg_gradient) - 1:
                if ecg_gradient[idx] >= 0 and ecg_gradient[idx - 1] < 0:
                    s_idx = idx
                    break

        q_indices.append(q_idx)
        s_indices.append(s_idx)

    return np.array(q_indices), np.array(s_indices)


def create_roi_array(ecg_shape: tuple, r_peaks: np.ndarray,
                     q_indices: np.ndarray, s_indices: np.ndarray) -> np.ndarray:
    """Mark the QRS region (ROI) of every beat.

    The ROI is the Q-S interval widened by half its own width on each side:

        d   = S - Q
        ROI = [Q - d/2,  S + d/2]

    The margin is beat-adaptive rather than a fixed sample count, so beats
    with a wider QRS -- including the ectopic beats this work targets --
    keep their onset and offset inside the region.

    Args:
        ecg_shape: shape of the ECG window.
        r_peaks: R-peak sample indices (kept for interface symmetry).
        q_indices: Q sample indices.
        s_indices: S sample indices.

    Returns:
        Binary ROI array.
    """
    roi_array = np.zeros(ecg_shape)

    for q_idx, s_idx in zip(q_indices, s_indices):
        q_idx = int(q_idx)
        s_idx = int(s_idx)
        width = s_idx - q_idx
        if width <= 0:
            continue
        padding = width // 2
        roi_start = max(0, q_idx - padding)
        roi_end = min(ecg_shape[0], s_idx + padding)
        roi_array[roi_start:roi_end] = 1

    return roi_array


def create_apnea_array(window_shape: tuple, apnea_events: list,
                       window_start_time: float, window_duration: float = 4,
                       fs: int = 128) -> np.ndarray:
    """Mark the samples of a window that fall inside an annotated event.

    Events are given in absolute recording time; only the part that overlaps
    this window is marked, so an event straddling a window boundary is split
    between the two windows rather than flooding either.

    Args:
        window_shape: shape of the window.
        apnea_events: [{'start_s': float, 'duration_s': float}, ...].
        window_start_time: window start, in seconds from recording start.
        window_duration: window length in seconds.
        fs: sampling rate in Hz.

    Returns:
        Binary disease array.
    """
    apnea_array = np.zeros(window_shape)
    window_end_time = window_start_time + window_duration

    for event in apnea_events:
        event_start = event['start_s']
        event_end = event_start + event['duration_s']

        overlap_start = max(window_start_time, event_start)
        overlap_end = min(window_end_time, event_end)

        if overlap_start < overlap_end:
            start_idx = int((overlap_start - window_start_time) * fs)
            end_idx = int((overlap_end - window_start_time) * fs)

            start_idx = max(0, start_idx)
            end_idx = min(window_shape[0], end_idx)

            if start_idx < end_idx:
                apnea_array[start_idx:end_idx] = 1

    return apnea_array


def create_masking_array(roi_array: np.ndarray, apnea_array: np.ndarray) -> np.ndarray:
    """Cross the disease axis with the ROI axis into the four-region mask.

        0  non-disease, non-ROI        2  disease, non-ROI
        1  non-disease, ROI            3  disease, ROI

    Args:
        roi_array: binary ROI array.
        apnea_array: binary disease array.

    Returns:
        Mask array with values in {0, 1, 2, 3}.
    """
    masking = np.zeros_like(roi_array, dtype=int)
    masking[(apnea_array == 0) & (roi_array == 0)] = 0
    masking[(apnea_array == 0) & (roi_array == 1)] = 1
    masking[(apnea_array == 1) & (roi_array == 0)] = 2
    masking[(apnea_array == 1) & (roi_array == 1)] = 3
    return masking


def get_datasets(data_dir, window_size=4, fs=128):
    """Load the ecg / ppg / mask arrays a preprocessing run wrote.

    `data_dir` holds the arrays assembled from the preprocessing cache (see
    the README for the file names). The same interface is used by every model
    in the comparison, so a model never sees the dataset layout.

    Args:
        data_dir: dataset directory.
        window_size: window length in seconds.
        fs: sampling rate in Hz.

    Returns:
        (dataset_train, dataset_test)
    """
    ecg_train = np.load(f"{data_dir}/ecg_train_{window_size}sec.npy", allow_pickle=True).reshape(-1, fs*window_size)
    ppg_train = np.load(f"{data_dir}/ppg_train_{window_size}sec.npy", allow_pickle=True).reshape(-1, fs*window_size)
    ecg_test  = np.load(f"{data_dir}/ecg_test_{window_size}sec.npy",  allow_pickle=True).reshape(-1, fs*window_size)
    ppg_test  = np.load(f"{data_dir}/ppg_test_{window_size}sec.npy",  allow_pickle=True).reshape(-1, fs*window_size)
    masking_train = np.load(f"{data_dir}/masking_train_{window_size}sec.npy", allow_pickle=True)
    masking_test  = np.load(f"{data_dir}/masking_test_{window_size}sec.npy",  allow_pickle=True)
    print(f"Loaded {data_dir}")

    ecg_train = np.nan_to_num(ecg_train.astype("float32"))
    ppg_train = np.nan_to_num(ppg_train.astype("float32"))
    ecg_test  = np.nan_to_num(ecg_test.astype("float32"))
    ppg_test  = np.nan_to_num(ppg_test.astype("float32"))

    dataset_train = ECGPPGDataset(ecg_train, ppg_train, masking_train)
    dataset_test  = ECGPPGDataset(ecg_test,  ppg_test,  masking_test)

    return dataset_train, dataset_test


class ECGPPGDataset(Dataset):
    """Paired ECG / PPG windows with their four-region mask."""

    def __init__(self, ecg_data: np.ndarray, ppg_data: np.ndarray,
                 masking_arrays: np.ndarray):
        """
        Args:
            ecg_data: (n_windows, window_length)
            ppg_data: (n_windows, window_length)
            masking_arrays: (n_windows, window_length), values in {0, 1, 2, 3}
        """
        self.ecg_data = ecg_data
        self.ppg_data = ppg_data
        self.masking_arrays = masking_arrays

    def __getitem__(self, index: int) -> tuple:
        ecg = self.ecg_data[index]
        ppg = self.ppg_data[index]
        masking_array = self.masking_arrays[index]
        return (ecg.reshape(1, -1).copy(),
                ppg.reshape(1, -1).copy(),
                masking_array.reshape(1, -1).copy())

    def __len__(self) -> int:
        return len(self.ecg_data)
