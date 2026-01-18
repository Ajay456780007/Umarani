import numpy as np
from scipy.signal import find_peaks


def find_pqrst_peaks(filtered_signal):
    r_peaks, _ = find_peaks(filtered_signal, distance=50, height=np.max(filtered_signal) * 0.5)
    if len(r_peaks) > 0:
        r_peak = r_peaks[0]
        p_peaks, _ = find_peaks(filtered_signal[:r_peak], distance=50,
                                height=np.mean(filtered_signal) + np.std(filtered_signal))
        s_peaks, _ = find_peaks(-filtered_signal[r_peak:], distance=50,
                                height=-np.mean(filtered_signal) - np.std(filtered_signal))
        q_peaks, _ = find_peaks(-filtered_signal[:r_peak], distance=50,
                                height=-np.mean(filtered_signal) - np.std(filtered_signal))
        t_peaks, _ = find_peaks(filtered_signal[r_peak:], distance=50,
                                height=np.mean(filtered_signal) + np.std(filtered_signal))
    else:
        p_peaks, q_peaks, s_peaks, t_peaks = [], [], [], []
    return p_peaks, q_peaks, r_peaks, s_peaks, t_peaks


def split_peaks(signal, r_peak_index, p_peak_index, s_peak_index, q_peak_index, t_peak_index):
    r_peak_splitted, p_peak_splitted = [], []
    s_peak_splitted, q_peak_splitted = [], []
    t_peak_splitted = []

    peak_groups = [
        (r_peak_index, r_peak_splitted),
        (p_peak_index, p_peak_splitted),
        (s_peak_index, s_peak_splitted),
        (q_peak_index, q_peak_splitted),
        (t_peak_index, t_peak_splitted)
    ]

    # iterate over leads
    for lead in range(len(signal)):
        lead_signal = signal[lead]

        # iterate over peak types
        for peak_list, output in peak_groups:
            lead_peaks = peak_list[lead]

            for i in range(len(lead_peaks) - 1):
                current_peak = (lead_peaks[i] + lead_peaks[i]) // 2
                next_peak = (lead_peaks[i] + lead_peaks[i + 1]) // 2

                segment = lead_signal[current_peak + 1: next_peak]
                output.append(segment.tolist())

    return r_peak_splitted, p_peak_splitted, s_peak_splitted, q_peak_splitted, t_peak_splitted
