import numpy as np
import wfdb
from scipy.stats import skew, kurtosis


def extract_time_domain_features(ecg_signal):
    """
    Extract time domain features from ECG signal.
    :param ecg_signal: Input ECG signal.
    :return: List of time domain statistical features.
    """
    mean_val = np.mean(ecg_signal)
    std_val = np.std(ecg_signal)
    skew_val = skew(ecg_signal)
    kurt_val = kurtosis(ecg_signal)

    mean_val = np.array(mean_val)
    std_val = np.array(std_val)
    # time_domain_features = [mean_val, std_val, skew_val, kurt_val]

    time_domain_features = np.hstack([mean_val, std_val, skew_val, kurt_val])

    # time_domain_features = np.array([mean_val, std_val, skew_val, kurt_val], dtype=object)

    return time_domain_features


# signal = wfdb.rdrecord(
#     "../Dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/records500/01000/01000_hr")
#
# final_signal = signal.p_signal
# print(final_signal.shape)
# out = extract_time_domain_features(final_signal)
# print(out)
# print(out.shape)
