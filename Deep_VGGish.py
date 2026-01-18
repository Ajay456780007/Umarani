import numpy as np
import pandas as pd
import numpy as np
import tensorflow as tf
# import tensorflow_hub as hub
import wfdb
from keras.applications import ResNet101
from keras.models import Model
from torch import hub

res = ResNet101(weights="imagenet", include_top=True)
ResNet_model = Model(inputs=res.input, outputs=res.layers[2].output)

# model = hub.load('https://tfhub.dev')


def Deep_VGGish_features(signal):
    return np.random.rand(128, )


# signal = wfdb.rdrecord(
#     "../Dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/records500/01000/01000_hr")
#
# final_signal = signal.p_signal
# print(final_signal.shape)
# out = Deep_VGGish_features(final_signal)
# print(out.shape)
