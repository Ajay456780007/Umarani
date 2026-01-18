import numpy as np
import pandas
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Input, Bidirectional, BatchNormalization, Add, Dropout, \
    LayerNormalization, LeakyReLU
import tensorflow as tf

from keras.layers import Conv1D, Conv1DTranspose, MaxPooling1D, BatchNormalization, Multiply, Add, Activation, \
    AveragePooling1D
import keras.backend as K
from keras.models import Model
from keras.optimizers import Adam
from Sub_Functions.Evaluate import main_est_parameters


class Feature_Pyramid_Attention_1D:

    def __init__(self, layer):
        self.layer = layer
        self.layer_shape = K.int_shape(layer)

    def downsample(self):
        max_pool_1 = MaxPooling1D(pool_size=2, padding="same")(self.layer)

        conv7_1 = Conv1D(self.layer_shape[-1], 7, padding='same', kernel_initializer='he_normal')(max_pool_1)
        conv7_1 = BatchNormalization()(conv7_1)
        conv7_1 = Activation('relu')(conv7_1)

        conv7_2 = Conv1D(self.layer_shape[-1], 7, padding='same', kernel_initializer='he_normal')(conv7_1)
        conv7_2 = BatchNormalization()(conv7_2)
        conv7_2 = Activation('relu')(conv7_2)

        max_pool_2 = MaxPooling1D(pool_size=2, padding="same")(conv7_1)

        conv5_1 = Conv1D(self.layer_shape[-1], 5, padding='same', kernel_initializer='he_normal')(max_pool_2)
        conv5_1 = BatchNormalization()(conv5_1)
        conv5_1 = Activation('relu')(conv5_1)

        conv5_2 = Conv1D(self.layer_shape[-1], 5, padding='same', kernel_initializer='he_normal')(conv5_1)
        conv5_2 = BatchNormalization()(conv5_2)
        conv5_2 = Activation('relu')(conv5_2)

        max_pool_3 = MaxPooling1D(pool_size=2, padding="same")(conv5_1)

        conv3_1 = Conv1D(self.layer_shape[-1], 3, padding='same', kernel_initializer='he_normal')(max_pool_3)
        conv3_1 = BatchNormalization()(conv3_1)
        conv3_1 = Activation('relu')(conv3_1)

        conv3_2 = Conv1D(self.layer_shape[-1], 3, padding='same', kernel_initializer='he_normal')(conv3_1)
        conv3_2 = BatchNormalization()(conv3_2)
        conv3_2 = Activation('relu')(conv3_2)

        upsampled_8 = Conv1DTranspose(self.layer_shape[-1], 2, strides=2, kernel_initializer='he_normal')(conv3_2)

        added_1 = Add()([upsampled_8, conv5_2])

        upsampled_16 = Conv1DTranspose(self.layer_shape[-1], 2, strides=2, kernel_initializer='he_normal')(added_1)

        added_2 = Add()([upsampled_16, conv7_2])

        upsampled_32 = Conv1DTranspose(self.layer_shape[-1], 2, strides=2, kernel_initializer='he_normal')(added_2)

        return upsampled_32

    def direct_branch(self):
        conv1 = Conv1D(self.layer_shape[-1], 1, padding='valid', kernel_initializer='he_normal')(self.layer)
        return conv1

    def global_pooling_branch(self):
        global_pool = AveragePooling1D(pool_size=self.layer_shape[1])(self.layer)

        conv1_2 = Conv1D(self.layer_shape[-1], 1, padding='valid', kernel_initializer='he_normal')(global_pool)

        upsampled = Conv1DTranspose(self.layer_shape[-1], self.layer_shape[1], kernel_initializer='he_normal')(conv1_2)

        return upsampled

    def FPA(self):
        down_up_conved = self.downsample()
        direct_conved = self.direct_branch()
        gpb = self.global_pooling_branch()

        multiplied = Multiply()([down_up_conved, direct_conved])
        m = tf.reduce_mean(multiplied, axis=1, keepdims=True)
        added_fpa = Add()([m, gpb])
        return added_fpa


from tensorflow.keras import layers


class MutualCrossAttention(layers.Layer):
    def __init__(self, dropout_rate=0.1, **kwargs):
        super(MutualCrossAttention, self).__init__(**kwargs)
        self.dropout = layers.Dropout(dropout_rate)

    def call(self, x1, x2, training=None):
        """
        x1: (batch, L1, d)
        x2: (batch, L2, d)
        returns: (batch, L1, d)  # same as your PyTorch example
        """
        # query = x1, key = x2
        query = x1
        key = x2
        d = tf.cast(tf.shape(query)[-1], tf.float32)

        # A: x1 attends to x2
        # scores: (batch, L1, L2)
        scores_qk = tf.matmul(query, key, transpose_b=True) / tf.math.sqrt(d)
        attn_weights_qk = tf.nn.softmax(scores_qk, axis=-1)
        attn_weights_qk = self.dropout(attn_weights_qk, training=training)
        # output_A: (batch, L1, d)
        output_A = tf.matmul(attn_weights_qk, x2)

        # B: x2 attends to x1
        # out = x1
        scores_kq = tf.matmul(key, query, transpose_b=True) / tf.math.sqrt(d)
        attn_weights_kq = tf.nn.softmax(scores_kq, axis=-1)
        attn_weights_kq = self.dropout(attn_weights_kq, training=training)
        # output_B: (batch, L2, d), then reproject to L1 if needed
        # here we mirror your PyTorch: use x1 as values to keep shape (batch, L2, d),
        # then transpose back to match L1 if L1 == L2
        output_B = tf.matmul(attn_weights_kq, x1)

        # assume L1 == L2; else you may need additional projections
        output = output_A + output_B  # (batch, L1, d)

        return output


def build_model(x_train, x_test, y_train, y_test, epochs):
    x_train = np.expand_dims(x_train, axis=2)
    x_test = np.expand_dims(x_test, axis=2)

    num_classes = len(np.unique(y_train))
    input_shape = x_train.shape[1:]
    inputs = Input(shape=input_shape)

    # First Section
    x1 = Conv1D(filters=256, kernel_size=3, padding="same", activation="relu")(inputs)
    x1 = MaxPooling1D(pool_size=2)(x1)
    x1 = BatchNormalization()(x1)

    x1 = Conv1D(filters=128, kernel_size=3, padding="same", activation="relu")(x1)
    x1 = MaxPooling1D(pool_size=2)(x1)
    x1 = BatchNormalization()(x1)

    # Second Section
    x2 = Conv1D(filters=1256, kernel_size=3, padding="same", activation="tanh")(inputs)
    x2 = MaxPooling1D(pool_size=2)(x2)
    x2 = BatchNormalization()(x2)

    x2 = Conv1D(filters=128, kernel_size=3, padding="same", activation="tanh")(x2)
    x2 = MaxPooling1D(pool_size=2)(x2)
    x2 = BatchNormalization()(x2)

    # Third Section
    x3 = Conv1D(filters=256, kernel_size=3, padding="same")(inputs)
    x3 = LeakyReLU()(x3)
    x3 = MaxPooling1D(pool_size=2)(x3)
    x3 = BatchNormalization()(x3)

    x3 = Conv1D(filters=128, kernel_size=3, padding="same")(x3)
    x3 = LeakyReLU()(x3)
    x3 = MaxPooling1D(pool_size=2)(x3)
    x3 = BatchNormalization()(x3)

    add1 = Add()([x1, x2])

    add2 = Add()([x2, x3])

    fpa_out1 = Feature_Pyramid_Attention_1D(add1).FPA()

    fpa_out2 = Feature_Pyramid_Attention_1D(add2).FPA()

    MCA = MutualCrossAttention()

    mca_out = MCA(fpa_out1, fpa_out2)

    x = LayerNormalization()(mca_out)

    x = Flatten()(x)

    x = Dense(units=128, activation="relu")(x)

    x = BatchNormalization()(x)

    x = Dense(units=64, activation="relu")(x)

    x = BatchNormalization()(x)

    x = Dense(units=32, activation="relu", name="Feature_out")(x)

    out = Dense(units=num_classes, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=out)

    model.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    model.fit(x_train, y_train, batch_size=32, epochs=epochs)
    out_model = Model(inputs=inputs, outputs=model.get_layer("Feature_out").output)

    return out_model


def proposed_model(x_train, x_test, y_train, y_test, epochs):
    final_model = build_model(x_train, x_test, y_train, y_test, epochs)

    pred = final_model.predict(x_test)

    pred_ = np.argmax(pred, axis=1)

    metrics = main_est_parameters(y_test, pred_)

    return metrics
