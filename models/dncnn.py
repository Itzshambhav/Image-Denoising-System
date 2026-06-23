from tensorflow.keras.layers import (
    Input,
    Conv2D,
    BatchNormalization,
    ReLU,
    Subtract
)
from tensorflow.keras.models import Model


def build_dncnn(
        image_size=128,
        channels=3,
        depth=25,
        filters=64):

    inputs = Input(shape=(image_size, image_size, channels))

    # First Layer
    x = Conv2D(
        filters,
        kernel_size=3,
        padding="same"
    )(inputs)

    x = ReLU()(x)

    # Hidden Layers
    for _ in range(depth - 2):

        x = Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=False
        )(x)

        x = BatchNormalization()(x)

        x = ReLU()(x)

    # Predict Noise
    noise = Conv2D(
        channels,
        kernel_size=3,
        padding="same"
    )(x)

    # Clean Image = Noisy - Noise
    output = Subtract()([inputs, noise])

    model = Model(
        inputs=inputs,
        outputs=output,
        name="DnCNN"
    )

    return model