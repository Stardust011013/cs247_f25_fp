import tensorflow as tf
from keras import layers, Model

def conv_block(x, filters, name):

    # names must be unique, otherwise excepts
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x) 
    x = layers.ReLU(name=f"{name}_relu1")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.ReLU(name=f"{name}_relu2")(x)

    return x


def build_unet(in_channel=15, base_filters=64):
    inputs = layers.Input(shape=(None, None, in_channel), name="input")

    # Encoder
    x1 = conv_block(inputs, base_filters, "enc1")
    p1 = layers.MaxPool2D(2, name="pool1")(x1)

    x2 = conv_block(p1, base_filters * 2, "enc2")
    p2 = layers.MaxPool2D(2, name="pool2")(x2)

    x3 = conv_block(p2, base_filters * 4, "enc3")
    p3 = layers.MaxPool2D(2, name="pool3")(x3)

    x4 = conv_block(p3, base_filters * 8, "enc4")
    p4 = layers.MaxPool2D(2, name="pool4")(x4)

    # Bottleneck 
    bn = conv_block(p4, base_filters * 16, "bottleneck")

    # Decoder
    u4 = layers.Conv2DTranspose(base_filters * 8, 2, strides=2, padding="same", name="up4")(bn)
    u4 = layers.Concatenate(name="cat4")([u4, x4])
    d4 = conv_block(u4, base_filters * 8, "dec4")

    u3 = layers.Conv2DTranspose(base_filters * 4, 2, strides=2, padding="same", name="up3")(d4)
    u3 = layers.Concatenate(name="cat3")([u3, x3])
    d3 = conv_block(u3, base_filters * 4, "dec3")

    u2 = layers.Conv2DTranspose(base_filters * 2, 2, strides=2, padding="same", name="up2")(d3)
    u2 = layers.Concatenate(name="cat2")([u2, x2])
    d2 = conv_block(u2, base_filters * 2, "dec2")

    u1 = layers.Conv2DTranspose(base_filters, 2, strides=2, padding="same", name="up1")(d2)
    u1 = layers.Concatenate(name="cat1")([u1, x1])
    d1 = conv_block(u1, base_filters, "dec1")

    # output. no need to activate here
    outputs = layers.Conv2D(
        3, 1,
        padding="same",
        activation=None,
        name="output"
    )(d1)

    return Model(inputs, outputs, name="denoiser_unet")
