import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input
)

IMAGE_SIZE = (224, 224)


def load_image(file_path):

    with Image.open(file_path) as image:

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        image = ImageOps.fit(
            image,
            IMAGE_SIZE,
            method=Image.Resampling.BILINEAR,
            centering=(0.5, 0.5)
        )

        pixels = np.array(image, dtype=np.uint8)

    return pixels


def preprocess_image(file_path):

    pixels = load_image(file_path)

    pixels = pixels.astype(np.float32)

    return preprocess_input(pixels)



