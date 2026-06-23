import os
import cv2
import numpy as np
import tensorflow as tf

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def load_image(path):
    image = cv2.imread(path)

    if image is None:
        return None

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0

    return image


def image_generator(folder,
                    patch_size=128,
                    batch_size=8):

    image_paths = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(VALID_EXTENSIONS)
    ]

    while True:

        np.random.shuffle(image_paths)

        noisy_batch = []
        clean_batch = []

        for path in image_paths:

            image = load_image(path)

            if image is None:
                continue

            h, w = image.shape[:2]

            if h < patch_size or w < patch_size:
                continue

            y = np.random.randint(0, h - patch_size + 1)
            x = np.random.randint(0, w - patch_size + 1)

            patch = image[
                y:y+patch_size,
                x:x+patch_size
            ]

            # Random flip
            if np.random.rand() < 0.5:
                patch = np.fliplr(patch)

            # Random rotation
            k = np.random.randint(4)
            patch = np.rot90(patch, k)

            sigma = np.random.uniform(5, 50)

            noise = np.random.normal(
                0,
                sigma/255.0,
                patch.shape
            ).astype(np.float32)

            noisy = np.clip(
                patch + noise,
                0,
                1
            )

            noisy_batch.append(noisy.astype(np.float32))
            clean_batch.append(patch.astype(np.float32))

            if len(noisy_batch) == batch_size:

                yield (
                    np.array(noisy_batch, dtype=np.float32),
                    np.array(clean_batch, dtype=np.float32)
                )

                noisy_batch = []
                clean_batch = []