import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# ======================================================
# Configuration
# ======================================================

MODEL_PATH = "dncnn_model.keras"

IMAGE_PATH = "dataset/test/100007.jpg"

IMAGE_SIZE = (128, 128)

# ======================================================
# Load Model
# ======================================================

print("Loading model...")

model = load_model(MODEL_PATH)

print("Model Loaded Successfully!")

# ======================================================
# Load Image
# ======================================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

image = cv2.resize(image, IMAGE_SIZE)

original = image.astype(np.float32) / 255.0

# ======================================================
# Add Random Noise
# ======================================================

sigma = np.random.choice([
    5,
    10,
    15,
    20,
    25,
    30,
    35,
    40,
    45,
    50
])

noise = np.random.normal(
    0,
    sigma / 255.0,
    original.shape
)

noisy = original + noise

noisy = np.clip(noisy, 0, 1)

# ======================================================
# Predict
# ======================================================

prediction = model.predict(

    np.expand_dims(noisy, axis=0),

    verbose=0

)

denoised = prediction[0]

denoised = np.clip(
    denoised,
    0,
    1
)

# ======================================================
# Metrics
# ======================================================

noisy_psnr = psnr(
    original,
    noisy,
    data_range=1
)

denoised_psnr = psnr(
    original,
    denoised,
    data_range=1
)

noisy_ssim = ssim(
    original,
    noisy,
    channel_axis=2,
    data_range=1
)

denoised_ssim = ssim(
    original,
    denoised,
    channel_axis=2,
    data_range=1
)

print("\n==============================")

print("Noise Sigma :", sigma)

print(f"Noisy PSNR    : {noisy_psnr:.2f}")

print(f"Denoised PSNR : {denoised_psnr:.2f}")

print(f"Noisy SSIM    : {noisy_ssim:.4f}")

print(f"Denoised SSIM : {denoised_ssim:.4f}")

print("==============================")

# ======================================================
# Display
# ======================================================

plt.figure(figsize=(18,6))

plt.subplot(1,3,1)
plt.imshow(original)
plt.title("Original")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(noisy)
plt.title(f"Noisy (σ={sigma})")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(denoised)
plt.title("DnCNN Output")
plt.axis("off")

plt.tight_layout()

plt.show()