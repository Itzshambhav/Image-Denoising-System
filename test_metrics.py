import numpy as np

from utils.metrics import (
    calculate_psnr,
    calculate_ssim
)

image = np.random.rand(256,256,3)

psnr = calculate_psnr(image,image)

ssim = calculate_ssim(image,image)

print("PSNR :",psnr)

print("SSIM :",ssim)