from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


def calculate_psnr(original, denoised):
    """
    Calculate PSNR.
    Higher is better.
    """
    return peak_signal_noise_ratio(
        original,
        denoised,
        data_range=1.0
    )


def calculate_ssim(original, denoised):
    """
    Calculate SSIM.
    Closer to 1 is better.
    """

    return structural_similarity(
        original,
        denoised,
        channel_axis=-1,
        data_range=1.0
    )