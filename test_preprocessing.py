import matplotlib.pyplot as plt
from utils.preprocessing import load_image, add_gaussian_noise

image_path = "dataset/train/100075.jpg"

image = load_image(image_path)

noisy = add_gaussian_noise(image)

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(image)
plt.title("Original")

plt.subplot(1,2,2)
plt.imshow(noisy)
plt.title("Noisy")

plt.show()