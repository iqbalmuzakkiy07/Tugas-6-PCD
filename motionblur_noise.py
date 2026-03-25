import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
import numpy.fft as fft
from skimage.metrics import peak_signal_noise_ratio, mean_squared_error, structural_similarity
from skimage.restoration import richardson_lucy
import time

# =========================
# LOAD GAMBAR
# =========================
img = cv2.imread('image.png', 0)

if img is None:
    raise ValueError("Gambar tidak ditemukan! Periksa path.")

img = img.astype(np.float64)

# =========================
# PSF MOTION BLUR
# =========================
def motion_psf(length, angle):
    psf = np.zeros((length, length))
    center = length // 2

    for i in range(length):
        x = int(center + (i - center) * np.cos(np.deg2rad(angle)))
        y = int(center + (i - center) * np.sin(np.deg2rad(angle)))

        if 0 <= x < length and 0 <= y < length:
            psf[y, x] = 1

    psf /= psf.sum()
    return psf

psf = motion_psf(15, 30)

# =========================
# NOISE
# =========================
def gaussian_noise(img, sigma=20):
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img + noise, 0, 255)

def salt_pepper(img, amount=0.05):
    noisy = img.copy()
    num = int(amount * img.size)

    # salt
    coords = [np.random.randint(0, i, num) for i in img.shape]
    noisy[tuple(coords)] = 255

    # pepper
    coords = [np.random.randint(0, i, num) for i in img.shape]
    noisy[tuple(coords)] = 0

    return noisy

# =========================
# DEGRADASI
# =========================
blur = convolve2d(img, psf, mode='same')
gauss_blur = convolve2d(gaussian_noise(img), psf, mode='same')
sp_blur = convolve2d(salt_pepper(img), psf, mode='same')

# =========================
# INVERSE FILTER
# =========================
def inverse_filter(img, psf):
    G = fft.fft2(img)
    H = fft.fft2(psf, s=img.shape)
    H[np.abs(H) < 1e-3] = 1e-3
    F = G / H
    return np.abs(fft.ifft2(F))

# =========================
# WIENER FILTER
# =========================
def wiener_filter(img, psf, K=0.01):
    G = fft.fft2(img)
    H = fft.fft2(psf, s=img.shape)
    Hc = np.conj(H)
    F = (Hc / (np.abs(H)**2 + K)) * G
    return np.abs(fft.ifft2(F))

# =========================
# LUCY-RICHARDSON
# =========================
def lucy_richardson_filter(img, psf, iter=10):
    img_norm = img / 255.0
    result = richardson_lucy(img_norm, psf, num_iter=iter)
    return np.clip(result * 255, 0, 255)

# =========================
# EVALUASI
# =========================
def evaluate(original, restored):
    mse = mean_squared_error(original, restored)
    psnr = peak_signal_noise_ratio(original, restored, data_range=255)
    ssim = structural_similarity(original, restored, data_range=255)
    return mse, psnr, ssim

# =========================
# PROSES RESTORASI + WAKTU
# =========================
def process_and_evaluate(degraded, name):
    print(f"\n=== {name} ===")

    # Inverse
    start = time.time()
    inv = inverse_filter(degraded, psf)
    t_inv = time.time() - start
    m_inv = evaluate(img, inv)

    # Wiener
    start = time.time()
    wnr = wiener_filter(degraded, psf)
    t_wnr = time.time() - start
    m_wnr = evaluate(img, wnr)

    # Lucy
    start = time.time()
    lucy = lucy_richardson_filter(degraded, psf)
    t_lucy = time.time() - start
    m_lucy = evaluate(img, lucy)

    print("Inverse :", m_inv, "Time:", t_inv)
    print("Wiener  :", m_wnr, "Time:", t_wnr)
    print("Lucy    :", m_lucy, "Time:", t_lucy)

    return inv, wnr, lucy

# =========================
# EKSEKUSI
# =========================
inv_mb, wnr_mb, lucy_mb = process_and_evaluate(blur, "Motion Blur")
inv_gb, wnr_gb, lucy_gb = process_and_evaluate(gauss_blur, "Gaussian + Blur")
inv_sp, wnr_sp, lucy_sp = process_and_evaluate(sp_blur, "S&P + Blur")

# =========================
# FFT VISUALIZATION
# =========================
def show_fft(img):
    f = fft.fft2(img)
    fshift = fft.fftshift(f)
    return np.log(1 + np.abs(fshift))

# =========================
# VISUALISASI
# =========================
plt.figure(figsize=(14,10))

# Baris 1
plt.subplot(3,4,1), plt.imshow(img, cmap='gray'), plt.title("Asli")
plt.subplot(3,4,2), plt.imshow(blur, cmap='gray'), plt.title("Motion Blur")
plt.subplot(3,4,3), plt.imshow(gauss_blur, cmap='gray'), plt.title("Gaussian+Blur")
plt.subplot(3,4,4), plt.imshow(sp_blur, cmap='gray'), plt.title("S&P+Blur")

# Baris 2 (Wiener)
plt.subplot(3,4,6), plt.imshow(wnr_mb, cmap='gray'), plt.title("Wiener MB")
plt.subplot(3,4,7), plt.imshow(wnr_gb, cmap='gray'), plt.title("Wiener GB")
plt.subplot(3,4,8), plt.imshow(wnr_sp, cmap='gray'), plt.title("Wiener SP")

# Baris 3 (FFT contoh)
plt.subplot(3,4,10), plt.imshow(show_fft(blur), cmap='gray'), plt.title("FFT Blur")
plt.subplot(3,4,11), plt.imshow(show_fft(wnr_gb), cmap='gray'), plt.title("FFT Wiener")
plt.subplot(3,4,12), plt.imshow(show_fft(lucy_gb), cmap='gray'), plt.title("FFT Lucy")

plt.tight_layout()
plt.show()
