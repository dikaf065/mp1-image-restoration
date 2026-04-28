"""
============================================================
  Mini Project 1 — Image Restoration
  Mata Kuliah : Pengolahan Citra dan Video

  Pipeline:
    Step 1 — Median Filter (7x7 + 5x5, 2 iterasi)  → salt-and-pepper noise
    Step 2 — Gaussian Filter (sigma=1.5)            → Gaussian noise
    Step 3 — Histogram Stretching (percentil 2-98)  → low contrast
    Step 4 — Unsharp Masking (amount=2.0)           → blur recovery

  ATURAN: cv2 HANYA untuk imread/imwrite/imshow.
          Semua operasi diimplementasikan manual dengan NumPy.
============================================================
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys
from numpy.lib.stride_tricks import sliding_window_view


# ─────────────────────────────────────────────────────────────────
# UTILITAS
# ─────────────────────────────────────────────────────────────────
def compute_histogram(channel):
    """Histogram manual (tanpa cv2.calcHist)."""
    return np.bincount(channel.ravel(), minlength=256)


def apply_per_channel(image, fn, **kwargs):
    """Terapkan fungsi fn ke setiap channel BGR secara terpisah."""
    return np.stack(
        [fn(image[:, :, c], **kwargs) for c in range(image.shape[2])],
        axis=2
    )


def psnr(original, restored):
    """Peak Signal-to-Noise Ratio. Semakin tinggi = semakin baik."""
    mse = np.mean((original.astype(np.float64) - restored.astype(np.float64)) ** 2)
    return 20.0 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')


# ─────────────────────────────────────────────────────────────────
# STEP 1: Median Filter Manual
# ─────────────────────────────────────────────────────────────────
def median_filter(channel, kernel_size=7):
    """
    Median filter manual menggunakan sliding_window_view (NumPy).
    Sangat efektif untuk salt-and-pepper noise karena median
    adalah estimator robust — nilai ekstrem tidak memengaruhi hasil.

    DILARANG: cv2.medianBlur
    """
    assert kernel_size % 2 == 1, "kernel_size harus ganjil"
    pad     = kernel_size // 2
    padded  = np.pad(channel.astype(np.float32), pad, mode='reflect')
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    return np.median(windows, axis=(2, 3)).clip(0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────
# STEP 2: Gaussian Filter Manual
# ─────────────────────────────────────────────────────────────────
def _build_gaussian_kernel(size, sigma):
    k  = size // 2
    ax = np.arange(-k, k + 1, dtype=np.float64)
    X, Y = np.meshgrid(ax, ax)
    kern = np.exp(-(X ** 2 + Y ** 2) / (2.0 * sigma ** 2))
    return kern / kern.sum()


def gaussian_filter(channel, size=5, sigma=1.0):
    """
    Gaussian blur manual via sliding-window convolution + np.tensordot.
    Kernel Gaussian 2D dibangun dari nol dengan rumus eksponensial.

    DILARANG: cv2.GaussianBlur, cv2.filter2D
    """
    kernel  = _build_gaussian_kernel(size, sigma)
    pad     = size // 2
    padded  = np.pad(channel.astype(np.float64), pad, mode='reflect')
    windows = sliding_window_view(padded, (size, size))
    return np.tensordot(windows, kernel, axes=([2, 3], [0, 1])).clip(0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────
# STEP 3: Histogram Stretching Manual (Percentile-based)
# ─────────────────────────────────────────────────────────────────
def histogram_stretch(channel, p_low=2, p_high=98):
    """
    Histogram Stretching berbasis persentil.
    Lebih gentle dari Histogram Equalization penuh sehingga
    tone warna tetap natural.

    Rumus:
        lo  = percentile(channel, p_low)
        hi  = percentile(channel, p_high)
        out = (in - lo) / (hi - lo) * 255

    DILARANG: cv2.equalizeHist
    """
    lo = np.percentile(channel, p_low)
    hi = np.percentile(channel, p_high)
    if hi <= lo:
        return channel.copy()
    stretched = (channel.astype(np.float32) - lo) / (hi - lo) * 255.0
    return stretched.clip(0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────
# STEP 4: Unsharp Masking Manual
# ─────────────────────────────────────────────────────────────────
def unsharp_masking(channel, blur_size=9, sigma=2.0, amount=2.0):
    """
    Unsharp Masking untuk memulihkan detail yang hilang akibat blur.

    Formula:
        mask      = original - gaussian_blur(original)
        sharpened = original + amount * mask

    mask berisi komponen frekuensi tinggi (tepi & detail).
    Dilakukan TERAKHIR agar noise yang sudah dihilangkan tidak
    ikut diperkuat kembali.
    """
    blurred = gaussian_filter(channel, size=blur_size, sigma=sigma).astype(np.float64)
    orig    = channel.astype(np.float64)
    mask    = orig - blurred
    return (orig + amount * mask).clip(0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────
# VISUALISASI
# ─────────────────────────────────────────────────────────────────
def save_comparison_plot(stages, save_path):
    n   = len(stages)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 9))
    fig.suptitle("Pipeline Restorasi Citra — Mini Project 1",
                 fontsize=14, fontweight='bold')

    for idx, (img, title) in enumerate(stages):
        disp = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[0, idx].imshow(disp, vmin=0, vmax=255)
        axes[0, idx].set_title(title, fontsize=9, fontweight='bold')
        axes[0, idx].axis('off')

        ax_h = axes[1, idx]
        for c, col in enumerate(['blue', 'green', 'red']):
            ax_h.plot(compute_histogram(img[:, :, c]),
                      color=col, alpha=0.75, linewidth=0.8)
        ax_h.set_xlim([0, 255])
        ax_h.set_xlabel("Intensitas", fontsize=8)
        ax_h.set_ylabel("Frekuensi",  fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[v] Comparison plot -> {save_path}")


# ─────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────
def restore(input_path, output_path, original_path=None):
    print("=" * 55)
    print("  MINI PROJECT 1 — IMAGE RESTORATION  (v3 FINAL)")
    print("=" * 55)

    noisy = cv2.imread(input_path)
    if noisy is None:
        print(f"[x] Tidak dapat membaca: {input_path}")
        sys.exit(1)
    print(f"[v] Input  : {input_path}  shape={noisy.shape}")

    # ── Step 1: Median Filter 2 iterasi ──────────────────────────
    print("\n[1/4] Median Filter (7x7 lalu 5x5, 2 iterasi) ...")
    step1 = apply_per_channel(noisy, median_filter, kernel_size=7)
    step1 = apply_per_channel(step1, median_filter, kernel_size=5)

    # ── Step 2: Gaussian Filter ───────────────────────────────────
    print("[2/4] Gaussian Filter (size=5, sigma=1.5) ...")
    step2 = apply_per_channel(step1, gaussian_filter, size=5, sigma=1.5)

    # ── Step 3: Histogram Stretching per channel ──────────────────
    print("[3/4] Histogram Stretching (percentil 2-98 per channel) ...")
    step3 = apply_per_channel(step2, histogram_stretch, p_low=2, p_high=98)

    # ── Step 4: Unsharp Masking ───────────────────────────────────
    print("[4/4] Unsharp Masking (blur_size=9, sigma=2.0, amount=2.0) ...")
    step4 = apply_per_channel(step3, unsharp_masking,
                               blur_size=9, sigma=2.0, amount=2.0)

    # ── Simpan output ─────────────────────────────────────────────
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, step4)
    print(f"\n[v] Output disimpan : {output_path}")

    # ── PSNR (opsional) ───────────────────────────────────────────
    if original_path and os.path.exists(original_path):
        orig_img = cv2.imread(original_path)
        if orig_img is not None:
            p_in  = psnr(orig_img, noisy)
            p_out = psnr(orig_img, step4)
            print(f"  PSNR noisy    : {p_in:.2f} dB")
            print(f"  PSNR restored : {p_out:.2f} dB  (+{p_out - p_in:.2f} dB)")

    # ── Plot perbandingan ─────────────────────────────────────────
    out_dir = os.path.dirname(output_path)
    stages  = [
        (noisy, 'Input (Rusak)'),
        (step1, 'Step 1: Median Filter'),
        (step2, 'Step 2: Gaussian Filter'),
        (step3, 'Step 3: Hist. Stretching'),
        (step4, 'Step 4: Unsharp Masking\n(FINAL)'),
    ]
    save_comparison_plot(stages, os.path.join(out_dir, 'comparison_pipeline.png'))
    print("[v] Selesai!\n")
    return step4


# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
    INPUT_PATH  = os.path.join(BASE_DIR, "input",  "lena_noisy.png")
    OUTPUT_PATH = os.path.join(BASE_DIR, "output", "lena_restored.png")
    ORIG_PATH   = os.path.join(BASE_DIR, "input",  "lena_original.png")  # opsional

    restore(INPUT_PATH, OUTPUT_PATH, original_path=ORIG_PATH)
