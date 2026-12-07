# Deep Generative Models: cGAN, Image Colorization ConvAE, and Adversarial Autoencoder

Three PyTorch implementations exploring generative and self-supervised representation learning across adversarial and reconstruction objectives:

1. **Part 1 — Conditional GAN (cGAN)** on **Fashion-MNIST** for class-conditioned clothing image generation (`notebooks/01_cgan_fashion_mnist.ipynb`).
2. **Part 2 — Convolutional Autoencoder (ConvAE)** for **Grayscale-to-RGB Image Colorization** on natural scenes (`notebooks/02_convae_colorization.ipynb`).
3. **Part 3 (Bonus) — Adversarial Autoencoder (AAE)** for **Latent Space Learning** with a $\mathcal{N}(0, 1)$ Gaussian prior (`notebooks/03_aae_latent_space.ipynb`).

---

## Parts & Results

### 1. Conditional GAN on Fashion-MNIST (`notebooks/01_cgan_fashion_mnist.ipynb`)

- **Architecture:** Fully connected Generator (`100 + 50 -> 256 -> 512 -> 1024 -> 784`, `1,499,652` params) and Discriminator (`784 + 50 -> 512 -> 256 -> 1`, `559,605` params), conditioned via a learnable `10 -> 50` class embedding.
- **Training Setup:** 30% subset of Fashion-MNIST train split (`18,000` images; auto-downloaded to `data/FashionMNIST/` via `torchvision`), `30` epochs, batch size `64`, Adam (`lr=2e-4`, `betas=(0.5, 0.999)`), BCE loss.
- **Final Recorded Losses:** Generator `0.969457`, Discriminator `0.685158`.

![cGAN Generated Grid](report/figures/cgan_generated_grid.png)

---

### 2. Grayscale Image Colorization ConvAE (`notebooks/02_convae_colorization.ipynb`)

- **Architecture:** Pure convolutional Encoder (`1 -> 32 -> 64 -> 128 -> 256`, `3x3` stride-2 convolutions + BatchNorm + ReLU) and transposed-convolutional Decoder (`256 -> 128 -> 64 -> 32 -> 3`, `4x4` stride-2 + Sigmoid) at $128 \times 128$ resolution.
- **Dataset:** `data/ae_data/` (`490` training images split `392/98` train/val, `10` test images). RGB converted to luminance grayscale via `0.299R + 0.587G + 0.114B`.
- **Training Setup:** `40` epochs, batch size `16`, Adam (`lr=1e-3`), **L1 loss** (compared against an earlier MSE baseline that produced blurrier, yellowish outputs).
- **Test Metrics (10 images):**
  - **L1 Loss:** `0.063590`
  - **MSE:** `0.008000`
  - **PSNR:** `21.3331 dB`
  - **SSIM:** `0.6836`

![Colorization Test Results](report/figures/test_results_grid_l1.png)

---

### 3. Adversarial Autoencoder (`notebooks/03_aae_latent_space.ipynb`)

- **Architecture:** $64 \times 64$ RGB Convolutional Encoder (`3 -> 64 -> 128 -> 256 -> 512 -> 96`-D latent), Transposed-Conv Decoder, and MLP Latent Discriminator (`96 -> 128 -> 64 -> 1`).
- **Objectives:** L1 reconstruction loss + L1 spatial edge loss (`lambda_edge = 0.15`) + adversarial latent prior matching to $\mathcal{N}(0, 1)$ (`lambda_adv = 0.7`), trained for `60` epochs on `data/ae_data/train/`.
- **Visualizations:** PCA alignment between encoded latents and Gaussian prior, random prior samples, and smooth latent-space interpolations between test images.

![Latent PCA Comparison](report/figures/latent_pca_comparison.png)

---

## Datasets & Excluded Assets

The `data/` and `models/` directories are **not included in this repository** due to file size and file-count limits:

- **Fashion-MNIST (Part 1 — cGAN, `~82 MB`):** Standard `28x28` grayscale clothing dataset (`60,000` training images across `10` classes; `30%` = `18,000` samples used). Excluded for size—`notebooks/01_cgan_fashion_mnist.ipynb` downloads it automatically on first run via `torchvision` (`download=True`).
- **Natural RGB Scenes (`ae_data`, Parts 2 & 3 — ConvAE & AAE, `~35 MB` / `500` files):** A collection of `500` natural color photographs (`490` training images and `10` test images featuring landscapes, animals, people, and everyday scenes). Excluded due to dataset size and file count; to re-run Parts 2 & 3, place your RGB images in `data/ae_data/train/` and `data/ae_data/test/`.
- **Trained Checkpoints (`models/`, `~28.5 MB`):** `aae_checkpoint.pth` is omitted due to file size and is regenerated locally when running `notebooks/03_aae_latent_space.ipynb`.

---

## Repository Structure

```text
.
├── notebooks/
│   ├── 01_cgan_fashion_mnist.ipynb           # Conditional GAN on Fashion-MNIST
│   ├── 02_convae_colorization.ipynb          # ConvAE grayscale-to-RGB colorization
│   └── 03_aae_latent_space.ipynb             # Adversarial Autoencoder & latent analysis
├── report/
│   ├── figures/                              # 8 training, evaluation & visualization plots
│   ├── report.tex                            # LaTeX report source
│   └── report.pdf                            # Compiled 10-page analysis report
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Getting Started

1. **Clone the repository** and enter the directory:
   ```bash
   git clone <your-repo-url>
   cd <repo-name>
   ```

2. **Install dependencies** (recommended inside a virtual environment):
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebooks**:
   ```bash
   jupyter notebook
   ```
   - `notebooks/01_cgan_fashion_mnist.ipynb` automatically downloads Fashion-MNIST into `data/` on first run (`download=True`).
   - For `notebooks/02_convae_colorization.ipynb` and `notebooks/03_aae_latent_space.ipynb`, place RGB training/test images in `data/ae_data/train/` and `data/ae_data/test/`; outputs save to `report/figures/` and checkpoints to `models/`.

4. *(Optional)* **Recompile the LaTeX report**:
   ```bash
   cd report
   pdflatex report.tex
   pdflatex report.tex
   ```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
