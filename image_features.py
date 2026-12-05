import numpy as np
from PIL import Image


IMG_FEATURE_SIZE = (128, 128)


def extract_image_features(img_path, size=IMG_FEATURE_SIZE):
    """Extract color, HSV, spatial grid, and texture/gradient features from an image."""
    with Image.open(img_path) as im:
        rgb_img = im.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        hsv_img = rgb_img.convert("HSV")

    rgb = np.asarray(rgb_img, dtype=np.float32) / 255.0
    hsv = np.asarray(hsv_img, dtype=np.float32) / 255.0
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    feats = []

    # 1. Global RGB & HSV histograms (16 bins each)
    for arr in (rgb, hsv):
        for ch in range(3):
            hist, _ = np.histogram(arr[:, :, ch], bins=16, range=(0.0, 1.0))
            hist = hist.astype(np.float32)
            total = hist.sum()
            if total > 0:
                hist /= total
            feats.append(hist)

    # 2. Spatial 4x4 grid statistics (mean & std for RGB and HSV)
    h, w = gray.shape
    gh, gw = h // 4, w // 4
    for r in range(4):
        for c in range(4):
            r0, r1 = r * gh, (r + 1) * gh
            c0, c1 = c * gw, (c + 1) * gw
            for arr in (rgb, hsv):
                patch = arr[r0:r1, c0:c1, :]
                feats.append(patch.mean(axis=(0, 1)))
                feats.append(patch.std(axis=(0, 1)))

    # 3. Texture / gradient magnitude features
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.hypot(gx, gy)
    grad_norm = np.clip(grad, 0.0, 1.0)

    ghist, _ = np.histogram(grad_norm, bins=16, range=(0.0, 1.0))
    ghist = ghist.astype(np.float32)
    if ghist.sum() > 0:
        ghist /= ghist.sum()
    feats.append(ghist)
    feats.append(np.array([grad.mean(), grad.std(), np.percentile(grad, 90)], dtype=np.float32))

    for r in range(4):
        for c in range(4):
            patch_g = grad[r * gh:(r + 1) * gh, c * gw:(c + 1) * gw]
            feats.append(np.array([patch_g.mean(), patch_g.std()], dtype=np.float32))

    # 4. Redness / color-contrast indicators
    r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    rg_ratio = (r_ch - g_ch) / (r_ch + g_ch + 1e-5)
    rb_ratio = (r_ch - b_ch) / (r_ch + b_ch + 1e-5)
    feats.append(
        np.array(
            [
                rg_ratio.mean(),
                rg_ratio.std(),
                np.percentile(rg_ratio, 90),
                rb_ratio.mean(),
                rb_ratio.std(),
                np.percentile(rb_ratio, 90),
            ],
            dtype=np.float32,
        )
    )

    return np.concatenate(feats).astype(np.float32)
