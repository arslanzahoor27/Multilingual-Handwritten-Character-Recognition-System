import numpy as np
from PIL import Image
from scipy import ndimage

URDU_IMG_SIZE = 48
MNIST_BOX = 20
MNIST_CENTER = 14.0
EMNIST_PAD = 2
INK_THRESHOLD = 0.1


def read_ink(img, auto_invert=True):
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img).astype(np.uint8))
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        alpha = np.asarray(img.convert("RGBA"), dtype=np.float32)[..., 3]
        if alpha.min() < 250:
            return alpha, "alpha"
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    if auto_invert and np.median(gray) > 127:
        return 255.0 - gray, "inverted"
    return gray, "as-is"


def to_ink_array(img, auto_invert=True):
    return read_ink(img, auto_invert)[0]


def normalize_ink(ink):
    ink = np.asarray(ink, dtype=np.float32)
    low = np.percentile(ink, 50)
    high = ink.max()
    if high - low < 10:
        return np.zeros_like(ink)
    return np.clip((ink - low) / (high - low), 0.0, 1.0) * 255.0


def ink_bbox(ink, threshold=INK_THRESHOLD):
    mask = ink > threshold * 255.0
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def crop_to_ink(ink, threshold=INK_THRESHOLD):
    box = ink_bbox(ink, threshold)
    if box is None:
        return None
    y0, y1, x0, x1 = box
    return ink[y0:y1, x0:x1]


def resize_area(arr, width, height):
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return np.asarray(img.resize((width, height), Image.Resampling.BOX), dtype=np.float32)


def stretch(arr):
    peak = arr.max()
    if peak > 0:
        arr = arr / peak * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def fit_to_square(crop, out_size, pad):
    h, w = crop.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.float32)
    top = (side - h) // 2
    left = (side - w) // 2
    square[top:top + h, left:left + w] = crop
    inner = out_size - 2 * pad
    canvas = np.zeros((out_size, out_size), dtype=np.float32)
    canvas[pad:pad + inner, pad:pad + inner] = resize_area(square, inner, inner)
    return stretch(canvas)


def default_urdu_pad(size):
    return 4 if size == 28 else max(2, size // 12)


def layout_urdu(ink, size=URDU_IMG_SIZE, pad=None):
    if pad is None:
        pad = default_urdu_pad(size)
    crop = crop_to_ink(normalize_ink(ink))
    if crop is None:
        return np.zeros((size, size), dtype=np.uint8)
    return fit_to_square(crop, size, pad)


def layout_emnist(ink, size=28, pad=EMNIST_PAD):
    crop = crop_to_ink(normalize_ink(ink))
    if crop is None:
        return np.zeros((size, size), dtype=np.uint8)
    return fit_to_square(crop, size, pad)


def layout_mnist(ink, size=28, pad=None):
    crop = crop_to_ink(normalize_ink(ink))
    if crop is None:
        return np.zeros((size, size), dtype=np.uint8)
    box = MNIST_BOX * size / 28.0
    center = MNIST_CENTER * size / 28.0
    h, w = crop.shape
    scale = box / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    small = resize_area(crop, new_w, new_h)
    canvas = np.zeros((size, size), dtype=np.float32)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = small
    cy, cx = ndimage.center_of_mass(canvas)
    canvas = ndimage.shift(canvas, (center - cy, center - cx), order=1, mode="constant", cval=0.0)
    return stretch(canvas)


def layout_full_frame(ink, size):
    return stretch(resize_area(normalize_ink(ink), size, size))


def thicken(arr):
    return ndimage.grey_dilation(np.asarray(arr), size=(3, 3))


LAYOUTS = {"mnist": layout_mnist, "emnist": layout_emnist, "urdu": layout_urdu}


def preprocess_urdu(img, size=URDU_IMG_SIZE, pad=None):
    return layout_urdu(to_ink_array(img), size, pad)


def preprocess_emnist(img):
    return layout_emnist(to_ink_array(img))


def preprocess_mnist(img):
    return layout_mnist(to_ink_array(img))
