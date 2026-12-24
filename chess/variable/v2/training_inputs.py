"""Shared RGB preprocessing and pixel transforms for the chess vision pilot."""
from pathlib import Path
import json
import cv2
import numpy as np

DETECT_SIZE = 768
DETAIL_SIZE = 224
MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])


def square_crop(points, size, margin):
    """Map a region to a square without changing its aspect ratio."""
    points = np.asarray(points, dtype=float)
    centre = (points.min(0) + points.max(0)) / 2
    span = np.ptp(points, axis=0).max() * (1 + 2 * margin)
    scale = size / span
    x, y = (size - 1) / 2 - scale * centre
    return np.array([[scale, 0, x], [0, scale, y], [0, 0, 1.]])


def board_crop(corners, size=DETECT_SIZE, margin=0.03):
    """Outer top corners in a8, h8, h1, a1 order. Preserve the measured aspect."""
    half = size / (2 * (1 + 2 * margin))
    height = half * 0.4195 / 0.432
    target = np.float32([[-half, -height], [half, -height],
                         [half, height], [-half, height]]) + np.float32((size - 1) / 2)
    return cv2.getPerspectiveTransform(np.float32(corners), target)


def map_points(matrix, points):
    points = np.asarray(points, dtype=float)
    projected = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix)
    return projected.reshape(points.shape)


def input_rgb(rgb, matrix, size):
    return cv2.warpPerspective(rgb, matrix, (size, size), flags=cv2.INTER_LINEAR,
                               borderValue=(114, 114, 114))


def map_mask(mask, matrix, size):
    return cv2.warpPerspective(mask, matrix, (size, size), flags=cv2.INTER_NEAREST)


def tensor(rgb):
    """Contiguous float32 CHW, with channel-wise RGB normalization."""
    normalized = (rgb.astype(np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1))


def load_example(folder):
    """Load exactly the saved model input and its separate supervision."""
    folder = Path(folder)
    rgb = cv2.cvtColor(cv2.imread(str(folder / 'input.png')), cv2.COLOR_BGR2RGB)
    labels = json.loads((folder / 'target.json').read_text())
    labels['visible_ids'] = cv2.imread(str(folder / 'ids.png'), cv2.IMREAD_GRAYSCALE)
    labels['edge'] = cv2.imread(str(folder / 'edge.png'), cv2.IMREAD_GRAYSCALE)
    for obj in labels['objects']:
        if obj.get('full_box'):
            x, y, X, Y = obj['full_box']
            mask = np.zeros(rgb.shape[:2], np.uint8)
            mask[y:Y, x:X] = cv2.imread(str(folder / f"full-{obj['id']}.png"), 0)
            obj['full_mask'] = mask
    return tensor(rgb), labels

