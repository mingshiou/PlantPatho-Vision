"""Synthetic demonstration images for immediate testing of Phase 1 algorithms."""

from __future__ import annotations

import math

import cv2
import numpy as np


def make_demo_halo_image(source_type: str = "disc", size: int = 640) -> np.ndarray:
    """Generate a synthetic Petri dish inhibition zone image for testing."""
    img = np.full((size, size, 3), (38, 42, 48), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    dish_r = int(size * 0.44)

    # Bacterial lawn inside dish
    cv2.circle(img, (cx, cy), dish_r, (205, 198, 155), -1)
    # Clear inhibition zone (darker translucent agar)
    halo_r = int(size * 0.19)
    cv2.circle(img, (cx, cy), halo_r, (120, 125, 105), -1)
    # Soft gradient at halo edge
    img = cv2.GaussianBlur(img, (9, 9), 2.5)
    # Dish rim
    cv2.circle(img, (cx, cy), dish_r, (235, 240, 245), 4)

    if source_type == "disc":
        cv2.circle(img, (cx, cy), int(size * 0.032), (248, 248, 245), -1)
        cv2.circle(img, (cx, cy), int(size * 0.032), (200, 200, 200), 1)
    elif source_type == "well":
        cv2.circle(img, (cx, cy), int(size * 0.036), (65, 70, 62), -1)
        cv2.circle(img, (cx, cy), int(size * 0.036), (175, 180, 170), 2)
    else:
        # Irregular direct bio-control colony
        pts = []
        for k in range(24):
            ang = 2 * math.pi * k / 24
            rad = size * (0.042 + 0.01 * math.sin(3 * ang) + 0.006 * math.cos(5 * ang))
            pts.append([int(cx + rad * math.cos(ang)), int(cy + rad * math.sin(ang))])
        cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (240, 228, 195))

    return img


def make_demo_mycelium_image(size: int = 640) -> np.ndarray:
    """Generate a synthetic Petri dish fungal mycelium growth image."""
    img = np.full((size, size, 3), (35, 38, 42), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    dish_r = int(size * 0.44)

    # Amber PDA agar plate
    cv2.circle(img, (cx, cy), dish_r, (190, 165, 115), -1)

    # Irregular star/lobed white-cream mycelium
    pts = []
    for k in range(60):
        ang = 2 * math.pi * k / 60
        rad = size * (0.21 + 0.028 * math.sin(5 * ang) + 0.014 * math.cos(7 * ang))
        pts.append([int(cx + rad * math.cos(ang)), int(cy + rad * math.sin(ang))])
    cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (238, 236, 228))
    img = cv2.GaussianBlur(img, (5, 5), 1.2)
    cv2.circle(img, (cx, cy), dish_r, (235, 240, 245), 4)
    return img


def make_demo_callose_image(size: int = 512) -> np.ndarray:
    """Generate a synthetic fluorescence microscopy image with Callose foci and a bright leaf vein."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 1] = 18  # faint green background

    # Elongated vascular vein autofluorescence (should be filtered out)
    cv2.line(img, (30, 80), (470, 410), (30, 220, 40), 6)
    cv2.line(img, (210, 225), (420, 120), (25, 195, 35), 4)

    # Bright circular Callose spots
    rng = np.random.default_rng(42)
    for _ in range(18):
        x = int(rng.integers(35, size - 35))
        y = int(rng.integers(35, size - 35))
        r = int(rng.integers(3, 6))
        cv2.circle(img, (x, y), r, (40, 250, 60), -1)

    # Scale bar (e.g., 100 μm = 100 px) without circular glyph text
    cv2.line(img, (size - 130, size - 28), (size - 30, size - 28), (255, 255, 255), 3)
    return cv2.GaussianBlur(img, (3, 3), 0.6)


def make_demo_leaf_image(size: int = 512) -> np.ndarray:
    """Generate a synthetic white-background leaf image with chlorosis and necrosis lesions."""
    img = np.full((size, size, 3), (246, 246, 244), dtype=np.uint8)
    cx, cy = size // 2, size // 2

    # Healthy green leaf ellipse
    cv2.ellipse(img, (cx, cy), (int(size * 0.22), int(size * 0.36)), 12, 0, 360, (55, 145, 62), -1)
    # Petiole stem
    cv2.line(img, (cx - 18, cy + int(size * 0.34)), (cx - 28, cy + int(size * 0.44)), (65, 130, 58), 6)

    # Chlorosis (yellowing halo)
    cv2.circle(img, (cx - 25, cy - 35), 42, (215, 195, 55), -1)
    cv2.circle(img, (cx + 32, cy + 45), 28, (220, 200, 60), -1)

    # Necrosis (dark brown / gray center)
    cv2.circle(img, (cx - 25, cy - 35), 20, (75, 52, 38), -1)
    cv2.circle(img, (cx + 32, cy + 45), 12, (82, 58, 42), -1)

    # Small scale bar at bottom right
    cv2.line(img, (size - 130, size - 28), (size - 30, size - 28), (40, 40, 40), 3)
    return cv2.GaussianBlur(img, (3, 3), 0.5)
