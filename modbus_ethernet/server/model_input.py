"""Color encoding for the model input after RGB resizing and padding."""

import cv2


def model_color_space(value='rgb'):
    """Old YAML files default to RGB."""
    color_space = str(value).lower()
    if color_space not in ('rgb', 'lab'):
        raise ValueError(f'color_space: ожидается rgb или lab, получено {value!r}')
    return color_space


def encode_model_color(rgb, color_space):
    # OpenCV uint8 Lab stores L* in 0..255 and a*, b* with offset 128.
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB) if color_space == 'lab' else rgb
