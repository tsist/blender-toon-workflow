# SPDX-License-Identifier: GPL-3.0-or-later
"""Exposure profiles shared by the Blender panel and the command line."""

PRESETS = {
    'SNAP': {
        'label': '轻快双姿',
        'description': '短促摆手和近景手势。仅保留上一拍，缩短停顿前的尾迹',
        'settings': {'poses': 2, 'spacing': 1, 'strength': 0.72},
        'thresholds': {'speed': 0.55, 'screen': 0.046},
    },
    'ARC': {
        'label': '弧线三姿',
        'description': '连续挥臂和踢腿。在弧线上保留两个相邻姿势',
        'settings': {'poses': 3, 'spacing': 1, 'strength': 0.90},
        'thresholds': {'speed': 0.45, 'screen': 0.050},
    },
    'SWEEP': {
        'label': '舒展长弧',
        'description': '范围大、节奏舒缓的动作。每隔两帧取样，历史姿势更轻',
        'settings': {'poses': 3, 'spacing': 2, 'strength': 0.68},
        'thresholds': {'speed': 0.28, 'screen': 0.066},
    },
}
