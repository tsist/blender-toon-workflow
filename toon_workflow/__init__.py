# SPDX-License-Identifier: GPL-3.0-or-later
"""Single install entry for the embedded Toon domains and Pencil backend."""
bl_info = {
    'name': '三渲二工作台', 'author': 'Blender AI',
    'version': (1, 0, 1), 'blender': (5, 3, 0), 'category': '3D View',
    'description': '头部法向、二维描边、镜头修形与联合渲染的统一工作台',
}


# Blender removes legacy bl_info when enabling an extension.
_RELEASE_VERSION = '1.0.1'


def _validate_payload(scope):
    import json
    from pathlib import Path
    from ._bundle_closure import hold_bundle

    root = Path(__file__).resolve().parent
    hold_bundle(root, scope)
    manifest = json.loads((root/'bundle.json').read_text(encoding='utf-8'))
    if manifest.get('version') != _RELEASE_VERSION:
        raise RuntimeError('三渲二安装包身份不匹配')


def register():
    from contextlib import ExitStack

    with ExitStack() as scope:
        _validate_payload(scope)
        from . import toon_workflow_addon
        toon_workflow_addon.register()


def unregister():
    from . import toon_workflow_addon
    toon_workflow_addon.unregister()
