# SPDX-License-Identifier: GPL-3.0-or-later
"""Unified Blender 5.3 Toon Preset Library (Material + Outline Presets).

Manages built-in plugin presets shipped under `toon_workflow_addon/presets/`
(`material_presets/` and `outline_presets/`) alongside user-authored custom
presets stored in Blender's writable user config directory so saving custom
presets never invalidates the signed `bundle.json` payload manifest.

Importing this module never requires `bpy` at module import time.
"""
import colorsys
import copy
import json
import math
import re
import uuid
from pathlib import Path


OUTLINE_SCHEMA = 'toon-outline-preset.v1'
MATERIAL_SCHEMA = 'toon-template-library-v1'
PROMPT_TEMPLATE_SCHEMA = 'toon-texture-prompt-template.v1'
STATE_KEY = 'toon53_outline_preset_state'

BUILTIN_ROOT = Path(__file__).resolve().parent / 'presets'
BUILTIN_OUTLINE_DIR = BUILTIN_ROOT / 'outline_presets'
BUILTIN_MATERIAL_DIR = BUILTIN_ROOT / 'material_presets'
BUILTIN_PROMPT_DIR = BUILTIN_ROOT / 'texture_prompt_templates'

ALL_LINE_CATEGORIES = [
    'outline', 'object', 'intersection', 'smooth',
    'material', 'selected_edge', 'normal_angle', 'wireframe',
]

# Multi-language CN / EN / JP semantic classifiers for MU / anime character rigs
_RE_EXCLUDE_OBJ = re.compile(
    r'鼻影面片|鼻影|nose[_\-\s]?shadow|viewport[_\-\s]?preview|preview[_\-\s]?line|'
    r'head[_\-\s]?ref|skull[_\-\s]?ref|头颅|参照|^wgt[-_]|^cs[-_]|^ic[-_]|'
    r'rig[_\-\s]?helper|proxy|collider|cage|floor|ground|backdrop|camera|light|sun|studio',
    re.I,
)
_RE_EXCLUDE_MAT = re.compile(
    r'鼻影|nose[_\-\s]?shadow|眼部阴影|eye[_\-\s]?shadow[_\-\s]?overlay|overlay[_\-\s]?shadow|'
    r'shadow[_\-\s]?proxy|collider|backdrop',
    re.I,
)
_RE_FRONT_HAIR = re.compile(r'前发|刘海|前髪|bangs|front[_\-\s]?hair|hair[_\-\s]?front|maegami|mu基础三渲二', re.I)
_RE_BACK_HAIR = re.compile(r'后发|後髪|back[_\-\s]?hair|hair[_\-\s]?back|ushiro', re.I)
_RE_ANY_HAIR = re.compile(r'发|髪|hair|bangs|ponytail|twintail|ahoge|呆毛|发束|辫', re.I)
_RE_BROW = re.compile(r'眉|brow|eyebrow|mayu', re.I)
_RE_EYESHADOW = re.compile(r'眼影|双眼皮|eyeshadow|eyelid|crease|futae', re.I)
_RE_LOWER_LASH = re.compile(r'下睫|lower[_\-\s]?lash|bottom[_\-\s]?lash', re.I)
_RE_UPPER_LASH = re.compile(r'上睫|睫毛|eyelash|upper[_\-\s]?lash|lash|matsuge', re.I)
_RE_IRIS = re.compile(r'瞳|虹膜|iris|pupil|hitomi', re.I)
_RE_FANG = re.compile(r'虎牙|fang', re.I)
_RE_SKIN_FACE_BODY = re.compile(
    r'面部|头部|脸型|脸|颜|顔|皮肤|肌肤|躯干|身体|素体|手部|手型|脚模|脚型|口腔|牙齿|舌|眼白|眼部|'
    r'face|skin|body|torso|head|hand|foot|feet|mouth|teeth|tongue|sclera|eyeball|eye[_\-\s]?white|hada|kao',
    re.I,
)
_RE_CLOTH_ACC = re.compile(
    r't恤|恤|衣|服|裙|裤|袜|鞋|领|结|丝带|蝴蝶结|校服|制服|外套|毛衣|马甲|发卡|发饰|饰品|包|扣|'
    r'shirt|cloth|dress|skirt|pant|sock|shoe|uniform|blazer|jacket|sweater|ribbon|tie|bow|acc|hairpin|pin|hat|glove',
    re.I,
)


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _slug(text):
    raw = re.sub(r'[^0-9A-Za-z_\-\u4e00-\u9fff]+', '_', str(text or '').strip()).strip('_')
    return raw[:64] if raw else 'custom_preset'


def user_presets_root(*, create=False):
    """Writable user preset directory outside the signed bundle.json tree."""
    root = None
    try:
        import bpy
        res = bpy.utils.user_resource('CONFIG', path='toon_workflow_presets', create=create)
        if res:
            root = Path(res)
    except Exception:
        root = None
    if root is None:
        root = Path.home() / '.blender_ai' / 'toon_workflow_presets'
    if create:
        (root / 'outline_presets').mkdir(parents=True, exist_ok=True)
        (root / 'material_presets').mkdir(parents=True, exist_ok=True)
        (root / 'texture_prompt_templates').mkdir(parents=True, exist_ok=True)
    return root


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _resolve_outline_doc(doc, visited=None):
    """Resolve optional single-chain `inherits` for built-in/custom outline presets."""
    visited = set() if visited is None else set(visited)
    pid = doc.get('preset_id', '')
    if pid in visited:
        raise ValueError('描边预设继承存在循环引用：' + pid)
    visited.add(pid)
    parent_id = doc.get('inherits')
    if not parent_id:
        return copy.deepcopy(doc)
    parent = load_outline_preset(parent_id, _visited=visited)
    merged = copy.deepcopy(parent)
    for key, val in doc.items():
        if key == 'inherits':
            continue
        if key == 'distance_scaling' and isinstance(val, dict) and isinstance(merged.get('distance_scaling'), dict):
            merged['distance_scaling'].update(copy.deepcopy(val))
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _scan_outline_files():
    entries = {}
    search_dirs = [(BUILTIN_OUTLINE_DIR, True)]
    u_dir = user_presets_root(create=False) / 'outline_presets'
    if u_dir.is_dir():
        search_dirs.append((u_dir, False))
    for folder, is_builtin in search_dirs:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob('*.json')):
            try:
                raw = _read_json(p)
                if raw.get('schema') != OUTLINE_SCHEMA:
                    continue
                pid = str(raw.get('preset_id') or p.stem)
                entries[pid] = {
                    'preset_id': pid,
                    'name': str(raw.get('name') or pid),
                    'category': 'OUTLINE',
                    'builtin': bool(is_builtin),
                    'version': str(raw.get('version') or '1.0'),
                    'path': str(p),
                    'paired_material_preset': raw.get('paired_material_preset') or '',
                    'distance_enabled_default': bool(raw.get('distance_scaling', {}).get('enabled_by_default', True)),
                    'notes': list(raw.get('notes') or []),
                }
            except Exception:
                continue
    return entries


def _scan_material_files():
    entries = {}
    search_dirs = [(BUILTIN_MATERIAL_DIR, True)]
    u_dir = user_presets_root(create=False) / 'material_presets'
    if u_dir.is_dir():
        search_dirs.append((u_dir, False))
    for folder, is_builtin in search_dirs:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob('*.json')):
            try:
                raw = _read_json(p)
                if raw.get('schema_version') != MATERIAL_SCHEMA:
                    continue
                pid = p.stem
                templates = [
                    {
                        'template_id': t['template_id'],
                        'name': t['name'],
                        'mode': t.get('settings', {}).get('mode', ''),
                        'tags': list(t.get('tags') or []),
                    }
                    for t in raw.get('templates', [])
                    if isinstance(t, dict) and 'template_id' in t and 'name' in t
                ]
                entries[pid] = {
                    'preset_id': pid,
                    'library_id': str(raw.get('library_id') or ''),
                    'name': str(raw.get('name') or pid),
                    'category': 'MATERIAL',
                    'builtin': bool(is_builtin),
                    'path': str(p),
                    'template_count': len(templates),
                    'templates': templates,
                }
            except Exception:
                continue
    return entries


def _scan_texture_prompt_files():
    entries = {}
    search_dirs = [(BUILTIN_PROMPT_DIR, True)]
    u_dir = user_presets_root(create=False) / 'texture_prompt_templates'
    if u_dir.is_dir():
        search_dirs.append((u_dir, False))
    for folder, is_builtin in search_dirs:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob('*.json')):
            try:
                raw = _read_json(p)
                if raw.get('schema') != PROMPT_TEMPLATE_SCHEMA:
                    continue
                pid = str(raw.get('preset_id') or p.stem)
                templates = [
                    {
                        'template_id': str(t['template_id']),
                        'name': str(t['name']),
                        'board_scope': str(t.get('board_scope') or ''),
                        'recommended_size': str(t.get('recommended_size') or '1K'),
                        'tags': list(t.get('tags') or []),
                    }
                    for t in raw.get('templates', [])
                    if isinstance(t, dict) and 'template_id' in t and 'name' in t and 'prompt_template' in t
                ]
                entries[pid] = {
                    'preset_id': pid,
                    'name': str(raw.get('name') or pid),
                    'category': 'TEXTURE_PROMPT',
                    'builtin': bool(is_builtin),
                    'version': str(raw.get('version') or '1.0'),
                    'path': str(p),
                    'template_count': len(templates),
                    'templates': templates,
                }
            except Exception:
                continue
    return entries


def list_outline_presets():
    """Return sorted list of built-in and user outline presets."""
    items = list(_scan_outline_files().values())
    items.sort(key=lambda r: (0 if r['builtin'] else 1, r['preset_id']))
    return items


def list_material_presets():
    """Return sorted list of built-in and user toon material preset libraries."""
    items = list(_scan_material_files().values())
    items.sort(key=lambda r: (0 if r['builtin'] else 1, r['preset_id']))
    return items


def list_texture_prompt_templates():
    """Return sorted list of built-in and user stylized texture prompt template packs."""
    items = list(_scan_texture_prompt_files().values())
    items.sort(key=lambda r: (0 if r['builtin'] else 1, r['preset_id']))
    return items


def list_all_presets():
    """Unified catalog of Material, Outline, and Texture Prompt templates managed by the plugin."""
    return {
        'builtin_root': str(BUILTIN_ROOT),
        'user_root': str(user_presets_root(create=False)),
        'outline_presets': list_outline_presets(),
        'material_presets': list_material_presets(),
        'texture_prompt_templates': list_texture_prompt_templates(),
    }


def load_texture_prompt_template(preset_id):
    """Load and validate a texture prompt template pack JSON by ID or absolute path."""
    path = Path(preset_id)
    if path.is_absolute() and path.is_file():
        raw = _read_json(path)
        _need(raw.get('schema') == PROMPT_TEMPLATE_SCHEMA, '不支持的贴图提示词模板格式：' + str(raw.get('schema')))
        return raw, path
    catalog = _scan_texture_prompt_files()
    _need(preset_id in catalog, '未找到贴图提示词模板库：' + str(preset_id))
    path = Path(catalog[preset_id]['path'])
    raw = _read_json(path)
    _need(raw.get('schema') == PROMPT_TEMPLATE_SCHEMA, '不支持的贴图提示词模板格式：' + str(raw.get('schema')))
    return raw, path


def render_texture_prompt(preset_id, template_id=None, *, palette_overrides=None):
    """Render one parameterized board prompt string with default or overridden palette tokens."""
    doc, _ = load_texture_prompt_template(preset_id)
    tpls = doc.get('templates') or []
    _need(bool(tpls), '提示词模板库为空：' + str(preset_id))
    chosen = (
        tpls[0]
        if not template_id
        else next((t for t in tpls if t.get('template_id') == template_id), None)
    )
    _need(chosen is not None, f'模板库 {preset_id} 中未找到分板模板：{template_id}')
    palette = dict(doc.get('default_palette') or {})
    if palette_overrides:
        for k, v in palette_overrides.items():
            palette[str(k)] = str(v)
    rendered = str(chosen['prompt_template'])
    for key, val in palette.items():
        rendered = rendered.replace('{{' + str(key) + '}}', str(val))
    return {
        'preset_id': str(doc.get('preset_id') or preset_id),
        'preset_name': str(doc.get('name') or preset_id),
        'template_id': str(chosen['template_id']),
        'template_name': str(chosen['name']),
        'recommended_size': str(chosen.get('recommended_size') or '1K'),
        'board_scope': str(chosen.get('board_scope') or ''),
        'palette': palette,
        'prompt': rendered,
        'iron_rules': list(doc.get('iron_rules') or []),
    }


def load_outline_preset(preset_id, *, _visited=None):
    """Load and resolve an outline preset by ID or explicit JSON file path."""
    path = Path(preset_id)
    if path.is_absolute() and path.is_file():
        raw = _read_json(path)
        _need(raw.get('schema') == OUTLINE_SCHEMA, '不支持的描边预设格式：' + str(raw.get('schema')))
        return _resolve_outline_doc(raw, visited=_visited)
    catalog = _scan_outline_files()
    _need(preset_id in catalog, '未找到描边预设：' + str(preset_id))
    raw = _read_json(catalog[preset_id]['path'])
    return _resolve_outline_doc(raw, visited=_visited)


def load_material_library(preset_id):
    """Load and validate a toon material preset library JSON by ID or path."""
    from . import templates
    path = Path(preset_id)
    if not (path.is_absolute() and path.is_file()):
        catalog = _scan_material_files()
        _need(preset_id in catalog, '未找到材质预设库：' + str(preset_id))
        path = Path(catalog[preset_id]['path'])
    doc = templates.normalize_document(_read_json(path))
    return doc, path


def _sample_curve_256(pts):
    """Pure-Python piecewise-linear 256-sample curve evaluator (no numpy required)."""
    xs = [float(p['x']) for p in pts]
    ys = [float(p['y']) for p in pts]
    out = []
    for i in range(256):
        t = i / 255.0
        if t <= xs[0]:
            out.append(ys[0])
        elif t >= xs[-1]:
            out.append(ys[-1])
        else:
            for k in range(len(xs) - 1):
                if xs[k] <= t <= xs[k + 1]:
                    span = xs[k + 1] - xs[k]
                    u = (t - xs[k]) / span if span > 1e-12 else 0.0
                    out.append(ys[k] + u * (ys[k + 1] - ys[k]))
                    break
    return out


def _make_taper_curve(y0, ymid, y1, enabled=True):
    pts = [
        {'x': 0.0, 'y': float(y0), 'handle': 'AUTO'},
        {'x': 0.5, 'y': float(ymid), 'handle': 'AUTO'},
        {'x': 1.0, 'y': float(y1), 'handle': 'AUTO'},
    ]
    return {
        'enabled': bool(enabled),
        'use_clip': True,
        'clip': [0.0, 0.0, 1.0, 1.0],
        'extend': 'HORIZONTAL',
        'tone': 'STANDARD',
        'black_level': [0.0, 0.0, 0.0],
        'white_level': [1.0, 1.0, 1.0],
        'points': pts,
        'samples': _sample_curve_256(pts),
    }


def _make_wmap(spec):
    from .backend import pencil as pencil_backend
    WBI = pencil_backend('wire_brush_import')
    if not spec:
        return WBI._disabled_map()
    return {
        'enabled': True,
        'selection_kind': 'name',
        'layer_name': str(spec['layer_name']),
        'layer_index': 0,
        'channel': 'mean_rgb',
        'encoding': 'linear_rgba',
        'missing': str(spec.get('missing', 'one')),
    }


def derive_ink_color(base_rgb, derivation_cfg, *, hidden=False):
    """Derive hue-consistent MYGO-style darkened ink RGB from a linear base RGB."""
    r, g, b = (max(0.0, min(1.0, float(c))) for c in base_rgb[:3])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    v_mult = float(derivation_cfg.get('value_mult', 0.40))
    s_mult = float(derivation_cfg.get('sat_mult', 1.15))
    min_luma = float(derivation_cfg.get('min_luma', 0.04))
    max_luma = float(derivation_cfg.get('max_luma', 0.28))
    warm = derivation_cfg.get('warm_shift', [1.0, 1.0, 1.0])

    new_v = max(min_luma, min(max_luma, v * v_mult))
    new_s = min(0.88, s * s_mult) if s > 0.03 else min(0.28, s + 0.10)
    if hidden:
        lift = float(derivation_cfg.get('hidden_lift', 0.18))
        new_v = min(0.55, new_v + lift * (1.0 - new_v))
        new_s = max(0.0, new_s * 0.88)

    rr, gg, bb = colorsys.hsv_to_rgb(h, new_s, new_v)
    rr = max(0.015, min(0.95, rr * float(warm[0])))
    gg = max(0.015, min(0.95, gg * float(warm[1])))
    bb = max(0.015, min(0.95, bb * float(warm[2])))
    return [round(rr, 4), round(gg, 4), round(bb, 4)]


def _sample_image_median_rgb(image):
    """Fast strided median RGB sample from a loaded/packed Blender Image."""
    try:
        import numpy as np
        w, h = int(image.size[0]), int(image.size[1])
        if w <= 0 or h <= 0:
            return None
        px = np.empty(w * h * 4, dtype=np.float32)
        image.pixels.foreach_get(px)
        arr = px.reshape((h, w, 4))
        step = max(1, int(math.sqrt((w * h) / 16000.0)))
        sub = arr[::step, ::step, :]
        mask = sub[:, :, 3] > 0.5
        rgb = sub[mask][:, :3] if mask.any() else sub.reshape((-1, 4))[:, :3]
        if len(rgb) == 0:
            return None
        med = np.median(rgb, axis=0)
        return [float(med[0]), float(med[1]), float(med[2])]
    except Exception:
        return None


def _extract_material_base_rgb(mat):
    """Best-effort read of a material's effective linear base color (read-only)."""
    if mat is None:
        return [0.5, 0.5, 0.5]
    nt = getattr(mat, 'node_tree', None)
    if nt is not None:
        # 1. Explicit MYGO / Toon shader inputs first
        for node_name in ('MYGO_Shader', 'MYGO_ColorGrade', 'ColorGrade'):
            nd = nt.nodes.get(node_name)
            if nd is None:
                continue
            for sock_name in ('Base Color', 'Lit Color', 'Color'):
                sock = nd.inputs.get(sock_name)
                if sock is None:
                    continue
                if sock.is_linked:
                    src = sock.links[0].from_node
                    if src.bl_idname == 'ShaderNodeTexImage' and src.image is not None:
                        rgb = _sample_image_median_rgb(src.image)
                        if rgb is not None:
                            return rgb
                elif hasattr(sock, 'default_value') and len(sock.default_value) >= 3:
                    return [float(sock.default_value[0]), float(sock.default_value[1]), float(sock.default_value[2])]
        # 2. First Image Texture node connected in tree (common for VRM / PMX / MU models)
        for nd in nt.nodes:
            if nd.bl_idname == 'ShaderNodeTexImage' and nd.image is not None:
                name_low = (nd.name + ' ' + nd.image.name).lower()
                if any(tok in name_low for tok in ('normal', 'rough', 'metal', 'sdf', 'mask', 'ao', 'bump', 'height')):
                    continue
                rgb = _sample_image_median_rgb(nd.image)
                if rgb is not None:
                    return rgb
        # 3. Principled / Diffuse / Emission default color
        for nd in nt.nodes:
            if nd.bl_idname in ('ShaderNodeBsdfPrincipled', 'ShaderNodeBsdfDiffuse', 'ShaderNodeEmission'):
                for sock_name in ('Base Color', 'Color'):
                    sock = nd.inputs.get(sock_name)
                    if sock is not None and hasattr(sock, 'default_value') and len(sock.default_value) >= 3:
                        return [float(sock.default_value[0]), float(sock.default_value[1]), float(sock.default_value[2])]
    dc = getattr(mat, 'diffuse_color', (0.5, 0.5, 0.5, 1.0))
    return [float(dc[0]), float(dc[1]), float(dc[2])]


def _classify_material_role(name):
    """Classify one material name into one of the 7 canonical outline roles (or excluded)."""
    if _RE_EXCLUDE_MAT.search(name):
        return 'EXCLUDED'
    if _RE_BROW.search(name):
        return '05_Eyebrow'
    if _RE_EYESHADOW.search(name):
        return '06_Eyeshadow_Crease'
    if _RE_LOWER_LASH.search(name):
        return '04_LowerLash'
    if _RE_UPPER_LASH.search(name) or _RE_IRIS.search(name):
        return '03_UpperLash_Iris'
    if _RE_FRONT_HAIR.search(name) or _RE_BACK_HAIR.search(name) or _RE_ANY_HAIR.search(name):
        return '01_Hair'
    if _RE_CLOTH_ACC.search(name):
        return '07_Cloth_Acc'
    if _RE_SKIN_FACE_BODY.search(name) or _RE_FANG.search(name):
        return '02_Skin_FaceBody'
    return '07_Cloth_Acc'


def _classify_object_hint(name):
    if _RE_EXCLUDE_OBJ.search(name):
        return 'EXCLUDED'
    if _RE_FANG.search(name):
        return '02_Skin_FaceBody'
    if _RE_LOWER_LASH.search(name):
        return '04_LowerLash'
    if _RE_UPPER_LASH.search(name) or _RE_IRIS.search(name):
        return '03_UpperLash_Iris'
    if _RE_BROW.search(name):
        return '05_Eyebrow'
    if _RE_EYESHADOW.search(name):
        return '06_Eyeshadow_Crease'
    if _RE_FRONT_HAIR.search(name) or _RE_BACK_HAIR.search(name) or _RE_ANY_HAIR.search(name):
        return '01_Hair'
    if _RE_CLOTH_ACC.search(name):
        return '07_Cloth_Acc'
    if _RE_SKIN_FACE_BODY.search(name):
        return '02_Skin_FaceBody'
    return None


def _is_excluded_collection(obj):
    cols = getattr(obj, 'users_collection', ())
    if cols and all(getattr(c, 'hide_render', False) for c in cols):
        return True
    for col in cols:
        if 'Preview_Lines' in col.name or 'MYGO_Viewport_Preview_Lines' in col.name:
            return True
    return False


def detect_character_roles(scene, *, character_objects=None):
    """Auto-map scene character meshes & materials into the 7 canonical MU outline roles.

    Uses hybrid object/material binding:
      - Dedicated single-role meshes (hair, lash meshes, T-shirt, skirt, shoes...) bind via `objects`
        (supporting N-to-1 clothing/accessory aggregation automatically).
      - Multi-role combined meshes (e.g. a Head mesh holding Face + Brow + Eyeshadow + Iris slots)
        bind each sub-role via `materials` so single-mesh VRM/PMX/MU rigs work cleanly too!
    """
    import bpy

    if character_objects:
        objs = [
            (bpy.data.objects[o] if isinstance(o, str) else o)
            for o in character_objects
            if (o in bpy.data.objects if isinstance(o, str) else o is not None)
        ]
        objs = [o for o in objs if o.type == 'MESH']
    else:
        vl = scene.view_layers[0] if len(scene.view_layers) else None
        pool = list(vl.objects) if vl is not None else list(scene.objects)
        objs = [
            o for o in pool
            if o.type == 'MESH' and not o.hide_render and not _is_excluded_collection(o)
            and (vl is None or o.visible_get(view_layer=vl))
        ]

    roles = {
        rid: {'objects': [], 'materials': [], 'vertex_color_attrs': []}
        for rid in (
            '01_Hair', '02_Skin_FaceBody', '03_UpperLash_Iris',
            '04_LowerLash', '05_Eyebrow', '06_Eyeshadow_Crease', '07_Cloth_Acc',
        )
    }
    excluded_objects = []
    front_hair_materials = []
    occluder_materials = []
    all_char_materials = []
    seen_mats = set()

    for obj in objs:
        obj_hint = _classify_object_hint(obj.name)
        if obj_hint == 'EXCLUDED':
            excluded_objects.append(obj.name)
            continue

        # Determine actually used local materials on this mesh
        used_idx = {p.material_index for p in obj.data.polygons} if obj.data and len(obj.data.polygons) else set()
        mat_roles = []
        obj_mats = []
        for idx, slot in enumerate(obj.material_slots):
            mat = slot.material
            if mat is None or (used_idx and idx not in used_idx):
                continue
            mrole = _classify_material_role(mat.name)
            if mrole == 'EXCLUDED':
                continue
            obj_mats.append((mat, mrole))
            mat_roles.append(mrole)
            if mat.name not in seen_mats:
                seen_mats.add(mat.name)
                all_char_materials.append((mat, mrole))

        if not obj_mats:
            if obj_hint and obj_hint in roles:
                roles[obj_hint]['objects'].append(obj.name)
            else:
                roles['07_Cloth_Acc']['objects'].append(obj.name)
            continue

        unique_mroles = set(mat_roles)
        # Hybrid rule:
        # 1. If obj_hint is explicit (e.g. fang, hair mesh, lash mesh, T-shirt) AND doesn't mix brow/eyeshadow/skin:
        #    bind whole object to its role!
        # 2. If mesh contains multiple distinct roles (e.g. Head mesh with Face + Brow + Eyeshadow):
        #    bind each material to its exact role!
        if len(unique_mroles) == 1:
            only_role = next(iter(unique_mroles))
            # Prefer material binding for Eyebrow & Eyeshadow (so dual-channel anti-bleed mask matches by material)
            if only_role in ('05_Eyebrow', '06_Eyeshadow_Crease', '02_Skin_FaceBody') and obj_hint != '02_Skin_FaceBody':
                for mat, mrole in obj_mats:
                    if mat.name not in roles[mrole]['materials']:
                        roles[mrole]['materials'].append(mat.name)
            else:
                target_role = obj_hint if (obj_hint in roles and obj_hint != '07_Cloth_Acc') else only_role
                if obj.name not in roles[target_role]['objects']:
                    roles[target_role]['objects'].append(obj.name)
        else:
            # Multi-material mesh -> split cleanly by material role
            for mat, mrole in obj_mats:
                if mat.name not in roles[mrole]['materials']:
                    roles[mrole]['materials'].append(mat.name)

    # Collect vertex color attributes present per role
    known_wmaps = {'描边控制', '穿插控制', '五官控制', '衣缝控制'}
    mat_to_objs = {}
    for obj in objs:
        if obj.name in excluded_objects:
            continue
        for slot in obj.material_slots:
            if slot.material:
                mat_to_objs.setdefault(slot.material.name, []).append(obj)

    for rid, info in roles.items():
        attrs = set()
        related_objs = [bpy.data.objects[n] for n in info['objects'] if n in bpy.data.objects]
        for mn in info['materials']:
            related_objs.extend(mat_to_objs.get(mn, []))
        for o in related_objs:
            if o.data:
                for a in o.data.attributes:
                    if a.name in known_wmaps:
                        attrs.add(a.name)
        info['vertex_color_attrs'] = sorted(attrs)

    # Identify front-hair vs non-front-hair opaque occluder materials for 360° anti-bleed mask
    for mat, mrole in all_char_materials:
        if _RE_FRONT_HAIR.search(mat.name) and not _RE_BACK_HAIR.search(mat.name):
            front_hair_materials.append(mat.name)
        elif mrole not in ('05_Eyebrow', '06_Eyeshadow_Crease'):
            occluder_materials.append(mat.name)

    # Fallback: if no explicit front hair material was named, treat first hair material as front hair
    if not front_hair_materials:
        for mat, mrole in all_char_materials:
            if mrole == '01_Hair' and not _RE_BACK_HAIR.search(mat.name):
                front_hair_materials.append(mat.name)
                if mat.name in occluder_materials:
                    occluder_materials.remove(mat.name)
                break

    active_roles = [rid for rid, info in roles.items() if info['objects'] or info['materials']]
    return {
        'roles': roles,
        'active_roles': active_roles,
        'excluded_objects': excluded_objects,
        'front_hair_materials': front_hair_materials,
        'occluder_materials': occluder_materials,
        'total_character_materials': len(all_char_materials),
    }


def apply_outline_preset(
    scene,
    preset_id='mygo_mu_1080p_standard',
    *,
    distance_mode='PRESET',
    shot_scale=1.0,
    ink_mode='AUTO_FROM_BASE',
    role_overrides=None,
    character_objects=None,
    qualify_witness=True,
):
    """Apply a clean multi-role MYGO/MU outline preset onto `scene`.

    Args:
      preset_id: Built-in/user preset ID or absolute path to `toon-outline-preset.v1` JSON.
      distance_mode: 'PRESET' (use preset default), 'BOUNDED' (enable [1.6m,9.0m] curves),
                     or 'FAST_RELATIVE' (disable distance reduction for ~2.5x batch speed).
      shot_scale: Non-destructive global `width_multiplier` (1.0=standard, 0.75=portrait, etc.).
      ink_mode: 'AUTO_FROM_BASE' (hue-consistent MYGO ink derived from target materials)
                or 'EXPLICIT_PALETTE' (exact RGB colors recorded in preset).
      role_overrides: Optional dict `{role_id: {'objects': [...], 'materials': [...]}}`.
      character_objects: Optional list of target character mesh objects/names.
      qualify_witness: Re-qualify Blender 5.3 native_surface_witness if present.
    """
    import bpy
    from .backend import pencil as pencil_backend
    from . import joint_line_adapter as jla
    from . import line_material_colors as lmc
    from . import line_material_ui as lmui

    _need(scene is not None and scene.is_editable and scene.library is None and scene.override_library is None,
          '需要当前场景中的本地可编辑 Scene')
    _need(hasattr(scene, 'toon_viewport_preview'), '请先启用三渲二工作台插件')
    _need(distance_mode in ('PRESET', 'BOUNDED', 'FAST_RELATIVE'), '未知距离缩放模式：' + str(distance_mode))
    _need(ink_mode in ('AUTO_FROM_BASE', 'EXPLICIT_PALETTE'), '未知线色模式：' + str(ink_mode))
    shot_scale = float(shot_scale)
    _need(0.25 <= shot_scale <= 4.0 and math.isfinite(shot_scale), '景别倍率需在 0.25 至 4.0 之间')

    preset = load_outline_preset(preset_id)
    det = detect_character_roles(scene, character_objects=character_objects)
    role_map = copy.deepcopy(det['roles'])
    if role_overrides:
        for rid, ov in role_overrides.items():
            if rid in role_map and isinstance(ov, dict):
                if 'objects' in ov:
                    role_map[rid]['objects'] = list(ov['objects'])
                if 'materials' in ov:
                    role_map[rid]['materials'] = list(ov['materials'])

    # Filter preset roles to non-empty bindings
    active_specs = []
    for rspec in preset['roles']:
        rid = rspec['role_id']
        binding = role_map.get(rid, {'objects': [], 'materials': []})
        objs = [n for n in binding.get('objects', []) if n in bpy.data.objects]
        mats = [n for n in binding.get('materials', []) if n in bpy.data.materials]
        if objs or mats:
            active_specs.append((rspec, objs, mats))
    _need(bool(active_specs), '当前场景未识别到任何可绑定描边的角色网格或材质')

    tvp_addon = pencil_backend('addon')
    FA = pencil_backend('file_authoring')
    GL = pencil_backend('group_lifecycle')
    ES = pencil_backend('edge_sources')
    IXS = pencil_backend('ix_sources')
    WBI = pencil_backend('wire_brush_import')
    BE = pencil_backend('brush_effects')
    LH = pencil_backend('line_hierarchy')
    LF = pencil_backend('line_functions')
    LFUI = pencil_backend('line_function_ui')
    P4STYLE = pencil_backend('style')
    SB = pencil_backend('source_bindings')
    CC = pencil_backend('chain_controls')
    MAC = pencil_backend('map_amount_controls')
    DC = pencil_backend('dash_controls')
    sel_ref = pencil_backend('selector_capture').reference

    ref_w, ref_h = preset.get('reference_resolution', [1920, 1080])
    dist_cfg = preset.get('distance_scaling', {})
    use_distance = (
        bool(dist_cfg.get('enabled_by_default', True))
        if distance_mode == 'PRESET'
        else (distance_mode == 'BOUNDED')
    )
    curves_dict = dist_cfg.get('curves', {})
    cov_factor = float(preset.get('coverage_extent_factor', 1.0))
    size_mode = str(preset.get('size_mode', 'RELATIVE'))
    rprof_cfg = preset.get('raster_profile', {
        'coverage_profile': 'pixel_box.v1', 'feather_px': 1.0, 'post_filter_sigma': 0.0,
    })

    # 1. Bootstrap 100% clean toon.autonomous-style.v1 document (ZERO legacy ghost groups!)
    wrapped = FA.new_document(width=int(ref_w), height=int(ref_h), label=active_specs[0][0]['label'])
    doc = wrapped['document']
    recipe = wrapped['recipe']
    gids = [doc['request']['boundary']['groups'][0]['id']]
    for rspec, _, _ in active_specs[1:]:
        doc, _, _, rep = GL.migrate(doc, recipe, {'action': 'NEW', 'label': rspec['label']})
        gids.append(rep['group'])

    brush_effect_rows = {}
    hierarchy_lines = []
    chain_overrides = {}
    lmc_policies = []
    dual_channel_mats = []
    seen_policy_mats = set()

    for (rspec, objs, mats), gid in zip(active_specs, gids):
        bg = next(g for g in doc['request']['boundary']['groups'] if g['id'] == gid)
        eg = next(g for g in doc['inputs']['projection']['editor_document']['groups'] if g['uid'] == gid)
        own_row = next(r for r in doc['request']['group_lifecycle']['authored'] if r['group'] == gid)
        edge_row = next(r for r in doc['request']['edge_sources']['groups'] if r['group'] == gid)
        ix_row = next(r for r in doc['request']['intersection_sources']['groups'] if r['group'] == gid)
        sel_row = next(r for r in doc['request']['selector_bindings']['groups'] if r['group'] == gid)

        bg['size_mode'] = eg['size_mode'] = size_mode
        bg['coverage_extent_factor'] = eg['coverage_extent_factor'] = cov_factor
        bg['initial_scale_ex'] = eg['initial_scale_ex'] = 1.0
        bg['visible_enabled'] = eg['visible_enabled'] = bool(rspec.get('vis', True))
        bg['hidden_enabled'] = eg['hidden_enabled'] = bool(rspec.get('hid', False))
        bg['priority'] = eg['priority'] = int(rspec.get('priority', 0))

        sel_row['enabled'] = True
        sel_row['objects'] = [sel_ref(bpy.data.objects[n]) for n in objs]
        sel_row['materials'] = [sel_ref(bpy.data.materials[n]) for n in mats]
        sel_row['collections'] = []

        # Collect representative materials for ink color derivation
        role_mats = [bpy.data.materials[mn] for mn in mats]
        for oname in objs:
            o = bpy.data.objects[oname]
            for sl in o.material_slots:
                if sl.material and sl.material not in role_mats and _classify_material_role(sl.material.name) != 'EXCLUDED':
                    role_mats.append(sl.material)

        # Compute role default ink colors
        deriv_cfg = rspec.get('ink_derivation') or {}
        if ink_mode == 'AUTO_FROM_BASE' and role_mats and deriv_cfg:
            rep_rgb = _extract_material_base_rgb(role_mats[0])
            auto_vis_rgb = derive_ink_color(rep_rgb, deriv_cfg, hidden=False)
            auto_hid_rgb = derive_ink_color(rep_rgb, deriv_cfg, hidden=True)
        else:
            auto_vis_rgb = None
            auto_hid_rgb = None

        # Configure edge routes
        for rt in edge_row['routes']:
            rt['enabled'] = False
            rt['mode'] = 'DEFAULT'
            rt['slot'] = ES.slot_for(GL.identity(gid, rt['channel'], 'DEFAULT'))
        for rdef in rspec.get('routes', []):
            cat, ch = rdef['category'], rdef['channel']
            rt = next(r for r in edge_row['routes'] if r['category'] == cat and r['channel'] == ch)
            rt['enabled'] = bool(rdef['enabled'])
            rt['mode'] = str(rdef['mode'])
            rt['include_open'] = bool(rdef.get('include_open', True))
            rt['min_angle'] = float(rdef.get('min_angle', 30.0))
            rt['max_angle'] = float(rdef.get('max_angle', 180.0))
            b_role = cat if rt['mode'] == 'SPECIFIC' else 'DEFAULT'
            actual = GL._add_brush(doc, own_row, ch, b_role)
            rt['slot'] = ES.slot_for(actual)

        # Configure intersection sources
        ix_en = bool(rspec.get('ix_enabled', False))
        ix_row['enabled'] = ix_en
        for ch in ('VISIBLE', 'HIDDEN'):
            if ch == 'VISIBLE' and ix_en:
                mode = str(rspec.get('ix_vis_mode', 'SPECIFIC'))
                en = True
            else:
                mode = 'DEFAULT'
                en = bool(rspec.get('ix_hid_enabled', False))
            b_role = 'intersection' if mode == 'SPECIFIC' else 'DEFAULT'
            actual = GL._add_brush(doc, own_row, ch, b_role)
            slot = IXS.slot_for(actual)
            ix_row['routes'][ch] = {'enabled': en, 'mode': mode, 'slot': slot}
            if slot not in ix_row['authors']:
                ix_row['authors'][slot] = {
                    'actual': actual, 'source_brush': actual,
                    'source_channel': ch, 'source_mode': mode,
                    'brush': {}, 'curves': {}, 'reference_units': 1.0,
                }

        # Configure brushes & distance reduction curves
        for key, bcfg in rspec.get('brushes', {}).items():
            ch, b_role = key.split(':', 1)
            actual = GL._add_brush(doc, own_row, ch, b_role)
            slot = ES.slot_for(actual)
            eb = eg['brushes'][slot]
            eb['native_size'] = float(bcfg['native_size'])
            eb['blend_amount'] = float(bcfg['blend_amount'])

            if auto_vis_rgb is not None:
                if ch == 'HIDDEN' and rspec.get('dual_channel_eye_through'):
                    color_rgb = list(auto_hid_rgb)
                elif rspec['role_id'] == '02_Skin_FaceBody' and b_role == 'smooth':
                    color_rgb = [round(c * 0.78, 4) for c in auto_vis_rgb]
                else:
                    color_rgb = list(auto_vis_rgb)
            else:
                color_rgb = list(bcfg['color'])

            eb['color'] = color_rgb
            eb['width_map'] = _make_wmap(bcfg.get('wmap'))
            eb['alpha_map'] = WBI._disabled_map()
            if rspec.get('taper') and b_role != 'intersection':
                eb['size_curve'] = _make_taper_curve(0.95, 1.0, 0.85, enabled=True)
                eb['alpha_curve'] = _make_taper_curve(0.85, 1.0, 0.95, enabled=True)
            bg[slot] = WBI.project_editor_brush(eb)
            if ch == 'VISIBLE' and b_role == 'DEFAULT':
                b_uid = eg['brushes']['brush']['uid']
                eg['brushes']['brush'] = copy.deepcopy(eb)
                eg['brushes']['brush']['uid'] = b_uid
                bg['brush'] = WBI.project_editor_brush(eb)
            for lr in doc['request']['layers']:
                if lr['group_id'] == gid and lr['brush_id'] == actual:
                    lr['color'] = list(color_rgb) + [float(bcfg['blend_amount'])]

            be_row = BE.defaults()
            if bcfg.get('weld') is not None:
                be_row['chain']['weld_edges'] = bool(bcfg['weld'])
            red_key = bcfg.get('red')
            if use_distance and red_key and red_key in curves_dict:
                rc = copy.deepcopy(curves_dict[red_key])
                rc['enabled'] = True
                be_row['reduction']['VISIBLE']['size'] = copy.deepcopy(rc)
                be_row['reduction']['HIDDEN']['size'] = copy.deepcopy(rc)
            else:
                be_row['reduction']['VISIBLE']['size']['enabled'] = False
                be_row['reduction']['HIDDEN']['size']['enabled'] = False
            brush_effect_rows[actual] = BE.checked(be_row)

            max_gap = float(rspec.get('max_gap_px', 0.0))
            if max_gap > 0.0:
                chain_overrides[actual] = max_gap

        GL._sync_ix(doc, gid)
        hierarchy_lines.append({
            'id': rspec['line_id'],
            'name': rspec['role_id'],
            'priority': int(rspec.get('priority', 0)),
            'enabled': True,
            'slots': [gid],
            'size_mode': size_mode,
            'antialiasing': None,
            'oversampling': None,
            'off_screen_distance': 300.0,
            'elements_only': False,
        })

        # Build per-material ink policies for line_material_colors
        is_dual = bool(rspec.get('dual_channel_eye_through', False))
        for mat in role_mats:
            if is_dual:
                dual_channel_mats.append(mat.name)
            if mat.name in seen_policy_mats:
                continue
            seen_policy_mats.add(mat.name)
            if ink_mode == 'AUTO_FROM_BASE' and deriv_cfg:
                m_rgb = derive_ink_color(_extract_material_base_rgb(mat), deriv_cfg, hidden=False)
            else:
                m_rgb = list(rspec['brushes']['VISIBLE:DEFAULT']['color'])
            pid_slug = _slug(f"mu-ink-{rspec['role_id'].lower()}-{len(lmc_policies)}")
            if rspec['role_id'] == '02_Skin_FaceBody' and re.search(r'面|脸|face|kao', mat.name, re.I):
                lmc_policies.append({
                    'id': pid_slug + '-nose',
                    'material': {'name': mat.name, 'library': None},
                    'groups': [],
                    'categories': ['smooth'],
                    'source': {'kind': 'AUTHOR_RGB', 'color': [round(c * 0.78, 4) for c in m_rgb]},
                    'amount': 1.0,
                    'gain': 1.0,
                    'tint': [1.0, 1.0, 1.0],
                })
            lmc_policies.append({
                'id': pid_slug,
                'material': {'name': mat.name, 'library': None},
                'groups': [],
                'categories': list(ALL_LINE_CATEGORIES),
                'source': {'kind': 'AUTHOR_RGB', 'color': m_rgb},
                'amount': 0.0 if is_dual else 1.0,
                'gain': 1.0,
                'tint': [1.0, 1.0, 1.0],
            })

    doc['request']['selector_bindings']['order'] = list(gids)
    doc['request']['brush_effects'] = {'schema': BE.SCHEMA, 'brushes': brush_effect_rows}
    doc['request']['line_hierarchy'] = {
        'schema': LH.SCHEMA,
        'lines': hierarchy_lines,
        'merge_domains': [],
        'merge_groups': [],
    }
    doc['request']['toon_line_raster_profiles'] = {
        'schema': 'toon.line-raster-profiles.v1',
        'profiles': [{
            'groups': list(gids),
            'coverage_profile': str(rprof_cfg.get('coverage_profile', 'pixel_box.v1')),
            'feather_px': float(rprof_cfg.get('feather_px', 1.0)),
            'post_filter_sigma': float(rprof_cfg.get('post_filter_sigma', 0.0)),
        }],
    }
    doc['inputs']['projection']['editor_document']['active_group'] = gids[0]
    doc['inputs']['projection']['editor_document']['revision'] = 1

    bindings = SB.recover(doc)
    chains = CC.seed_controls(bindings)
    for actual, gap in chain_overrides.items():
        if actual in chains['brushes']:
            chains['brushes'][actual]['max_gap_px'] = gap
            chains['brushes'][actual]['boundary_enabled'] = True
            chains['brushes'][actual]['policy']['line_direction_degrees'] = -30.0
            chains['brushes'][actual]['policy']['split_angle_degrees'] = 90.0
    chains = CC.normalize_controls(bindings, chains)
    amounts = MAC.normalize(bindings, MAC.defaults(bindings))
    dashes = DC.normalize(bindings, DC.defaults(bindings))

    tvp_addon.set_preset(
        scene, doc, recipe,
        chain_controls_payload=chains,
        map_amounts_payload=amounts,
        dash_patterns_payload=dashes,
    )
    scene.toon_viewport_preview.visibility = 'BOTH' if dual_channel_mats else 'VISIBLE'
    scene.toon_viewport_preview.width_multiplier = shot_scale
    scene.toon_viewport_preview.opacity = 1.0

    # Configure 360° eye-through anti-bleed mask container automatically
    lf_count = 0
    if dual_channel_mats and det['occluder_materials']:
        lf_mask = LF.default('mygo-lf-mask-non-fronthair')
        lf_mask['materials'] = [
            sel_ref(bpy.data.materials[n]) for n in det['occluder_materials'] if n in bpy.data.materials
        ]
        lf_mask['mask_hidden_lines_of_targets'] = True
        lf_mask['mask_materials'] = [
            sel_ref(bpy.data.materials[n]) for n in sorted(set(dual_channel_mats)) if n in bpy.data.materials
        ]
        LFUI.set_functions(scene, {'containers': [lf_mask]})
        lf_count = 1
    else:
        LFUI.set_functions(scene, {'containers': []})

    if lmc_policies:
        lmui.set_payload(scene, {'schema': 'toon.line-material-colors.v2', 'policies': lmc_policies})

    # Clean up orphaned reclaimable preset text blocks
    active_txt = scene.toon_viewport_preview.preset_text
    for t in list(bpy.data.texts):
        if t != active_txt and (
            t.get('toon_viewport_preview_reclaimable')
            or t.name.startswith(('.toon_material_ink.', '.toon_viewport_style.'))
        ):
            if t.users == 0:
                bpy.data.texts.remove(t)

    # Full validation gate
    final_wrapped = json.loads(active_txt.as_string())
    FA.checked(final_wrapped)
    plan = P4STYLE.compile_preset(final_wrapped['document'], final_wrapped['recipe'])
    rprof = jla.raster_profiles(plan)
    resolved_ink = lmc.resolve(scene, plan)
    lmc.validate_receipt(resolved_ink)

    witness_count = 0
    if qualify_witness:
        try:
            from . import native_surface_witness as nsw
            for mat in bpy.data.materials:
                if mat.node_tree and any(n.bl_idname == 'ShaderNodeLightAccumulation' for n in mat.node_tree.nodes):
                    nsw.qualify(scene, mat)
                    if nsw.valid(mat.node_tree):
                        witness_count += 1
        except Exception:
            pass

    state = {
        'schema': OUTLINE_SCHEMA,
        'preset_id': preset['preset_id'],
        'preset_name': preset['name'],
        'distance_mode': 'BOUNDED' if use_distance else 'FAST_RELATIVE',
        'shot_scale': shot_scale,
        'ink_mode': ink_mode,
        'group_count': len(plan['groups']),
        'active_roles': [r['role_id'] for r, _, _ in active_specs],
        'anti_bleed_containers': lf_count,
        'ink_policies': len(lmc_policies),
    }
    scene[STATE_KEY] = json.dumps(state, ensure_ascii=False)

    return {
        'status': 'applied',
        **state,
        'raster_profiles_ok': all(v['coverage_profile'] == 'pixel_box.v1' for v in rprof.values()),
        'witness_qualified': witness_count,
        'role_bindings': {
            r['role_id']: {'objects': objs, 'materials': mats}
            for r, objs, mats in active_specs
        },
        'front_hair_materials': det['front_hair_materials'],
        'occluder_count': len(det['occluder_materials']),
    }


def save_outline_preset(scene, preset_id, name, *, description='', paired_material_preset='cel3_mygo_standard'):
    """Capture the current scene's Pencil+ 4 outline setup into a reusable user outline preset JSON."""
    from .backend import pencil as pencil_backend

    _need(scene is not None and hasattr(scene, 'toon_viewport_preview'), '请先启用三渲二工作台插件')
    active_txt = scene.toon_viewport_preview.preset_text
    _need(active_txt is not None, '当前场景尚无已应用的 Pencil+ 4 描边预设')
    slug_id = _slug(preset_id or name)
    _need(slug_id not in {p['preset_id'] for p in list_outline_presets() if p['builtin']},
          '不能覆盖插件内置预设，请使用新的自定义预设标识：' + slug_id)

    wrapped = json.loads(active_txt.as_string())
    doc = wrapped['document']
    req = doc['request']
    ed = doc['inputs']['projection']['editor_document']
    GL = pencil_backend('group_lifecycle')
    ES = pencil_backend('edge_sources')
    BE = pencil_backend('brush_effects')

    lines = req.get('line_hierarchy', {}).get('lines', [])
    line_by_gid = {}
    for ln in lines:
        for gid in ln.get('slots', []):
            line_by_gid[gid] = ln

    be_brushes = req.get('brush_effects', {}).get('brushes', {})
    chains = req.get('chain_controls', {}).get('brushes', {})
    saved_curves = {}
    any_red_enabled = False
    roles_out = []

    for idx, bg in enumerate(req.get('boundary', {}).get('groups', [])):
        gid = bg['id']
        eg = next((g for g in ed.get('groups', []) if g['uid'] == gid), None)
        edge_row = next((r for r in req.get('edge_sources', {}).get('groups', []) if r['group'] == gid), None)
        ix_row = next((r for r in req.get('intersection_sources', {}).get('groups', []) if r['group'] == gid), None)
        if eg is None or edge_row is None:
            continue
        ln = line_by_gid.get(gid, {})
        role_id = str(ln.get('name') or bg.get('label') or f'Role_{idx+1:02d}')
        routes_out = []
        for rt in edge_row.get('routes', []):
            if rt.get('enabled'):
                routes_out.append({
                    'category': rt['category'],
                    'channel': rt['channel'],
                    'enabled': True,
                    'mode': rt['mode'],
                    'include_open': bool(rt.get('include_open', True)),
                    'min_angle': float(rt.get('min_angle', 30.0)),
                    'max_angle': float(rt.get('max_angle', 180.0)),
                })

        brushes_out = {}
        taper = False
        max_gap = 0.0
        for ch in ('VISIBLE', 'HIDDEN'):
            for b_role in ('DEFAULT', 'outline', 'smooth', 'object', 'selected', 'intersection'):
                actual = GL.identity(gid, ch, b_role)
                slot = ES.slot_for(actual)
                eb = eg.get('brushes', {}).get(slot)
                if eb is None:
                    continue
                if b_role != 'DEFAULT' and not any(
                    r['mode'] == 'SPECIFIC' and r['category'] == b_role and r['channel'] == ch for r in routes_out
                ) and not (b_role == 'intersection' and ix_row and ix_row.get('enabled') and ch == 'VISIBLE'):
                    continue
                wm = eb.get('width_map') or {}
                wmap_out = (
                    {'layer_name': wm.get('layer_name', ''), 'missing': wm.get('missing', 'one')}
                    if wm.get('enabled') else None
                )
                be = be_brushes.get(actual, BE.defaults())
                red = be.get('reduction', {}).get(ch, {}).get('size', {})
                red_key = None
                if red.get('enabled'):
                    any_red_enabled = True
                    red_key = f'CURVE_{len(saved_curves)+1}'
                    # Reuse identical curve if already recorded
                    for ek, ev in saved_curves.items():
                        if ev == red:
                            red_key = ek
                            break
                    else:
                        saved_curves[red_key] = copy.deepcopy(red)
                if eb.get('size_curve', {}).get('enabled'):
                    taper = True
                if actual in chains:
                    max_gap = max(max_gap, float(chains[actual].get('max_gap_px', 0.0)))
                brushes_out[f'{ch}:{b_role}'] = {
                    'native_size': round(float(eb.get('native_size', 0.65)), 4),
                    'blend_amount': round(float(eb.get('blend_amount', 0.80)), 4),
                    'color': [round(float(c), 4) for c in eb.get('color', [0.2, 0.15, 0.2])[:3]],
                    'wmap': wmap_out,
                    'red': red_key,
                    'weld': be.get('chain', {}).get('weld_edges'),
                }

        roles_out.append({
            'role_id': role_id,
            'line_id': str(ln.get('id') or f'line-{_slug(role_id).lower()}'),
            'priority': int(bg.get('priority', idx)),
            'label': str(bg.get('label') or role_id),
            'bind_kind': 'materials' if role_id in ('02_Skin_FaceBody', '05_Eyebrow', '06_Eyeshadow_Crease') else 'objects',
            'optional': idx > 1,
            'dual_channel_eye_through': bool(bg.get('hidden_enabled', False)),
            'vis': bool(bg.get('visible_enabled', True)),
            'hid': bool(bg.get('hidden_enabled', False)),
            'routes': routes_out,
            'ix_enabled': bool(ix_row.get('enabled', False)) if ix_row else False,
            'ix_vis_mode': str(ix_row.get('routes', {}).get('VISIBLE', {}).get('mode', 'DEFAULT')) if ix_row else 'DEFAULT',
            'ix_hid_enabled': bool(ix_row.get('routes', {}).get('HIDDEN', {}).get('enabled', False)) if ix_row else False,
            'brushes': brushes_out,
            'taper': taper,
            'max_gap_px': max_gap,
        })

    rprofs = req.get('toon_line_raster_profiles', {}).get('profiles', [])
    rp0 = rprofs[0] if rprofs else {'coverage_profile': 'pixel_box.v1', 'feather_px': 1.0, 'post_filter_sigma': 0.0}
    out_doc = {
        'schema': OUTLINE_SCHEMA,
        'preset_id': slug_id,
        'name': str(name or slug_id),
        'category': 'OUTLINE',
        'builtin': False,
        'version': '1.0',
        'reference_resolution': [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        'size_mode': str(req['boundary']['groups'][0].get('size_mode', 'RELATIVE')),
        'coverage_extent_factor': float(req['boundary']['groups'][0].get('coverage_extent_factor', 1.0)),
        'raster_profile': {
            'coverage_profile': str(rp0.get('coverage_profile', 'pixel_box.v1')),
            'feather_px': float(rp0.get('feather_px', 1.0)),
            'post_filter_sigma': float(rp0.get('post_filter_sigma', 0.0)),
        },
        'distance_scaling': {
            'enabled_by_default': any_red_enabled,
            'curves': saved_curves,
        },
        'paired_material_preset': str(paired_material_preset or ''),
        'roles': roles_out,
        'notes': [description] if description else ['由当前场景捕获保存的自定义三渲二描边预设'],
    }
    out_dir = user_presets_root(create=True) / 'outline_presets'
    out_path = out_dir / f'{slug_id}.json'
    out_path.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {'status': 'saved', 'preset_id': slug_id, 'name': out_doc['name'], 'path': str(out_path), 'roles': len(roles_out)}


def inspect_outline_preset(scene):
    """Read-only inspection of current scene's Pencil+ 4 outline setup and preset state."""
    from .backend import pencil as pencil_backend
    from . import joint_line_adapter as jla
    from . import line_material_colors as lmc

    _need(scene is not None and hasattr(scene, 'toon_viewport_preview'), '请先启用三渲二工作台插件')
    settings = scene.toon_viewport_preview
    active_txt = settings.preset_text
    saved_state = json.loads(scene[STATE_KEY]) if STATE_KEY in scene else None
    if active_txt is None:
        return {
            'status': 'empty',
            'style_mode': settings.style_mode,
            'width_multiplier': float(settings.width_multiplier),
            'managed_state': saved_state,
            'group_count': 0,
        }
    wrapped = json.loads(active_txt.as_string())
    P4STYLE = pencil_backend('style')
    plan = P4STYLE.compile_preset(wrapped['document'], wrapped['recipe'])
    rprof = jla.raster_profiles(plan)
    resolved_ink = lmc.resolve(scene, plan)
    lmc.validate_receipt(resolved_ink)
    be_brushes = wrapped['document']['request'].get('brush_effects', {}).get('brushes', {})
    red_active = sum(
        1 for b in be_brushes.values()
        if b.get('reduction', {}).get('VISIBLE', {}).get('size', {}).get('enabled')
    )
    lf_containers = wrapped['document']['request'].get('line_functions', {}).get('containers', [])
    return {
        'status': 'valid',
        'style_mode': settings.style_mode,
        'visibility': settings.visibility,
        'width_multiplier': float(settings.width_multiplier),
        'managed_state': saved_state,
        'group_count': len(plan['groups']),
        'size_modes': sorted({g['size_mode'] for g in plan['groups']}),
        'coverage_factors': sorted({round(float(g.get('coverage_extent_factor', 1.0)), 3) for g in plan['groups']}),
        'raster_profiles': sorted({v['coverage_profile'] for v in rprof.values()}),
        'distance_reduction_brushes': red_active,
        'anti_bleed_containers': len(lf_containers),
        'ink_policies': len(wrapped['document']['request'].get('toon_line_material_colors', {}).get('policies', [])),
    }


def apply_material_preset(context, preset_id, template_id=None):
    """Apply a built-in or user toon material preset library entry to the active material slot."""
    from . import surface_slots
    doc, path = load_material_library(preset_id)
    chosen_tid = template_id or (doc['templates'][0]['template_id'] if doc['templates'] else None)
    return surface_slots.apply_library(context, str(path), chosen_tid)


def save_material_preset(context, preset_id, name=None):
    """Export the active managed toon surface slot into the user material presets directory."""
    from . import surface_slots
    slug_id = _slug(preset_id or name or 'custom_material')
    _need(slug_id not in {p['preset_id'] for p in list_material_presets() if p['builtin']},
          '不能覆盖插件内置材质预设库，请使用新的标识：' + slug_id)
    out_dir = user_presets_root(create=True) / 'material_presets'
    out_path = out_dir / f'{slug_id}.json'
    res = surface_slots.export_library(context, str(out_path))
    if name:
        doc = _read_json(out_path)
        doc['name'] = str(name)
        out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {'status': 'saved', 'preset_id': slug_id, 'path': str(out_path), 'detail': res}
