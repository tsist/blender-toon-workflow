# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.3 native Eye-Through-Hair (眉眼透发) engine with Pencil+ 4 dual-channel line sync.

Supports two non-destructive modes on Windows Blender 5.3+ (EEVEE):
  1. SINGLE_VL (Real-Time Viewport, recommended):
     - Switches front-hair/bangs materials to surface_render_method='BLENDED'
       (use_transparency_overlap=False, use_transparent_shadow=False), which preserves
       opaque depth sorting and Shadow Raycast bangs shadows while skipping Shader AOV
       writes so opaque features behind the bangs punch through via Shader AOVs.
     - Injects dual Shader AOVs (AOV_EyeThru_Color from graded BaseColor — never from
       ShaderToRGB(LightAccumulation) — and Head-Azimuth-gated AOV_EyeThru_Mask) on
       selected brow/eyeshadow/lash/eye materials.
     - Attaches a non-destructive Blender 5.3 scene.compositor_effects node group at
       slot 0 (before SoftBloom / PhotographyGrade) and enables viewport compositing.
  2. DUAL_VL (Production Isolation):
     - Keeps front-hair materials on their original render method (DITHERED), creates a
       managed secondary ViewLayer isolating target eye-through features with front hair
       held out, and composites them via the same Blender 5.3 compositor effect slot.

Also optionally synchronizes toon_viewport_preview (Pencil+ 4) lines into True
Dual-Channel Eye-Through mode (visibility='BOTH', independent translucent HIDDEN
brushes on brow/eyeshadow, smart geometry-aware route guards against 90% open-edge
clipping and perimeter stray dots, and 360-degree zero-bleed mask_hidden_lines_of_targets
on all non-FrontHair opaque occluders).
"""
import copy
import json
import math
import re

import bpy
from mathutils import Vector

from .host_compat import is_supported_host


PROFILE = 'toon-eye-through-5.3.v1'
STATE_KEY = 'toon53_eye_through_state'
MODE_SINGLE_VL = 'SINGLE_VL'
MODE_DUAL_VL = 'DUAL_VL'
MODES = (MODE_SINGLE_VL, MODE_DUAL_VL)

AOV_COLOR = 'AOV_EyeThru_Color'
AOV_MASK = 'AOV_EyeThru_Mask'
NODE_PREFIX = 'Toon53_EyeThru_'
LEGACY_NODE_PREFIXES = ('MYGO_EyeThru_',)
EFFECT_NAME = 'Toon53_EyeThroughHair'
EFFECT_GROUP_NAME = 'Toon53_Effect_EyeThroughHair'
DUAL_VL_NAME = 'Toon53_EyeThru_Overlay'
LF_CONTAINER_ID = 'toon53-lf-mask-non-fronthair'

ALL_LINE_CATEGORIES = [
    'outline', 'object', 'intersection', 'smooth',
    'material', 'selected_edge', 'normal_angle', 'wireframe',
]

AXES = {
    'X': Vector((1.0, 0.0, 0.0)),
    '-X': Vector((-1.0, 0.0, 0.0)),
    'Y': Vector((0.0, 1.0, 0.0)),
    '-Y': Vector((0.0, -1.0, 0.0)),
    'Z': Vector((0.0, 0.0, 1.0)),
    '-Z': Vector((0.0, 0.0, -1.0)),
}

# Multi-language material role detection patterns (CN / EN / JP)
_RE_BACK_HAIR = re.compile(r'后发|後髪|back[_\-\s]?hair|hair[_\-\s]?back|ushiro', re.I)
_RE_FRONT_HAIR = re.compile(r'前发|刘海|前髪|bangs|front[_\-\s]?hair|hair[_\-\s]?front|maegami|mu基础三渲二', re.I)
_RE_ANY_HAIR = re.compile(r'发|髪|hair', re.I)
_RE_BROW = re.compile(r'眉|brow|eyebrow|mayu', re.I)
_RE_EYESHADOW = re.compile(r'眼影|双眼皮|eyeshadow|eyelid|crease|futae', re.I)
_RE_LOWER_LASH = re.compile(r'下睫|lower[_\-\s]?lash|bottom[_\-\s]?lash', re.I)
_RE_UPPER_LASH = re.compile(r'上睫|睫毛|eyelash|upper[_\-\s]?lash|lash|matsuge', re.I)
_RE_EYE_SHADOW_OVERLAY = re.compile(r'眼部阴影|eye[_\-\s]?shadow[_\-\s]?overlay', re.I)
_RE_EYE_BALL = re.compile(r'瞳|虹膜|眼白|眼部|iris|pupil|sclera|eye[_\-\s]?white|eyeball', re.I)
_RE_HEAD_REF = re.compile(r'head[_\-\s]?ref|skull[_\-\s]?ref|头颅|头部参照|face[_\-\s]?head', re.I)

DEFAULT_ROLE_WEIGHTS = {
    'brow': (1.00, (0.88, 0.80, 0.85, 1.0)),
    'eyeshadow': (0.92, (0.93, 0.86, 0.89, 1.0)),
    'upper_lash': (0.36, (0.92, 0.90, 0.92, 1.0)),
    'eye': (0.45, (0.94, 0.92, 0.94, 1.0)),
}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _available(scene):
    _need(scene is not None and scene.is_editable and scene.library is None and scene.override_library is None,
          '需要当前场景中的本地可编辑 Scene')
    _need(is_supported_host(bpy.app.version), 'Blender 5.3 眉眼透发需要 Windows Blender 5.3.0 及以上版本')
    _need(scene.render.engine == 'BLENDER_EEVEE', '实时眉眼透发要求渲染引擎为 BLENDER_EEVEE')


def _local_material(mat):
    return bool(mat and mat.is_editable and mat.library is None and mat.override_library is None)


def _scene_mesh_materials(scene, character_objects=None):
    """Collect active materials used by mesh objects in scene."""
    if character_objects:
        objs = [o for o in character_objects if o and o.type == 'MESH']
    else:
        objs = [o for o in scene.objects if o.type == 'MESH' and not o.hide_render]
    mats = []
    seen = set()
    for obj in objs:
        for slot in obj.material_slots:
            mat = slot.material
            if mat and mat.name not in seen and _local_material(mat):
                seen.add(mat.name)
                mats.append(mat)
    return mats, objs


def _classify_material(name):
    if _RE_EYE_SHADOW_OVERLAY.search(name):
        return 'transparent_overlay'
    if _RE_BROW.search(name):
        return 'brow'
    if _RE_EYESHADOW.search(name):
        return 'eyeshadow'
    if _RE_LOWER_LASH.search(name):
        return 'occluder'
    if _RE_UPPER_LASH.search(name):
        return 'upper_lash'
    if _RE_EYE_BALL.search(name):
        return 'eye'
    if _RE_FRONT_HAIR.search(name) and not _RE_BACK_HAIR.search(name):
        return 'front_hair'
    if _RE_BACK_HAIR.search(name):
        return 'occluder'
    if _RE_ANY_HAIR.search(name):
        return 'hair_ambiguous'
    return 'occluder'


def detect_candidates(scene, *, character_objects=None, include_eyes=False):
    """Auto-scan scene character materials and head reference for 1-click eye-through setup."""
    mats, objs = _scene_mesh_materials(scene, character_objects=character_objects)
    front_hair = []
    ambiguous_hair = []
    features = []
    eyes = []
    occluders = []

    for mat in mats:
        role = _classify_material(mat.name)
        if role == 'front_hair':
            front_hair.append(mat.name)
        elif role == 'hair_ambiguous':
            ambiguous_hair.append(mat.name)
        elif role in ('brow', 'eyeshadow', 'upper_lash'):
            w, mult = DEFAULT_ROLE_WEIGHTS[role]
            features.append({
                'material': mat.name,
                'role': role,
                'mask_weight': w,
                'color_mult': list(mult),
                'line_enabled': role in ('brow', 'eyeshadow'),
            })
        elif role == 'eye':
            w, mult = DEFAULT_ROLE_WEIGHTS['eye']
            eyes.append({
                'material': mat.name,
                'role': 'eye',
                'mask_weight': w,
                'color_mult': list(mult),
                'line_enabled': False,
            })
            if not include_eyes:
                occluders.append(mat.name)
        elif role == 'transparent_overlay':
            # Transparent shadow cards (like eye-shadow-overlay) should never be line occluders
            continue
        else:
            occluders.append(mat.name)

    if not front_hair and ambiguous_hair:
        front_hair.append(ambiguous_hair[0])
        occluders.extend(ambiguous_hair[1:])
    else:
        occluders.extend(ambiguous_hair)

    if include_eyes:
        features.extend(eyes)
    else:
        # Upper lash is kept as an occluder for hidden brow/eyeshadow lines behind lashes
        for f in features:
            if f['role'] == 'upper_lash' and f['material'] not in occluders:
                occluders.append(f['material'])

    # Auto-detect head reference Empty or object for front-hemisphere azimuth gating
    head_obj = None
    head_fwd_axis = '-Y'
    for o in scene.objects:
        if o.type == 'EMPTY' and _RE_HEAD_REF.search(o.name):
            head_obj = o
            # MYGO/RIG empties using head bone local +Z forward
            if 'MYGO' in o.name or 'Head_Ref' in o.name or 'Skull_Ref' in o.name:
                head_fwd_axis = 'Z'
            break

    return {
        'front_hair_materials': front_hair,
        'feature_specs': features,
        'optional_eye_specs': eyes,
        'occluder_materials': occluders,
        'head_object': head_obj.name if head_obj else None,
        'head_fwd_axis': head_fwd_axis,
        'mesh_object_count': len(objs),
    }


def _resolve_head_forward(scene, head_object=None, head_fwd_axis='-Y', explicit_vector=None):
    """Compute normalized world-space head forward vector for azimuth front-hemisphere gating."""
    if explicit_vector is not None:
        v = Vector(explicit_vector)
        if v.length > 1e-6:
            return tuple(float(c) for c in v.normalized())
    obj = bpy.data.objects.get(head_object) if isinstance(head_object, str) else head_object
    axis_vec = AXES.get(head_fwd_axis, AXES['-Y'])
    if obj is not None:
        v = (obj.matrix_world.to_3x3() @ axis_vec)
        if v.length > 1e-6:
            return tuple(float(c) for c in v.normalized())
    # Fallback: read calibrated head forward from existing MYGO_53_EyeCoupled_Eval if present
    ng = bpy.data.node_groups.get('MYGO_53_EyeCoupled_Eval')
    if ng:
        c2 = ng.nodes.get('Combine XYZ.002')
        if c2:
            v = Vector((c2.inputs[0].default_value, c2.inputs[1].default_value, c2.inputs[2].default_value))
            if v.length > 1e-6:
                return tuple(float(c) for c in v.normalized())
    return (0.0, -1.0, 0.0)


def _find_color_source_socket(nt):
    """Find best graded BaseColor output socket without ever using ShaderToRGB(LightAccumulation)."""
    # 1. Explicit color grade nodes (MYGO_ColorGrade / ColorGrade)
    for pref in ('MYGO_ColorGrade', 'ColorGrade'):
        n = nt.nodes.get(pref)
        if n and len(n.outputs) > 0:
            return n.outputs[0]
    # 2. Input Base Color of MYGO_Shader or Principled / Diffuse / Emission shader group
    sh = nt.nodes.get('MYGO_Shader')
    if sh and 'Base Color' in sh.inputs and sh.inputs['Base Color'].is_linked:
        return sh.inputs['Base Color'].links[0].from_socket
    for n in nt.nodes:
        if n.bl_idname in ('ShaderNodeBsdfPrincipled', 'ShaderNodeBsdfDiffuse', 'ShaderNodeEmission', 'ShaderNodeGroup'):
            for sname in ('Base Color', 'Color'):
                if sname in n.inputs and n.inputs[sname].is_linked:
                    src = n.inputs[sname].links[0].from_socket
                    if src.node.bl_idname != 'ShaderNodeLightAccumulation':
                        return src
    # 3. First Image Texture color output
    for n in nt.nodes:
        if n.bl_idname == 'ShaderNodeTexImage' and 'Color' in n.outputs:
            return n.outputs['Color']
    return None


def _remove_eyethru_nodes_from_material(mat):
    if not mat or not mat.node_tree:
        return 0
    nt = mat.node_tree
    removed = 0
    for n in list(nt.nodes):
        if n.name.startswith(NODE_PREFIX) or any(n.name.startswith(p) for p in LEGACY_NODE_PREFIXES):
            nt.nodes.remove(n)
            removed += 1
    return removed


def _inject_feature_aov_nodes(mat, *, mask_weight=1.0, color_mult=(0.90, 0.84, 0.88, 1.0),
                              head_fwd=(0.0, -1.0, 0.0), az_min=0.12, az_max=0.35):
    """Inject non-destructive Shader AOV color + head-azimuth-gated mask into one feature material."""
    _need(_local_material(mat), f'材质不可编辑：{mat.name if mat else None}')
    if not mat.use_nodes:
        mat.use_nodes = True
    nt = mat.node_tree
    _remove_eyethru_nodes_from_material(mat)

    src_socket = _find_color_source_socket(nt)

    col_mul = nt.nodes.new('ShaderNodeMix')
    col_mul.name = NODE_PREFIX + 'ColMult'
    col_mul.data_type = 'RGBA'
    col_mul.blend_type = 'MULTIPLY'
    col_mul.inputs['Factor'].default_value = 1.0
    cm = list(color_mult)
    if len(cm) == 3:
        cm.append(1.0)
    col_mul.inputs['B'].default_value = tuple(cm[:4])
    col_mul.location = (220, -480)

    a_col = nt.nodes.new('ShaderNodeOutputAOV')
    a_col.name = NODE_PREFIX + 'OutColor'
    a_col.aov_name = AOV_COLOR
    a_col.location = (440, -480)
    if src_socket is not None:
        nt.links.new(src_socket, col_mul.inputs['A'])
        nt.links.new(col_mul.outputs['Result'], a_col.inputs['Color'])
    else:
        a_col.inputs['Color'].default_value = tuple(cm[:4])

    # Azimuth front-hemisphere gate prevents back-of-head / pure-profile AOV bleed
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    geo.name = NODE_PREFIX + 'Geo'
    geo.location = (-260, -680)

    dot = nt.nodes.new('ShaderNodeVectorMath')
    dot.name = NODE_PREFIX + 'AzDot'
    dot.operation = 'DOT_PRODUCT'
    dot.inputs[1].default_value = tuple(head_fwd)
    dot.location = (-60, -680)

    az_mr = nt.nodes.new('ShaderNodeMapRange')
    az_mr.name = NODE_PREFIX + 'AzGate'
    az_mr.interpolation_type = 'SMOOTHSTEP'
    az_mr.clamp = True
    az_mr.inputs['From Min'].default_value = float(az_min)
    az_mr.inputs['From Max'].default_value = float(az_max)
    az_mr.inputs['To Min'].default_value = 0.0
    az_mr.inputs['To Max'].default_value = 1.0
    az_mr.location = (120, -680)

    m_mul = nt.nodes.new('ShaderNodeMath')
    m_mul.name = NODE_PREFIX + 'MaskWeight'
    m_mul.operation = 'MULTIPLY'
    m_mul.use_clamp = True
    m_mul.inputs[1].default_value = float(mask_weight)
    m_mul.location = (280, -680)

    a_msk = nt.nodes.new('ShaderNodeOutputAOV')
    a_msk.name = NODE_PREFIX + 'OutMask'
    a_msk.aov_name = AOV_MASK
    a_msk.location = (440, -680)

    nt.links.new(geo.outputs['Incoming'], dot.inputs[0])
    nt.links.new(dot.outputs['Value'], az_mr.inputs['Value'])
    nt.links.new(az_mr.outputs['Result'], m_mul.inputs[0])
    nt.links.new(m_mul.outputs['Value'], a_msk.inputs['Value'])


def _ensure_view_layer_aovs(vl):
    for aname, atype in ((AOV_COLOR, 'COLOR'), (AOV_MASK, 'VALUE')):
        existing = vl.aovs.get(aname)
        if existing is None:
            aov = vl.aovs.add()
            aov.name = aname
            aov.type = atype
        else:
            existing.type = atype


def _find_effect_socket_id(ng, socket_name):
    for item in ng.interface.items_tree:
        if item.item_type == 'SOCKET' and item.in_out == 'INPUT' and item.name == socket_name:
            return item.identifier
    return None


def _ensure_compositor_effect_node_group(group_name, *, mode, source_layer_name, through_opacity):
    ng = bpy.data.node_groups.get(group_name)
    if ng is None or ng.bl_idname != 'CompositorNodeTree':
        ng = bpy.data.node_groups.new(group_name, 'CompositorNodeTree')

    def ensure_socket(name, in_out, stype, default=None, vmin=None, vmax=None):
        for it in ng.interface.items_tree:
            if it.item_type == 'SOCKET' and it.in_out == in_out and it.name == name:
                if default is not None and hasattr(it, 'default_value'):
                    it.default_value = default
                return it
        sk = ng.interface.new_socket(name, in_out=in_out, socket_type=stype)
        if default is not None and hasattr(sk, 'default_value'):
            sk.default_value = default
        if vmin is not None and hasattr(sk, 'min_value'):
            sk.min_value = vmin
        if vmax is not None and hasattr(sk, 'max_value'):
            sk.max_value = vmax
        return sk

    ensure_socket('Image', 'OUTPUT', 'NodeSocketColor')
    ensure_socket('Image', 'INPUT', 'NodeSocketColor')
    ensure_socket('Through Opacity', 'INPUT', 'NodeSocketFloat', default=float(through_opacity), vmin=0.0, vmax=1.0)

    ng.nodes.clear()
    gin = ng.nodes.new('NodeGroupInput')
    gin.location = (-400, 0)
    gout = ng.nodes.new('NodeGroupOutput')
    gout.location = (460, 0)

    rl = ng.nodes.new('CompositorNodeRLayers')
    rl.layer = source_layer_name
    rl.location = (-400, -240)

    mul = ng.nodes.new('ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    mul.use_clamp = True
    mul.location = (-60, -200)

    mix = ng.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MIX'
    mix.clamp_factor = True
    mix.location = (200, 0)

    if mode == MODE_SINGLE_VL:
        color_out = rl.outputs.get(AOV_COLOR) or rl.outputs['Image']
        mask_out = rl.outputs.get(AOV_MASK) or rl.outputs['Alpha']
    else:
        color_out = rl.outputs['Image']
        mask_out = rl.outputs['Alpha']

    ng.links.new(mask_out, mul.inputs[0])
    ng.links.new(gin.outputs['Through Opacity'], mul.inputs[1])
    ng.links.new(mul.outputs['Value'], mix.inputs['Factor'])
    ng.links.new(gin.outputs['Image'], mix.inputs['A'])
    ng.links.new(color_out, mix.inputs['B'])
    ng.links.new(mix.outputs['Result'], gout.inputs['Image'])
    return ng


def _attach_effect_at_slot0(scene, effect_name, ng, through_opacity):
    """Attach or update compositor_effects slot while preserving downstream effects in order."""
    effects = scene.compositor_effects
    existing = effects.get(effect_name)

    def set_opacity(ef):
        ef.enable_for_preview = True
        ef.enable_for_render = True
        sid = _find_effect_socket_id(ng, 'Through Opacity')
        if sid and hasattr(ef, 'properties') and hasattr(ef.properties, 'inputs'):
            prop = getattr(ef.properties.inputs, sid, None)
            if prop is not None and hasattr(prop, 'value'):
                prop.value = float(through_opacity)

    if existing is not None:
        existing.node_group = ng
        set_opacity(existing)
        return existing.name

    # Snapshot existing effects so the new EyeThroughHair effect sits at index 0 (before Bloom/Grade)
    saved = []
    for ef in list(effects):
        vals = {}
        if ef.node_group and hasattr(ef, 'properties') and hasattr(ef.properties, 'inputs'):
            for it in ef.node_group.interface.items_tree:
                if it.item_type == 'SOCKET' and it.in_out == 'INPUT':
                    p = getattr(ef.properties.inputs, it.identifier, None)
                    if p is not None and hasattr(p, 'value'):
                        v = p.value
                        vals[it.identifier] = tuple(v) if hasattr(v, '__len__') else v
        saved.append((ef.name, ef.node_group, bool(ef.enable_for_preview), bool(ef.enable_for_render), vals))

    effects.clear()
    new_ef = effects.new(effect_name)
    new_ef.node_group = ng
    set_opacity(new_ef)

    for nm, grp, prev_en, ren_en, vals in saved:
        ef = effects.new(nm)
        ef.node_group = grp
        ef.enable_for_preview = prev_en
        ef.enable_for_render = ren_en
        if hasattr(ef, 'properties') and hasattr(ef.properties, 'inputs'):
            for sid, v in vals.items():
                p = getattr(ef.properties.inputs, sid, None)
                if p is not None and hasattr(p, 'value'):
                    try:
                        p.value = v
                    except Exception:
                        pass
    return new_ef.name


def _ensure_dual_vl(scene, *, front_hair_names, feature_names):
    """Create or refresh isolated secondary ViewLayer for DUAL_VL production mode."""
    vl = scene.view_layers.get(DUAL_VL_NAME)
    if vl is None:
        vl = scene.view_layers.new(DUAL_VL_NAME)
    vl.use = True
    # Locate collections containing front-hair objects and exclude/holdout them on DUAL_VL
    fh_set = set(front_hair_names)
    feat_set = set(feature_names)
    fh_col_names = set()
    feat_col_names = set()
    for obj in scene.objects:
        if obj.type != 'MESH':
            continue
        mat_names = {s.material.name for s in obj.material_slots if s.material}
        if mat_names & fh_set and not (mat_names & feat_set):
            for col in obj.users_collection:
                fh_col_names.add(col.name)
        if mat_names & feat_set:
            for col in obj.users_collection:
                feat_col_names.add(col.name)

    def walk(lc):
        cname = lc.collection.name
        if cname in fh_col_names and cname not in feat_col_names:
            lc.exclude = True
        for child in lc.children:
            walk(child)

    walk(vl.layer_collection)
    return vl


def _mesh_sharp_edge_count_for_material(scene, mat_name):
    """Count explicit sharp edges belonging to polygons assigned to mat_name across scene meshes."""
    sharp_count = 0
    poly_count = 0
    for obj in scene.objects:
        if obj.type != 'MESH' or obj.data is None:
            continue
        slot_indices = {i for i, s in enumerate(obj.material_slots) if s.material and s.material.name == mat_name}
        if not slot_indices:
            continue
        me = obj.data
        edge_set = set()
        for poly in me.polygons:
            if poly.material_index in slot_indices:
                poly_count += 1
                for ek in poly.edge_keys:
                    edge_set.add(ek)
        if not edge_set:
            continue
        sharp_attr = me.attributes.get('sharp_edge')
        for edge in me.edges:
            if edge.key in edge_set:
                is_sharp = bool(sharp_attr.data[edge.index].value) if sharp_attr else bool(getattr(edge, 'use_edge_sharp', False))
                if is_sharp:
                    sharp_count += 1
    return poly_count, sharp_count


def _lift_rgb(rgb, lift=0.22):
    """Softly lighten RGB toward airy sakura-pastel tint for behind-bangs HIDDEN strokes."""
    out = []
    for c in rgb[:3]:
        c = max(0.0, min(1.0, float(c)))
        out.append(round(c + (1.0 - c) * float(lift), 4))
    return out


def _sync_pencil4_dual_channel(
    scene,
    *,
    feature_specs,
    occluder_materials,
    hidden_size_ratio=0.84,
    hidden_opacity_ratio=0.68,
    hidden_color_lift=0.22,
):
    """Configure toon_viewport_preview (Pencil+ 4) for True Dual-Channel Eye-Through Lines.

    Returns a summary + restore snapshot, or {'synced': False, 'reason': ...} if no PRESET style exists.
    """
    p4 = getattr(scene, 'toon_viewport_preview', None)
    if p4 is None or not getattr(p4, 'preset_text', None):
        return {'synced': False, 'reason': 'scene has no toon_viewport_preview preset_text'}
    raw_text = p4.preset_text.as_string()
    if not raw_text.strip():
        return {'synced': False, 'reason': 'empty toon_viewport_preview preset_text'}

    from . import line_material_colors as lmc
    from . import line_material_ui as lmui
    from ..toon_viewport_preview import file_authoring as FA
    from ..toon_viewport_preview import group_lifecycle as GL
    from ..toon_viewport_preview import line_function_ui as LFUI
    from ..toon_viewport_preview import line_functions as LF
    from ..toon_viewport_preview import style as P4STYLE
    from ..toon_viewport_preview import wire_ui as WUI
    from ..toon_viewport_preview.selector_capture import reference as sel_ref

    doc_wrap = json.loads(raw_text)
    snapshot = {
        'visibility': str(p4.visibility),
        'preset_text': raw_text,
        'line_material_payload': None,
    }
    try:
        lm_prop = getattr(scene, lmui.PROP, None)
        if lm_prop is not None and hasattr(lm_prop, 'payload_json') and lm_prop.payload_json:
            snapshot['line_material_payload'] = str(lm_prop.payload_json)
    except Exception:
        pass

    groups = doc_wrap['document']['inputs']['projection']['editor_document']['groups']
    # Build target line-enabled feature materials
    line_targets = [f for f in feature_specs if f.get('line_enabled', f.get('role') in ('brow', 'eyeshadow'))]
    target_mat_names = {f['material']: f for f in line_targets}
    if not target_mat_names:
        return {'synced': False, 'reason': 'no line_enabled feature specs', 'snapshot': snapshot}

    # Match groups whose explicit material selector or label targets one of our eye-through materials
    matched_groups = {}
    for g in groups:
        gid = g['uid']
        # Inspect group materials in request.boundary.groups or selector
        g_mats = set()
        for mref in g.get('materials', ()):
            if isinstance(mref, dict) and mref.get('name'):
                g_mats.add(mref['name'])
            elif isinstance(mref, str):
                g_mats.add(mref)
        hit = None
        for mn, spec in target_mat_names.items():
            if mn in g_mats:
                hit = spec
                break
        if hit is None:
            lbl = g.get('label', '')
            for mn, spec in target_mat_names.items():
                role = spec.get('role', '')
                if (role == 'brow' and _RE_BROW.search(lbl)) or (role == 'eyeshadow' and _RE_EYESHADOW.search(lbl)):
                    hit = spec
                    break
        if hit is not None:
            matched_groups[gid] = hit

    if not matched_groups:
        return {'synced': False, 'reason': 'no matching Pencil+ 4 groups found for target feature materials', 'snapshot': snapshot}

    # 1. Disable hidden_enabled on ALL non-target groups so visibility='BOTH' affects ONLY target groups
    for g in groups:
        gid = g['uid']
        if gid not in matched_groups and g.get('hidden_enabled'):
            WUI.apply_migration(scene, [{
                'group': gid,
                'enabled': bool(g.get('enabled', True)),
                'visible_enabled': bool(g.get('visible_enabled', True)),
                'hidden_enabled': False,
                'routes': copy.deepcopy(g.get('routes', [])),
            }], GL.migrate_edges)

    # 2. Configure smart geometry-aware routes & dual-channel brushes on each matched group
    configured_groups = []
    for gid, spec in matched_groups.items():
        mat_name = spec['material']
        role = spec.get('role', '')
        _, sharp_edges = _mesh_sharp_edge_count_for_material(scene, mat_name)
        # Rule empirically proved in v12_5:
        #   - Eyeshadow / creased ribbon (sharp_edges > 0 & role=='eyeshadow'): ONLY `smooth` (0 stray perimeter dots!)
        #   - Floating open-boundary patch (brow or sharp_edges == 0): `outline(include_open=True)` + `smooth`, NEVER `object`!
        smooth_only = (role == 'eyeshadow' and sharp_edges > 0) or bool(spec.get('smooth_only', False))
        routes = [
            {'category': 'outline', 'channel': 'VISIBLE', 'enabled': not smooth_only, 'mode': 'DEFAULT', 'include_open': not smooth_only, 'min_angle': 30.0, 'max_angle': 180.0},
            {'category': 'smooth',  'channel': 'VISIBLE', 'enabled': True,            'mode': 'DEFAULT', 'include_open': True,            'min_angle': 30.0, 'max_angle': 180.0},
            {'category': 'object',  'channel': 'VISIBLE', 'enabled': False,           'mode': 'DEFAULT', 'include_open': False,           'min_angle': 30.0, 'max_angle': 180.0},
            {'category': 'outline', 'channel': 'HIDDEN',  'enabled': not smooth_only, 'mode': 'DEFAULT', 'include_open': not smooth_only, 'min_angle': 30.0, 'max_angle': 180.0},
            {'category': 'smooth',  'channel': 'HIDDEN',  'enabled': True,            'mode': 'DEFAULT', 'include_open': True,            'min_angle': 30.0, 'max_angle': 180.0},
            {'category': 'object',  'channel': 'HIDDEN',  'enabled': False,           'mode': 'DEFAULT', 'include_open': False,           'min_angle': 30.0, 'max_angle': 180.0},
        ]
        WUI.apply_migration(scene, [{
            'group': gid,
            'enabled': True,
            'visible_enabled': True,
            'hidden_enabled': True,
            'routes': routes,
        }], GL.migrate_edges)

        # Read refreshed authored brushes and set independent softer HIDDEN brush
        c2 = json.loads(p4.preset_text.as_string())
        own_map = {r['group']: r for r in c2['document']['request']['group_lifecycle']['authored']}
        brushes_meta = own_map[gid]['brushes']
        # Extract current VISIBLE brush values as base if user did not pass explicit override
        vis_base = None
        for actual, meta in brushes_meta.items():
            if meta.get('channel') != 'HIDDEN':
                vis_base = {
                    'native_size': float(meta.get('native_size', 0.25)),
                    'blend_amount': float(meta.get('blend_amount', 0.55)),
                    'color': list(meta.get('color', [0.30, 0.14, 0.18]))[:3],
                }
                break
        if vis_base is None:
            vis_base = {'native_size': 0.25, 'blend_amount': 0.55, 'color': [0.30, 0.14, 0.18]}
        vis_vals = copy.deepcopy(spec.get('visible_brush') or vis_base)
        hid_vals = copy.deepcopy(spec.get('hidden_brush') or {
            'native_size': round(max(0.10, vis_vals['native_size'] * float(hidden_size_ratio)), 3),
            'blend_amount': round(max(0.10, min(1.0, vis_vals['blend_amount'] * float(hidden_opacity_ratio))), 3),
            'color': _lift_rgb(vis_vals['color'], hidden_color_lift),
        })

        for actual, meta in list(brushes_meta.items()):
            vals = hid_vals if meta.get('channel') == 'HIDDEN' else vis_vals
            WUI.apply_migration(scene, {
                'action': 'BRUSH',
                'group': gid,
                'actual': actual,
                'values': copy.deepcopy(vals),
            }, GL.migrate)

        configured_groups.append({
            'group_uid': gid,
            'material': mat_name,
            'route_profile': 'smooth_only' if smooth_only else 'outline_open_and_smooth',
            'sharp_edges': sharp_edges,
            'visible_brush': vis_vals,
            'hidden_brush': hid_vals,
        })

    # 3. Install 360-degree zero-bleed mask_hidden_lines_of_targets on all non-FrontHair opaque occluders
    occ_refs = [sel_ref(bpy.data.materials[n]) for n in occluder_materials if n in bpy.data.materials]
    tgt_refs = [sel_ref(bpy.data.materials[n]) for n in target_mat_names if n in bpy.data.materials]
    lf_mask = LF.default(LF_CONTAINER_ID)
    lf_mask['materials'] = occ_refs
    lf_mask['mask_hidden_lines_of_targets'] = True
    lf_mask['mask_materials'] = tgt_refs

    cur_lf = LF.records(json.loads(p4.preset_text.as_string())['document'])
    old_ids = [r['id'] for r in cur_lf['containers']] if cur_lf else []
    upd = {'containers': [lf_mask]}
    remove_ids = [i for i in old_ids if i != LF_CONTAINER_ID]
    if remove_ids:
        upd['remove'] = remove_ids
    LFUI.set_functions(scene, upd)

    # 4. Enable scene visibility='BOTH'
    p4.visibility = 'BOTH'

    # 5. Zero line_material_colors override amount on dual-channel target materials so VISIBLE & HIDDEN keep independent RGBs
    try:
        lm_prop = getattr(scene, lmui.PROP, None)
        if lm_prop is not None and getattr(lm_prop, 'payload_json', ''):
            lm_payload = json.loads(lm_prop.payload_json)
            changed = False
            for pol in lm_payload.get('policies', []):
                m_entry = pol.get('material')
                m_nm = m_entry.get('name') if isinstance(m_entry, dict) else m_entry
                if m_nm in target_mat_names and float(pol.get('amount', 0.0)) != 0.0:
                    pol['amount'] = 0.0
                    changed = True
            if changed:
                lmui.set_payload(scene, lm_payload)
    except Exception:
        pass

    # Validate compiled preset cleanly
    final_wrapped = json.loads(p4.preset_text.as_string())
    FA.checked(final_wrapped)
    plan = P4STYLE.compile_preset(final_wrapped['document'], final_wrapped['recipe'])
    lmc.resolve(scene, plan)

    return {
        'synced': True,
        'visibility': 'BOTH',
        'groups': configured_groups,
        'mask_container_id': LF_CONTAINER_ID,
        'occluder_count': len(occ_refs),
        'target_material_count': len(tgt_refs),
        'snapshot': snapshot,
    }


def apply_eye_through(
    scene,
    *,
    mode=MODE_SINGLE_VL,
    front_hair_materials=None,
    feature_specs=None,
    occluder_materials=None,
    head_object=None,
    head_fwd_axis='-Y',
    head_fwd_vector=None,
    through_opacity=0.66,
    enable_viewport_compositor='ALWAYS',
    sync_pencil4=True,
    hidden_size_ratio=0.84,
    hidden_opacity_ratio=0.68,
    hidden_color_lift=0.22,
    view_layer_name=None,
    effect_name=None,
    qualify_witness=True,
):
    """Apply Blender 5.3 Eye-Through-Hair + optional Pencil+ 4 Dual-Channel line sync."""
    _available(scene)
    _need(mode in MODES, f'无效眼透模式：{mode}，仅支持 {MODES}')
    _need(0.0 <= float(through_opacity) <= 1.0, '透发强度须在 0.0..1.0 之间')

    # Preserve original restore records if re-applying over an already-managed scene
    prev_state = {}
    if STATE_KEY in scene:
        try:
            prev_state = json.loads(str(scene[STATE_KEY]))
        except Exception:
            prev_state = {}

    if front_hair_materials is None or feature_specs is None or occluder_materials is None:
        detected = detect_candidates(scene)
        if front_hair_materials is None:
            front_hair_materials = detected['front_hair_materials']
        if feature_specs is None:
            feature_specs = detected['feature_specs']
        if occluder_materials is None:
            occluder_materials = detected['occluder_materials']
        if head_object is None and head_fwd_vector is None:
            head_object = detected['head_object']
            head_fwd_axis = detected['head_fwd_axis']

    front_hair_materials = [m for m in front_hair_materials if m in bpy.data.materials]
    _need(len(front_hair_materials) > 0, '未找到可用的前发/刘海材质，请先指定前发材质')
    normalized_features = []
    for item in feature_specs:
        if isinstance(item, str):
            role = _classify_material(item)
            w, cm = DEFAULT_ROLE_WEIGHTS.get(role, (0.90, (0.90, 0.85, 0.88, 1.0)))
            item = {'material': item, 'role': role, 'mask_weight': w, 'color_mult': list(cm), 'line_enabled': role in ('brow', 'eyeshadow')}
        if item.get('material') in bpy.data.materials:
            normalized_features.append(item)
    _need(len(normalized_features) > 0, '未找到可用的透发目标特征材质（眉毛/眼影/睫毛）')

    main_vl = scene.view_layers.get(view_layer_name) if view_layer_name else (
        scene.view_layers.get('MYGO_Main') or scene.view_layers[0]
    )
    _need(main_vl is not None, f'未找到视图层：{view_layer_name}')

    # Preserve original front-hair surface render method snapshot (only record first time!)
    orig_front_hair = dict(prev_state.get('orig_front_hair', {}))
    for mname in front_hair_materials:
        mat = bpy.data.materials[mname]
        if mname not in orig_front_hair:
            orig_front_hair[mname] = {
                'surface_render_method': str(mat.surface_render_method),
                'use_transparency_overlap': bool(mat.use_transparency_overlap),
                'use_transparent_shadow': bool(mat.use_transparent_shadow),
            }

    # Resolve effect slot name (reuse existing MYGO_01 slot if present and caller didn't override)
    if effect_name is None:
        if 'MYGO_01_BrowLashThroughBangs' in scene.compositor_effects:
            effect_name = 'MYGO_01_BrowLashThroughBangs'
        elif prev_state.get('effect_name'):
            effect_name = prev_state['effect_name']
        else:
            effect_name = EFFECT_NAME

    head_fwd = _resolve_head_forward(scene, head_object=head_object, head_fwd_axis=head_fwd_axis,
                                     explicit_vector=head_fwd_vector)

    if mode == MODE_SINGLE_VL:
        _ensure_view_layer_aovs(main_vl)
        # Turn off managed DUAL_VL if previously created
        old_dual = scene.view_layers.get(DUAL_VL_NAME)
        if old_dual:
            old_dual.use = False
        # 1. Switch front-hair materials to BLENDED (overlap=False, transparent_shadow=False)
        for mname in front_hair_materials:
            mat = bpy.data.materials[mname]
            mat.surface_render_method = 'BLENDED'
            mat.use_transparency_overlap = False
            mat.use_transparent_shadow = False
        # 2. Inject dual Shader AOVs into each target feature material
        for spec in normalized_features:
            mat = bpy.data.materials[spec['material']]
            _inject_feature_aov_nodes(
                mat,
                mask_weight=spec.get('mask_weight', 1.0),
                color_mult=spec.get('color_mult', (0.90, 0.84, 0.88, 1.0)),
                head_fwd=head_fwd,
            )
        source_layer_name = main_vl.name
    else:
        # DUAL_VL Production Isolation mode: restore front-hair materials to original opaque/dithered method
        for mname in front_hair_materials:
            mat = bpy.data.materials[mname]
            orig = orig_front_hair.get(mname)
            if orig:
                mat.surface_render_method = orig['surface_render_method']
                mat.use_transparency_overlap = orig['use_transparency_overlap']
                mat.use_transparent_shadow = orig['use_transparent_shadow']
        dual_vl = _ensure_dual_vl(
            scene,
            front_hair_names=front_hair_materials,
            feature_names=[s['material'] for s in normalized_features],
        )
        source_layer_name = dual_vl.name

    # 3. Build & mount Blender 5.3 native Compositor Effect at slot 0
    existing_ef = scene.compositor_effects.get(effect_name)
    group_name = (existing_ef.node_group.name if (existing_ef and existing_ef.node_group) else EFFECT_GROUP_NAME)
    ng = _ensure_compositor_effect_node_group(
        group_name,
        mode=mode,
        source_layer_name=source_layer_name,
        through_opacity=through_opacity,
    )
    attached_name = _attach_effect_at_slot0(scene, effect_name, ng, through_opacity)

    # 4. Enable viewport compositor across 3D views for real-time WYSIWYG
    if enable_viewport_compositor in ('ALWAYS', 'CAMERA', 'DISABLED'):
        for scr in bpy.data.screens:
            for area in scr.areas:
                if area.type == 'VIEW_3D':
                    for sp in area.spaces:
                        if sp.type == 'VIEW_3D' and hasattr(sp.shading, 'use_compositor'):
                            sp.shading.use_compositor = enable_viewport_compositor

    # 5. Optional Pencil+ 4 Dual-Channel Line Sync
    p4_report = {'synced': False, 'reason': 'skipped by caller'}
    p4_snapshot = prev_state.get('pencil4_snapshot')
    if sync_pencil4:
        p4_report = _sync_pencil4_dual_channel(
            scene,
            feature_specs=normalized_features,
            occluder_materials=occluder_materials,
            hidden_size_ratio=hidden_size_ratio,
            hidden_opacity_ratio=hidden_opacity_ratio,
            hidden_color_lift=hidden_color_lift,
        )
        if p4_snapshot is None and p4_report.get('snapshot'):
            p4_snapshot = p4_report['snapshot']

    # 6. Re-qualify native_surface_witness on touched LightAccumulation materials
    witness_checked = {}
    if qualify_witness:
        from . import native_surface_witness as nsw
        touched = set(front_hair_materials) | {s['material'] for s in normalized_features}
        for mname in sorted(touched):
            mat = bpy.data.materials[mname]
            if mat.node_tree and any(n.bl_idname == 'ShaderNodeLightAccumulation' for n in mat.node_tree.nodes):
                nsw.qualify(scene, mat)
                witness_checked[mname] = bool(nsw.valid(mat.node_tree))

    # Persist full managed state on scene for idempotent inspection & lossless removal
    state = {
        'profile': PROFILE,
        'mode': mode,
        'view_layer': main_vl.name,
        'effect_name': attached_name,
        'effect_group': ng.name,
        'through_opacity': float(through_opacity),
        'front_hair_materials': front_hair_materials,
        'feature_specs': normalized_features,
        'occluder_materials': list(occluder_materials),
        'head_object': head_object if isinstance(head_object, str) else (head_object.name if head_object else None),
        'head_fwd_axis': head_fwd_axis,
        'head_fwd_vector': list(head_fwd),
        'orig_front_hair': orig_front_hair,
        'pencil4_synced': bool(p4_report.get('synced')),
        'pencil4_snapshot': p4_snapshot,
    }
    scene[STATE_KEY] = json.dumps(state, ensure_ascii=False)

    return {
        'profile': PROFILE,
        'mode': mode,
        'view_layer': main_vl.name,
        'effect_name': attached_name,
        'effect_group': ng.name,
        'through_opacity': float(through_opacity),
        'front_hair_materials': front_hair_materials,
        'feature_materials': [s['material'] for s in normalized_features],
        'occluder_count': len(occluder_materials),
        'head_fwd_vector': list(head_fwd),
        'pencil4': {k: v for k, v in p4_report.items() if k != 'snapshot'},
        'witness': witness_checked,
    }


def quick_setup(
    scene,
    *,
    mode=MODE_SINGLE_VL,
    through_opacity=0.66,
    include_eyes=False,
    sync_pencil4=True,
    enable_viewport_compositor='ALWAYS',
    character_objects=None,
):
    """One-click auto-detect + configure Blender 5.3 Eye-Through-Hair & Pencil+ 4 Dual-Channel lines."""
    detected = detect_candidates(scene, character_objects=character_objects, include_eyes=include_eyes)
    return apply_eye_through(
        scene,
        mode=mode,
        front_hair_materials=detected['front_hair_materials'],
        feature_specs=detected['feature_specs'],
        occluder_materials=detected['occluder_materials'],
        head_object=detected['head_object'],
        head_fwd_axis=detected['head_fwd_axis'],
        through_opacity=through_opacity,
        enable_viewport_compositor=enable_viewport_compositor,
        sync_pencil4=sync_pencil4,
    )


def update_opacity(scene, through_opacity):
    """Fast real-time update of through-hair opacity without rebuilding AOVs or Pencil+ 4 presets."""
    _available(scene)
    _need(0.0 <= float(through_opacity) <= 1.0, '透发强度须在 0.0..1.0 之间')
    _need(STATE_KEY in scene, '当前场景尚未启用受管眉眼透发')
    state = json.loads(str(scene[STATE_KEY]))
    ef = scene.compositor_effects.get(state['effect_name'])
    _need(ef is not None and ef.node_group is not None, f'未找到合成器眼透效果：{state["effect_name"]}')
    ng = ef.node_group
    sid = _find_effect_socket_id(ng, 'Through Opacity')
    if sid:
        for it in ng.interface.items_tree:
            if it.item_type == 'SOCKET' and it.identifier == sid:
                it.default_value = float(through_opacity)
        if hasattr(ef, 'properties') and hasattr(ef.properties, 'inputs'):
            prop = getattr(ef.properties.inputs, sid, None)
            if prop is not None and hasattr(prop, 'value'):
                prop.value = float(through_opacity)
    state['through_opacity'] = float(through_opacity)
    scene[STATE_KEY] = json.dumps(state, ensure_ascii=False)
    return {'effect_name': ef.name, 'through_opacity': float(through_opacity)}


def inspect_eye_through(scene):
    """Read-only diagnostic report for managed or legacy Eye-Through-Hair state in scene."""
    state = None
    if STATE_KEY in scene:
        try:
            state = json.loads(str(scene[STATE_KEY]))
        except Exception:
            state = None

    vl_name = state['view_layer'] if state else (
        'MYGO_Main' if 'MYGO_Main' in scene.view_layers else scene.view_layers[0].name
    )
    vl = scene.view_layers.get(vl_name)
    aovs = {a.name: a.type for a in vl.aovs} if vl else {}

    # Inspect compositor effects
    effect_info = None
    ef_names = [state['effect_name']] if state else [EFFECT_NAME, 'MYGO_01_BrowLashThroughBangs']
    for ename in ef_names:
        ef = scene.compositor_effects.get(ename)
        if ef is not None:
            opacity_val = None
            if ef.node_group:
                sid = _find_effect_socket_id(ef.node_group, 'Through Opacity')
                if sid and hasattr(ef, 'properties') and hasattr(ef.properties, 'inputs'):
                    prop = getattr(ef.properties.inputs, sid, None)
                    if prop is not None and hasattr(prop, 'value'):
                        opacity_val = float(prop.value)
            effect_info = {
                'name': ef.name,
                'node_group': ef.node_group.name if ef.node_group else None,
                'enable_for_preview': bool(ef.enable_for_preview),
                'enable_for_render': bool(ef.enable_for_render),
                'through_opacity': opacity_val,
            }
            break

    # Check front-hair materials and AOV-equipped materials
    fh_status = {}
    if state:
        for mname in state.get('front_hair_materials', []):
            m = bpy.data.materials.get(mname)
            if m:
                fh_status[mname] = {
                    'surface_render_method': str(m.surface_render_method),
                    'use_transparency_overlap': bool(m.use_transparency_overlap),
                    'use_transparent_shadow': bool(m.use_transparent_shadow),
                }

    aov_mats = []
    for m in bpy.data.materials:
        if not m.node_tree:
            continue
        names = [n.aov_name for n in m.node_tree.nodes if n.bl_idname == 'ShaderNodeOutputAOV']
        if AOV_COLOR in names or AOV_MASK in names:
            aov_mats.append({'material': m.name, 'aovs': sorted(set(names))})

    # Inspect Pencil+ 4 dual-channel & line_functions mask state
    p4_status = {'present': False}
    p4 = getattr(scene, 'toon_viewport_preview', None)
    if p4 is not None and getattr(p4, 'preset_text', None) and p4.preset_text.as_string().strip():
        try:
            doc = json.loads(p4.preset_text.as_string())['document']
            grps = doc['inputs']['projection']['editor_document']['groups']
            hid_groups = [g.get('label', g['uid']) for g in grps if g.get('hidden_enabled')]
            from ..toon_viewport_preview import line_functions as LF
            rec = LF.records(doc)
            containers = rec['containers'] if rec else []
            p4_status = {
                'present': True,
                'visibility': str(p4.visibility),
                'hidden_enabled_groups': hid_groups,
                'line_function_containers': [
                    {
                        'id': c['id'],
                        'mask_hidden': bool(c.get('mask_hidden_lines_of_targets')),
                        'draw_hidden': bool(c.get('draw_hidden_lines_of_targets')),
                        'occluders': len(c.get('materials', ())),
                        'targets': len(c.get('mask_materials', ())),
                    }
                    for c in containers
                ],
            }
        except Exception as exc:
            p4_status = {'present': True, 'error': str(exc)}

    # Check native_surface_witness on managed/touched materials (plus global LightAccumulation summary)
    from . import native_surface_witness as nsw
    touched_names = set()
    if state:
        touched_names |= set(state.get('front_hair_materials', []))
        touched_names |= {s['material'] for s in state.get('feature_specs', [])}
    witness_touched = {}
    witness_all = {}
    for m in bpy.data.materials:
        if m.users > 0 and m.node_tree and any(n.bl_idname == 'ShaderNodeLightAccumulation' for n in m.node_tree.nodes):
            ok = bool(nsw.valid(m.node_tree))
            witness_all[m.name] = ok
            if m.name in touched_names:
                witness_touched[m.name] = ok

    return {
        'managed': state is not None,
        'profile': state.get('profile') if state else None,
        'mode': state.get('mode') if state else None,
        'view_layer': vl_name,
        'view_layer_aovs': aovs,
        'dual_view_layer_active': bool(scene.view_layers.get(DUAL_VL_NAME) and scene.view_layers[DUAL_VL_NAME].use),
        'compositor_effect': effect_info,
        'front_hair': fh_status,
        'aov_feature_materials': aov_mats,
        'pencil4': p4_status,
        'native_surface_witness': witness_touched if touched_names else witness_all,
        'all_light_accum_witness': witness_all,
    }


def remove_eye_through(scene, *, restore_pencil4=True, qualify_witness=True):
    """Losslessly remove managed Eye-Through-Hair setup and restore original materials/effects/lines."""
    _available(scene)
    _need(STATE_KEY in scene, '当前场景没有受管的 5.3 眉眼透发记录可移除')
    state = json.loads(str(scene[STATE_KEY]))

    # 1. Restore front-hair materials to original render methods
    restored_fh = []
    for mname, orig in state.get('orig_front_hair', {}).items():
        mat = bpy.data.materials.get(mname)
        if mat and _local_material(mat):
            mat.surface_render_method = orig['surface_render_method']
            mat.use_transparency_overlap = orig['use_transparency_overlap']
            mat.use_transparent_shadow = orig['use_transparent_shadow']
            restored_fh.append(mname)

    # 2. Remove injected EyeThru AOV nodes from feature materials
    cleaned_features = []
    for spec in state.get('feature_specs', []):
        mat = bpy.data.materials.get(spec['material'])
        if mat and _remove_eyethru_nodes_from_material(mat) > 0:
            cleaned_features.append(mat.name)

    # 3. Remove managed compositor effect (keep custom MYGO slot intact only if not ours? No, remove managed slot cleanly)
    ef_name = state.get('effect_name')
    if ef_name and ef_name in scene.compositor_effects:
        ef = scene.compositor_effects[ef_name]
        ng = ef.node_group
        scene.compositor_effects.remove(ef)
        if ng and ng.name == EFFECT_GROUP_NAME and ng.users == 0:
            bpy.data.node_groups.remove(ng)

    # 4. Remove secondary DUAL_VL if present
    dual_vl = scene.view_layers.get(DUAL_VL_NAME)
    if dual_vl is not None and len(scene.view_layers) > 1:
        scene.view_layers.remove(dual_vl)

    # 5. Optionally restore Pencil+ 4 snapshot
    p4_restored = False
    snap = state.get('pencil4_snapshot')
    if restore_pencil4 and snap:
        p4 = getattr(scene, 'toon_viewport_preview', None)
        if p4 is not None and getattr(p4, 'preset_text', None):
            p4.preset_text.clear()
            p4.preset_text.write(snap['preset_text'])
            p4.visibility = snap['visibility']
            if snap.get('line_material_payload'):
                from . import line_material_ui as lmui
                try:
                    lmui.set_payload(scene, json.loads(snap['line_material_payload']))
                except Exception:
                    pass
            p4_restored = True

    if qualify_witness:
        from . import native_surface_witness as nsw
        for mname in set(restored_fh) | set(cleaned_features):
            mat = bpy.data.materials.get(mname)
            if mat and mat.node_tree and any(n.bl_idname == 'ShaderNodeLightAccumulation' for n in mat.node_tree.nodes):
                nsw.qualify(scene, mat)

    del scene[STATE_KEY]
    return {
        'removed': True,
        'restored_front_hair': restored_fh,
        'cleaned_features': cleaned_features,
        'pencil4_restored': p4_restored,
    }
