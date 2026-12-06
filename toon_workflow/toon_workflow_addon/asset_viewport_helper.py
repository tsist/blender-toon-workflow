# SPDX-License-Identifier: GPL-3.0-or-later
"""Zero-script asset viewport material/lighting helper & pure-JSON atmosphere switcher for Toon Workflow."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional, Tuple

import bpy
from bpy.app.handlers import persistent
from bpy.props import StringProperty
from mathutils import Euler

_registered = False
_classes_registered = []
_descriptor = None

_ATM_CACHE_KEY: Optional[Tuple[int, int, str, str]] = None
_ATM_CACHE_DATA: Dict[str, Any] = {}

_SHORT_LABELS = {
    "classroom_daylight": "教室日光",
    "golden_sunset": "暖金夕阳",
    "ring_stage_backlit": "舞台逆光",
    "rainy_night_cool": "阴雨夜景",
}

_FALLBACK_NODE_GROUP = "三渲二53_普通灯光兜底开关"
_FALLBACK_NODE_NAME = "MYGO_DefaultLightFallback_Value"
_UNLIT_NODE_GROUP = "三渲二53_无光预览回退控制"
_UNLIT_NODE_NAME = "MYGO_UnlitPreview_Value"


def find_readme_text(scene=None):
    """Locate an embedded Markdown readme text block in the current .blend."""
    sc = scene or getattr(bpy.context, "scene", None)
    if sc is not None:
        hint = sc.get("asset_readme_text")
        if isinstance(hint, bpy.types.Text):
            return hint
        if isinstance(hint, str) and hint in bpy.data.texts:
            return bpy.data.texts[hint]
    exact = bpy.data.texts.get("00_使用说明-千早爱音素体资产.md")
    if exact is not None:
        return exact
    for txt in bpy.data.texts:
        if txt.name.lower().endswith(".md") and ("使用说明" in txt.name or "readme" in txt.name.lower()):
            return txt
    return None


def _looks_like_atmosphere_dict(data: Any) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    return any(
        isinstance(v, dict) and "key_rot_deg" in v and "label" in v
        for v in data.values()
    )


def find_atmosphere_text(scene=None):
    """Locate an embedded pure-JSON atmosphere preset text block (zero Python execution)."""
    sc = scene or getattr(bpy.context, "scene", None)
    candidates = []
    if sc is not None:
        hint = sc.get("asset_atmos_config")
        if isinstance(hint, bpy.types.Text):
            return hint
        if isinstance(hint, str):
            candidates.append(hint)
    candidates.extend(("千早爱音-四氛围预设配置.json", "mygo_53_atmospheres.json"))
    for cname in candidates:
        txt = bpy.data.texts.get(cname)
        if txt is not None:
            return txt
    for txt in bpy.data.texts:
        if txt.name.lower().endswith(".json") and ("氛围" in txt.name or "atmosphere" in txt.name.lower()):
            return txt
    return None


def load_scene_atmospheres(scene=None) -> Dict[str, Dict[str, Any]]:
    """Read pure-JSON atmosphere presets from embedded bpy.data.texts without running any script."""
    global _ATM_CACHE_KEY, _ATM_CACHE_DATA
    txt = find_atmosphere_text(scene)
    if txt is None:
        return {}
    lines = txt.lines
    n_lines = len(lines)
    first_line = lines[0].body if n_lines else ""
    last_line = lines[-1].body if n_lines else ""
    cache_key = (txt.as_pointer(), n_lines, first_line, last_line)
    if _ATM_CACHE_KEY == cache_key:
        return _ATM_CACHE_DATA
    try:
        raw = json.loads(txt.as_string())
    except (ValueError, TypeError):
        return {}
    if not _looks_like_atmosphere_dict(raw):
        return {}
    clean = {
        str(k): v
        for k, v in raw.items()
        if isinstance(v, dict) and "key_rot_deg" in v
    }
    _ATM_CACHE_KEY = cache_key
    _ATM_CACHE_DATA = clean
    return clean


def _set_effect_inputs(scene, effect_name: str, group_name: str, values_by_name: Dict[str, Any]) -> None:
    ng = bpy.data.node_groups.get(group_name)
    if ng and getattr(ng, "interface", None):
        for item in ng.interface.items_tree:
            if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.name in values_by_name:
                val = values_by_name[item.name]
                item.default_value = tuple(val) if isinstance(val, list) else val
    effects = getattr(scene, "compositor_effects", None)
    ef = effects.get(effect_name) if effects is not None else None
    if ef and ng and getattr(ef, "properties", None) and getattr(ef.properties, "inputs", None):
        for sock in ng.interface.items_tree:
            if sock.item_type == "SOCKET" and sock.in_out == "INPUT" and sock.name in values_by_name:
                ctrl = getattr(ef.properties.inputs, sock.identifier, None)
                if ctrl is not None and hasattr(ctrl, "value"):
                    val = values_by_name[sock.name]
                    ctrl.value = tuple(val) if isinstance(val, list) else val


def apply_atmosphere(atm_name: str = "classroom_daylight", scene=None) -> str:
    """Apply an embedded pure-JSON MYGO/5.3 toon atmosphere preset natively (no exec / no .py)."""
    scene = scene or bpy.context.scene
    atms = load_scene_atmospheres(scene)
    if atm_name not in atms:
        raise ValueError(f"未找到氛围预设 '{atm_name}'，可选项：{list(atms.keys())}")
    cfg = atms[atm_name]
    scene["mygo_atmosphere"] = atm_name

    # 1. Four-role Sun rig
    for name, role, r_key, c_key, e_key in (
        ("主光-太阳灯", 1.0, "key_rot_deg", "key_color", "key_energy"),
        ("面部主光-太阳灯", 4.0, "key_rot_deg", "key_color", "key_energy"),
        ("补光-太阳灯", 2.0, "fill_rot_deg", "fill_color", "fill_energy"),
        ("轮廓光-太阳灯", 3.0, "rim_rot_deg", "rim_color", "rim_energy"),
    ):
        obj = bpy.data.objects.get(name)
        if obj and obj.type == "LIGHT" and r_key in cfg and c_key in cfg and e_key in cfg:
            obj.rotation_euler = Euler([math.radians(a) for a in cfg[r_key]], "XYZ")
            obj.data.color = tuple(cfg[c_key])
            obj.data.energy = float(cfg[e_key])
            obj.data.use_shadow = role in (1.0, 4.0)
            obj["mygo_light_role"] = float(role)
            obj.data["mygo_light_role"] = float(role)

    # 2. World vertical gradient (Camera-ray only)
    world = bpy.data.worlds.get("千早爱音-环境世界") or scene.world
    if world and world.node_tree and "world_bot" in cfg and "world_top" in cfg:
        for node in world.node_tree.nodes:
            if node.bl_idname == "ShaderNodeMix" and node.data_type == "RGBA":
                node.inputs["A"].default_value = tuple(cfg["world_bot"])
                node.inputs["B"].default_value = tuple(cfg["world_top"])

    def upd_mat(mname: str, **kwargs: Any) -> None:
        mat = bpy.data.materials.get(mname)
        if not mat or not mat.node_tree:
            return
        grp = mat.node_tree.nodes.get("MYGO_Shader")
        if not grp:
            return
        for key, val in kwargs.items():
            if key in grp.inputs and not grp.inputs[key].is_linked:
                grp.inputs[key].default_value = tuple(val) if isinstance(val, list) else val

    # 3. Face & Nose Patch
    face_kci = cfg.get("face_key_color_influence", 0.72)
    bangs_off = float(cfg.get("bangs_shadow_offset", 0.0105))
    bangs_soft = float(cfg.get("bangs_cast_softness", 0.028))
    bangs_w = float(cfg.get("face_bangs_cast_weight", 1.0))
    upd_mat(
        "千早爱音-面部（面部UV)",
        **{
            "Shadow Tint": cfg["skin_shadow_tint"],
            "Shadow Lift": cfg["skin_shadow_lift"],
            "Bangs Cast Weight": bangs_w,
            "Bangs Cast Softness": bangs_soft,
            "Bangs Shadow Offset": bangs_off,
            "Fill Strength": cfg["fill_strength"],
            "Rim Strength": cfg["rim_strength_face"],
            "Key Color Influence": face_kci,
        },
    )
    upd_mat(
        "千早爱音-鼻影面片（面部UV)",
        **{
            "Shadow Tint": cfg["skin_shadow_tint"],
            "Shadow Lift": cfg["skin_shadow_lift"],
            "Fill Strength": cfg["fill_strength"],
            "Key Color Influence": face_kci,
        },
    )

    # 4. Body Skin & Artistic Normal Field blur iterations
    upd_mat(
        "千早爱音-躯干",
        **{
            "Shadow Tint": cfg.get("body_shadow_tint", cfg["skin_shadow_tint"]),
            "Shadow Lift": cfg.get("body_shadow_lift", cfg["skin_shadow_lift"]),
            "Cel Low": cfg.get("body_cel_low", -0.070),
            "Cel High": cfg.get("body_cel_high", 0.155),
            "Cast Weight": cfg.get("body_cast_weight", 0.85),
            "Cast Softness": cfg.get("body_cast_softness", 0.028),
            "Head Cast Weight": cfg.get("body_head_cast_weight", 1.0),
            "Fill Strength": cfg["fill_strength"] * 0.78,
            "Rim Strength": cfg["rim_strength_face"],
            "Key Color Influence": cfg.get("body_key_color_influence", 0.70),
        },
    )

    body_obj = bpy.data.objects.get("千早爱音-躯干网格")
    if body_obj is None:
        body_obj = next(
            (o for o in bpy.data.objects if o.type == "MESH" and "躯干-艺术法向场" in o.modifiers),
            None,
        )
    if body_obj:
        bmod = body_obj.modifiers.get("躯干-艺术法向场")
        if bmod and bmod.node_group and getattr(bmod, "properties", None) and getattr(bmod.properties, "inputs", None):
            sids = {
                it.name: it.identifier
                for it in bmod.node_group.interface.items_tree
                if it.item_type == "SOCKET" and it.in_out == "INPUT"
            }
            for sname, jkey, default_v in (
                ("Unified Blur Iters", "body_unified_blur_iters", 64),
                ("Macro Rim Blur Iters", "body_macro_rim_blur_iters", 80),
                ("Detail Fine Blur Iters", "body_detail_fine_blur_iters", 3),
            ):
                if sname in sids:
                    ctrl = getattr(bmod.properties.inputs, sids[sname], None)
                    if ctrl is not None:
                        ctrl.value = int(cfg.get(jkey, default_v))

    ng_body = bpy.data.node_groups.get("三渲二53_躯干皮肤着色核")
    if ng_body and ("body_head_cast_edge_min" in cfg or "body_head_cast_edge_max" in cfg):
        hmin = float(cfg.get("body_head_cast_edge_min", 0.915))
        hmax = float(cfg.get("body_head_cast_edge_max", 1.075))
        for node in ng_body.nodes:
            if node.bl_idname == "ShaderNodeMapRange" and node.interpolation_type == "SMOOTHSTEP":
                if 0.85 <= node.inputs[1].default_value <= 0.96 and 1.00 <= node.inputs[2].default_value <= 1.15:
                    node.inputs[1].default_value = hmin
                    node.inputs[2].default_value = hmax
                    break

    # 5. Front & Back Hair
    hair_spec_col = cfg.get("hair_spec_color", [1.0, 0.935, 0.950, 1.0])
    hair_kci = cfg.get("hair_key_color_influence", 0.68)
    for hmat in ("MU基础三渲二", "千早爱音-后发"):
        is_front = hmat == "MU基础三渲二"
        upd_mat(
            hmat,
            **{
                "Shadow Tint": cfg["hair_shadow_tint"],
                "Shadow Lift": cfg["hair_shadow_lift"],
                "Spec Color": hair_spec_col,
                "Spec Strength": cfg["hair_spec_strength"],
                "Spec Band Height": cfg.get("hair_spec_band_height", 0.146),
                "Spec Band Width": cfg.get("hair_spec_band_width", 0.0165),
                "Orig Highlight Strength": cfg.get("hair_orig_hl_strength", 0.80) if is_front else 0.0,
                "Ribbon Highlight Strength": cfg.get("hair_ribbon_hl_strength", 0.68),
                "Fill Strength": cfg["fill_strength"] * 1.08,
                "Rim Strength": cfg["rim_strength_hair"],
                "Key Color Influence": hair_kci,
                "Hair Cast Weight": cfg.get("hair_cast_weight_front", 0.90) if is_front else cfg.get("hair_cast_weight_back", 1.0),
                "Hair Cast Softness": cfg.get("hair_cast_softness_front", 0.032) if is_front else cfg.get("hair_cast_softness_back", 0.038),
                "Inner Cavity Strength": cfg.get("hair_inner_cavity", 1.0),
                "Key Backlit Rim Boost": cfg.get("hair_backlit_rim_boost", 0.42),
                "Rim Raw Normal Gate": cfg.get("hair_rim_raw_normal_gate", 0.38),
                "Second Shadow Depth": cfg.get("hair_second_shadow_depth", 1.0),
            },
        )

    # 6. Decoupled Eye / Sclera / Eyeshadow / Lash / Brow / Teeth / Oral Cavity
    eye_tint = cfg.get("eye_shadow_tint", cfg["skin_shadow_tint"])
    eye_lift = cfg.get("eye_shadow_lift", cfg["skin_shadow_lift"])
    sclera_tint = cfg.get("sclera_shadow_tint", eye_tint)
    sclera_lift = cfg.get("sclera_shadow_lift", eye_lift)
    eye_kci = cfg.get("eye_key_color_influence", 0.52)

    upd_mat(
        "千早爱音-瞳孔",
        **{
            "Shadow Tint": eye_tint,
            "Shadow Lift": eye_lift,
            "Shadow Mult": cfg["eye_shadow_mult"],
            "Catchlight Boost": cfg.get("eye_catchlight_boost", 0.18),
            "Bangs Cast Weight": 0.80 * bangs_w,
            "Bangs Cast Softness": bangs_soft,
            "Bangs Shadow Offset": bangs_off,
            "Fill Strength": cfg["fill_strength"],
            "Key Color Influence": eye_kci,
        },
    )
    upd_mat(
        "千早爱音-眼部（面部UV)",
        **{
            "Shadow Tint": sclera_tint,
            "Shadow Lift": sclera_lift,
            "Shadow Mult": cfg.get("sclera_shadow_mult", cfg["eye_shadow_mult"]),
            "Bangs Cast Weight": bangs_w,
            "Bangs Cast Softness": bangs_soft,
            "Bangs Shadow Offset": bangs_off,
            "Fill Strength": cfg["fill_strength"],
            "Key Color Influence": eye_kci,
        },
    )
    upd_mat(
        "千早爱音-牙齿（面部UV)",
        **{
            "Shadow Tint": sclera_tint,
            "Shadow Lift": sclera_lift,
            "Shadow Mult": cfg.get("sclera_shadow_mult", cfg["eye_shadow_mult"]),
            "Bangs Cast Weight": 0.0,
            "Bangs Cast Softness": bangs_soft,
            "Bangs Shadow Offset": bangs_off,
            "Fill Strength": cfg["fill_strength"],
            "Key Color Influence": eye_kci,
        },
    )
    upd_mat(
        "千早爱音-眼部阴影（面部UV)",
        **{
            "Shadow Tint": cfg.get("eye_overlay_shadow_tint", eye_tint),
            "Shadow Lift": cfg.get("eye_overlay_shadow_lift", eye_lift),
            "Shadow Mult": cfg["eye_shadow_mult"],
            "Bangs Cast Weight": 0.0,
            "Fill Strength": cfg["fill_strength"],
            "Key Color Influence": eye_kci,
        },
    )
    for bmat in ("千早爱音-睫毛", "千早爱音-下睫毛", "千早爱音-眉毛（面部UV)"):
        upd_mat(
            bmat,
            **{
                "Shadow Tint": cfg["skin_shadow_tint"],
                "Shadow Lift": cfg["skin_shadow_lift"],
                "Shadow Mult": cfg["eye_shadow_mult"],
                "Bangs Cast Weight": bangs_w,
                "Bangs Cast Softness": bangs_soft,
                "Bangs Shadow Offset": bangs_off,
                "Fill Strength": cfg["fill_strength"],
                "Key Color Influence": eye_kci,
            },
        )
    upd_mat(
        "千早爱音-眼影（面部UV)",
        **{
            "Shadow Tint": cfg["skin_shadow_tint"],
            "Shadow Lift": cfg["skin_shadow_lift"],
            "Shadow Mult": cfg.get("eyeshadow_shadow_mult", 0.74),
            "Bangs Cast Weight": bangs_w,
            "Bangs Cast Softness": bangs_soft,
            "Bangs Shadow Offset": bangs_off,
            "Fill Strength": cfg["fill_strength"],
            "Key Color Influence": eye_kci,
        },
    )
    upd_mat(
        "千早爱音-口腔（面部UV）",
        **{
            "Shadow Tint": cfg.get("oral_shadow_tint", [0.780, 0.460, 0.590, 1.0]),
            "Shadow Lift": cfg.get("oral_shadow_lift", [0.007, 0.0035, 0.006, 1.0]),
            "Shadow Mult": cfg.get("oral_shadow_mult", 0.58),
            "Bangs Cast Weight": 0.0,
            "Bangs Cast Softness": bangs_soft,
            "Bangs Shadow Offset": bangs_off,
            "Fill Strength": cfg["fill_strength"],
            "Key Color Influence": eye_kci,
        },
    )

    # 7. Cloth / T-Shirt
    tshirt_kwargs = {
        "Shadow Tint": cfg["cloth_shadow_tint"],
        "Shadow Lift": cfg["cloth_shadow_lift"],
        "Cast Weight": cfg.get("cloth_cast_weight", 1.0),
        "Cast Softness": cfg.get("cloth_cast_softness", 0.032),
        "Fill Strength": cfg["fill_strength"],
        "Rim Strength": cfg["rim_strength_face"] * 1.15,
        "Key Color Influence": cfg.get("cloth_key_color_influence", 0.70),
    }
    if "cloth_base_color" in cfg:
        tshirt_kwargs["Base Color"] = cfg["cloth_base_color"]
    upd_mat("MYGO_53_TShirt", **tshirt_kwargs)

    # 8. Blender 5.3 Scene Compositor Effects
    _set_effect_inputs(
        scene,
        "合成01_眉眼透发",
        "合成节点01_眉眼透发",
        {
            "Through Opacity": float(cfg.get("eye_through_opacity", 0.66)),
            "Through Tint": cfg.get("eye_through_tint", [1.0, 1.0, 1.0, 1.0]),
        },
    )
    _set_effect_inputs(
        scene,
        "合成02_柔光辉光",
        "合成节点02_柔光辉光",
        {
            "Threshold": cfg["bloom_threshold"],
            "Size": cfg["bloom_size"],
            "Strength": cfg["bloom_strength"],
        },
    )
    t3 = bpy.data.node_groups.get("合成节点03_摄影调色")
    if t3 and "grade_lift" in cfg and "grade_gamma" in cfg and "grade_gain" in cfg:
        for node in t3.nodes:
            if node.bl_idname == "CompositorNodeColorBalance":
                node.inputs[4].default_value = (*cfg["grade_lift"], 1.0)
                node.inputs[6].default_value = (*cfg["grade_gamma"], 1.0)
                node.inputs[8].default_value = (*cfg["grade_gain"], 1.0)
    if "sat" in cfg:
        _set_effect_inputs(scene, "合成03_摄影调色", "合成节点03_摄影调色", {"Saturation": cfg["sat"]})

    return str(cfg.get("label") or atm_name)


def has_toon53_scene_lights() -> bool:
    """Return True when the file uses Blender 5.3 Toon light-accumulation shaders that require Scene Lights."""
    if bpy.data.node_groups.get(_FALLBACK_NODE_GROUP) or bpy.data.node_groups.get(_UNLIT_NODE_GROUP):
        return True
    return any(o.type == "LIGHT" and "mygo_light_role" in o for o in bpy.data.objects)


def sync_material_preview_lights() -> int:
    """Enable Scene Lights & Scene World on 3D Viewports so 5.3 Toon shaders never render pitch black."""
    if not has_toon53_scene_lights():
        return 0
    changed = 0
    for scr in bpy.data.screens:
        for area in scr.areas:
            if area.type != "VIEW_3D":
                continue
            sp = area.spaces.active
            if sp and getattr(sp, "shading", None):
                if not sp.shading.use_scene_lights:
                    sp.shading.use_scene_lights = True
                    changed += 1
                if not sp.shading.use_scene_world:
                    sp.shading.use_scene_world = True
                    changed += 1
    return changed


def _sync_lights_timer():
    try:
        sync_material_preview_lights()
    except Exception:
        pass
    return None


@persistent
def _on_load_post(_dummy):
    try:
        sync_material_preview_lights()
        if not bpy.app.background:
            bpy.app.timers.register(_sync_lights_timer, first_interval=0.1)
    except Exception:
        pass


def has_asset_helper(scene=None) -> bool:
    """Return True if the current scene contains 5.3 asset viewport helpers or pure-JSON atmospheres."""
    sw_ng = bpy.data.node_groups.get(_FALLBACK_NODE_GROUP)
    if sw_ng and _FALLBACK_NODE_NAME in sw_ng.nodes:
        return True
    unlit_ng = bpy.data.node_groups.get(_UNLIT_NODE_GROUP)
    if unlit_ng and _UNLIT_NODE_NAME in unlit_ng.nodes:
        return True
    if find_readme_text(scene) is not None:
        return True
    if load_scene_atmospheres(scene):
        return True
    return False


class TOON53_OT_open_asset_readme(bpy.types.Operator):
    bl_idname = "toon53.open_asset_readme"
    bl_label = "打开内置使用说明文档"
    bl_description = "在文本编辑器中打开工程内置的 Markdown 资产说明文档"

    def execute(self, context):
        txt = find_readme_text(context.scene)
        if txt is None:
            self.report({"WARNING"}, "当前工程未找到内置使用说明文档")
            return {"CANCELLED"}
        txt.current_line_index = 0
        for win in context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "TEXT_EDITOR":
                    area.spaces.active.text = txt
                    area.spaces.active.show_word_wrap = True
                    area.spaces.active.show_line_numbers = False
                    self.report({"INFO"}, f"已在文本编辑器打开《{txt.name}》")
                    return {"FINISHED"}
        try:
            bpy.ops.wm.window_new()
            new_win = context.window_manager.windows[-1]
            area = new_win.screen.areas[0]
            area.type = "TEXT_EDITOR"
            area.spaces.active.text = txt
            area.spaces.active.show_word_wrap = True
            area.spaces.active.show_line_numbers = False
            self.report({"INFO"}, f"已在新窗口打开《{txt.name}》")
        except Exception:
            self.report({"INFO"}, f"请在文本编辑器中手动选择 {txt.name} 查看")
        return {"FINISHED"}


class TOON53_OT_apply_asset_atmosphere(bpy.types.Operator):
    bl_idname = "toon53.apply_asset_atmosphere"
    bl_label = "切换资产氛围预设"
    bl_description = "直接读取内置纯 JSON 氛围配置切换配套太阳灯、材质色板与 5.3 合成器（零脚本执行）"
    bl_options = {"REGISTER", "UNDO"}

    atm_name: StringProperty(name="氛围键名", default="classroom_daylight")

    def execute(self, context):
        try:
            label = apply_atmosphere(self.atm_name, scene=context.scene)
            sync_material_preview_lights()
            for win in context.window_manager.windows:
                for area in win.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
            self.report({"INFO"}, f"已切换氛围：{label}")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"切换氛围失败：{exc}")
            return {"CANCELLED"}


def draw_asset_helper_box(layout, context) -> None:
    """Render the zero-script asset viewport helper & atmosphere switcher inside T·三渲二 → 着色."""
    scene = context.scene

    if find_readme_text(scene) is not None:
        box_doc = layout.box()
        box_doc.operator(TOON53_OT_open_asset_readme.bl_idname, text="打开内置使用说明文档", icon="HELP")

    sw_ng = bpy.data.node_groups.get(_FALLBACK_NODE_GROUP)
    if sw_ng and _FALLBACK_NODE_NAME in sw_ng.nodes:
        val_fb = sw_ng.nodes[_FALLBACK_NODE_NAME]
        box_fb = layout.box()
        box_fb.label(text="跨场景灯光兼容（0=配套灯，1=兼容普通灯）")
        box_fb.prop(val_fb.outputs[0], "default_value", text="普通默认灯兜底开关", slider=True)

    unlit_ng = bpy.data.node_groups.get(_UNLIT_NODE_GROUP)
    if unlit_ng and _UNLIT_NODE_NAME in unlit_ng.nodes:
        val_un = unlit_ng.nodes[_UNLIT_NODE_NAME]
        box_un = layout.box()
        box_un.label(text="无实灯防黑屏保底（0=实灯三渲二，1=纯底色）")
        box_un.prop(val_un.outputs[0], "default_value", text="无灯底色预览开关", slider=True)

    space = getattr(context, "space_data", None)
    if space and space.type == "VIEW_3D":
        box_vp = layout.box()
        box_vp.label(text="视口材质预览开关（推荐双开）")
        row = box_vp.row(align=True)
        row.prop(space.shading, "use_scene_lights", text="场景灯光", toggle=True)
        row.prop(space.shading, "use_scene_world", text="场景世界", toggle=True)

    atms = load_scene_atmospheres(scene)
    if atms:
        cur_atm = str(scene.get("mygo_atmosphere") or "")
        box_atm = layout.box()
        box_atm.label(text="氛围一键切换（纯 JSON 驱动，零脚本）", icon="LIGHT_SUN")
        keys = list(atms.keys())
        col = box_atm.column(align=True)
        for i in range(0, len(keys), 2):
            row = col.row(align=True)
            for key in keys[i : i + 2]:
                cfg = atms[key]
                short_lbl = _SHORT_LABELS.get(key) or str(cfg.get("short_label") or cfg.get("label") or key)
                op = row.operator(
                    TOON53_OT_apply_asset_atmosphere.bl_idname,
                    text=short_lbl,
                    depress=(key == cur_atm),
                )
                op.atm_name = key


_CLASSES = (
    TOON53_OT_open_asset_readme,
    TOON53_OT_apply_asset_atmosphere,
)


def register():
    global _registered
    if _registered:
        return
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            _classes_registered.append(cls)
        if _on_load_post not in bpy.app.handlers.load_post:
            bpy.app.handlers.load_post.append(_on_load_post)
        if not bpy.app.background:
            bpy.app.timers.register(_sync_lights_timer, first_interval=0.1)
        _registered = True
    except Exception:
        unregister()
        raise


def unregister():
    global _registered, _descriptor
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    try:
        if bpy.app.timers.is_registered(_sync_lights_timer):
            bpy.app.timers.unregister(_sync_lights_timer)
    except Exception:
        pass
    for cls in reversed(_classes_registered):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    _classes_registered.clear()
    _descriptor = None
    _registered = False
