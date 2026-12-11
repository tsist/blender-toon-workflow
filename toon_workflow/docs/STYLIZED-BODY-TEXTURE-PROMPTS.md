# 爱音画风 · 4K 伪厚涂素体皮肤与甲面生图提示词模板（MYGO / MU）

本模板沉淀自 **千早爱音（Chihaya Anon）纯素模 v6.2** 定稿生产流程（Blender 5.3 + Toon Workflow 1.0.1 + Seedream 5.5 图生图 + H1/F1 蚌壳 UV + 程序化 SpecMask/Roughness）。

对应插件内置结构化预设文件：
`toon_workflow_addon/presets/texture_prompt_templates/mygo_anon_stylized_body_pbr.json`（Schema：`toon-texture-prompt-template.v1`）。

---

## 一、快速复用：在 Blender UI 或 Python 中调用

1. **Blender 侧栏（N-Panel）**：
   - 打开 `T·三渲二 → 着色（SHADING）`（展开高级模式中的「三渲二预设库」）或统一预设库区块；
   - 在 **「贴图生图提示词模板」** 卡片中选择模板库（默认 `[内置] MYGO 爱音画风 · 4K 伪厚涂素体皮肤与甲面生图提示词模板`）与对应分板（如 `05_单侧手部 H1 蚌壳 + 5 枚手指甲`）；
   - 点击 **「复制提示词」** 直接写入系统剪贴板，或点击 **「写入文本编辑器」** 生成可改参数的完整文本块。
2. **Python / AI 同核调用**：
   ```python
   from toon_workflow.toon_workflow_addon import preset_library_53 as pl
   # 列出所有内置与用户自定义生图提示词模板
   pl.list_texture_prompt_templates()
   # 使用默认爱音色板渲染某分板提示词
   text = pl.render_texture_prompt('mygo_anon_stylized_body_pbr', 'single_hand_h1_clamshell')
   # 为新角色一键替换色板（如冷白皮或健康小麦色）
   text_new = pl.render_texture_prompt(
       'mygo_anon_stylized_body_pbr',
       'torso_neck_ears',
       palette_overrides={
           'character_desc': '高端商业 3D 二次元少女角色（新角色名）',
           'skin_base_hex': '#FDF0E6',
           'blush_core_hex': '#E69F96',
       },
   )
   ```

---

## 二、爱音基准色板与可替换占位符

| 占位符 | 爱音定稿色值 | 用途说明 |
|---|---|---|
| `{{character_desc}}` | `高端商业 3D 二次元少女角色（千早爱音 / MYGO 风格参考）` | 角色定位与风格锚点 |
| `{{style_benchmark}}` | `终末地 / 少女前线2 风格低对比绒感 PBR 伪厚涂` | 商业画风品质标尺 |
| `{{canvas_bg_hex}}` | `#E0D9D4` | UV 引导板岛外浅暖灰底纸（严禁改白/改黑，防出血） |
| `{{skin_base_hex}}` | `#FFF2EA` | 奶油瓷杏基准肤色（须与独立头部材质色值对齐） |
| `{{highlight_hex}}` / `{{highlight_bright_hex}}` | `#FFF6ED` / `#FFF9F3` | 锁骨/肩峰/髌骨/肌腱/踝骨暖象牙微亮 |
| `{{blush_light_hex}}` / `{{blush_mid_hex}}` | `#F8CEC6` / `#F5BCB3` | 外圈羽化樱桃蜜桃血色晕 |
| `{{blush_core_hex}}` / `{{blush_deep_hex}}` | `#E7A49C` / `#DF8E89` | 胸部/膝盖/足底/耳甲腔/骨盆中心主血色与收束 |
| `{{cool_shadow_hex}}` | `#F3E8EC` | 锁骨凹/脊椎/大腿外侧/臀侧浅冷紫桃灰体积收形 |
| `{{vein_tint_hex}}` | `#ECEAF2` | 手腕内侧极淡冷青紫静脉韵味 |
| `{{nail_lunula_hex}}` / `{{nail_bed_hex}}` / `{{nail_tip_hex}}` | `#FFF4EE` / `#FACDC4` / `#FFF9F4` | 20 枚甲面月白 → 樱粉甲床 → 半透暖象牙游离缘 |

---

## 三、七大标准分板与 4K 合成流程

1. **`01_前躯干 + 颈部 + 双耳（4岛母版）`**（`torso_neck_ears`，推荐 `1K`）：颈部上缘锁死基准肤色接脸；双胸四层柔和羽化渐层；锁骨与肚脐冷暖平衡。
2. **`02_后背 + 骨盆臀胯（3岛母版）`**（`back_pelvis`，推荐 `1K`）：双肩胛骨提亮、维纳斯腰窝冷暖过渡、臀下微笑线血色晕。
3. **`03_左右镜像双整腿与膝盖（2岛母版）`**（`both_legs_knees`，推荐 `1K`）：髌骨正圆双弧红晕与腘窝过渡，左右严格镜像。
4. **`04_左右镜像双整臂（2岛母版）`**（`both_arms_only`，推荐 `1K`）：三角肌至手腕过渡，手腕底端回归基准肤色接 H1 手部板。
5. **`05_单侧手部 H1 蚌壳 + 5 枚手指甲（7岛 2K 母版）`**（`single_hand_h1_clamshell`，推荐 `2K`）：单侧画完手背连五指背 + 手掌连五指腹 + 5 枚纯净顶面甲，审定后像素镜像到右手。
6. **`06_单侧足部 F1 蚌壳 + 5 枚脚趾甲（7岛 2K 母版）`**（`single_foot_f1_clamshell`，推荐 `2K`）：单侧画完脚面连五趾背 + 脚底连五趾腹 + 5 枚纯净顶面趾甲，前掌/脚跟樱桃珊瑚配足弓瓷白冷暖对照，审定后镜像到右足。
7. **`07_高清局部返修通用模板`**（`surgical_local_repair`，推荐 `1K`）：用于双耳正背面、正面膝盖、骨盆中心等局部特写返修，强制冻结周边基准肤色并用羽化蒙版回贴。

---

## 四、五条不可违背的生产铁律

1. **Flat Unlit 平光固有色**：只画无方向光、无硬投影、无摄影镜面反光的固有色 Albedo；真实光影交给 Blender 5.3 `ShaderNodeLightAccumulation` + Toon 1.0.1 处理。
2. **100% 引导图逐像素锁边**：每张生图必须上传 2048×2048 UV 定位引导图（`#E0D9D4` 底纸 + 6%–10% 低透明法向/AO浮雕），回贴时只取 UV 岛内像素并外扩 16px 边缘防缝。
3. **甲面 Albedo 零死白高光**：20 枚手指/脚趾甲面绝不在底色里硬画白点或斜杠，实时纵向月牙高光由程序化 `SpecMask`（沿各趾真实 3D 解剖前向轴投影）+ `Roughness` 驱动。
4. **单侧 2K 绘手足再镜像**：避免左右双侧同画导致的手指/脚趾不对称和分辨率腰斩。
5. **用户自定义扩展**：个人衍生画风模板可保存至 Blender 用户配置目录 `toon_workflow_presets/texture_prompt_templates/*.json`，不破坏内置 `bundle.json` 校验签名。
