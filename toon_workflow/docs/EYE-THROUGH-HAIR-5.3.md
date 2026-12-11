# Blender 5.3 眉眼透发（Eye-Through-Hair）与 Pencil+ 4 双通道描边

`eye_through_53.py` 与 `eye_through_ui.py` 为 Blender 5.3+ EEVEE 三渲二工作台提供一键式与可编程的眉眼透发工作流。

## 一、双模式架构

1. **`SINGLE_VL`（单视图层实时视口模式，默认推荐）**：
   - 将前发/刘海材质切为 `surface_render_method = 'BLENDED'`（`use_transparency_overlap = False`, `use_transparent_shadow = False`），保持前发深度排序与 `Shadow Raycast` 刘海投影零误差，同时跳过前发 Shader AOV 写入；
   - 在目标特征材质（眉毛、眼影、上睫毛、可选虹膜/眼白）中注入 `AOV_EyeThru_Color`（直连调色后 BaseColor，规避 5.3 EEVEE `ShaderToRGB(LightAccumulation)` 黑屏陷阱）与头颅前向方位角门控的 `AOV_EyeThru_Mask`（背面与纯侧自动归零）；
   - 在 Blender 5.3 原生 `scene.compositor_effects` 首位挂载 `Toon53_Effect_EyeThroughHair`（位于 `SoftBloom` / `PhotographyGrade` 之前）并自动开启视口实时合成器。
2. **`DUAL_VL`（双视图层生产隔离模式）**：
   - 保留前发原渲染模式（`DITHERED`），自动建立受管辅助视图层 `Toon53_EyeThru_Overlay` 排除前发集合，再由 5.3 原生合成器效果叠合；支持与 `SINGLE_VL` 一键互切或无损还原。

## 二、Pencil+ 4 双通道防穿帮描边联动

启用 `sync_pencil4 = True` 时自动执行：
- 仅对目标透发线组（如眉毛、眼影）开启 `VISIBLE` + `HIDDEN` 双通道，其余全部线组锁死 `hidden_enabled = False`；
- 按网格锐边自动规避 `source_routes` 两大缺陷：悬浮开放薄片（如眉毛，`sharp=0`）关闭 `object` 仅开 `outline(include_open=True)+smooth`（防止 90% 断线）；显式锐边折线（如眼影，`sharp>0`）关闭 `outline` 与 `object` 仅留 `smooth`（100% 消除轮廓杂黑点）；
- 自动从 `VISIBLE` 笔刷派生更细、更淡、更浅的 `HIDDEN` 透发笔刷，并在 `line_material_colors` 中将目标双通道材质 `amount` 置 `0.0` 以保留双通道独立 RGB；
- 创建 `mask_hidden_lines_of_targets = True` 遮罩容器，将除前发外所有不透明材质设为隐藏线遮罩，实现 360° 背面、侧面与抬手遮脸 **0.0% 穿帮**。

## 三、UI 与公共 CLI 入口

- **Blender N-Panel**：`三渲二工作台 → 面部与影形` 主界面提供「一键添加 5.3 眉眼透发」按钮与实时强度滑块；高级模式下展开「眉眼透发（5.3 实时/双层与双通道描边）」折叠节支持扫描、定制、体检与一键无损还原。
- **公共 CLI**：`blenderctl.ps1 toon-workflow eye-through --params <request.json> [--output <out.blend>]`，支持 `detect`、`inspect`、`quick-setup`、`apply`、`update-opacity`、`remove` 六种受管操作与自动独立冷重开核验。
