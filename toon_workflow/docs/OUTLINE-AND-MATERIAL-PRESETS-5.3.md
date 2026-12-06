# 三渲二统一预设库（材质预设 & MYGO / MU 描边预设）

`preset_library_53.py` 与 `preset_library_ui.py` 为 Blender 5.3+ 三渲二工作台提供**材质预设与描边预设的统一存储、检索、自动角色套用与自定义保存**机制。

## 一、统一存储结构

1. **插件内置预设（随 `bundle.json` SHA-256 校验分发，只读防篡改）**：
   - 材质预设：`toon_workflow_addon/presets/material_presets/`（`toon-template-library-v1` 格式，如 `cel3_mygo_standard.json`）
   - 描边预设：`toon_workflow_addon/presets/outline_presets/`（`toon-outline-preset.v1` 格式）：
     - `mygo_mu_1080p_standard.json`：**MYGO / MU 标准 1080p 7 角色描边预设（v13.1 定稿）**，统一 `RELATIVE` + `coverage_extent_factor=1.0` + `pixel_box.v1`，带 `1.6m–9.0m` 有界距离防挤占/防消失曲线、360° 眉眼透发防穿帮遮罩、`07_Cloth_Acc` 独立 `smooth(衣缝控制, missing='one')` 软衣袖笼控制与材质底色自动派生线色。
     - `mygo_mu_1080p_fast_batch.json`：**MYGO / MU 高速批渲 1080p 7 角色描边预设**，继承标准 7 角色宽度与颜色，关闭距离衰减（避免远景 CPU 4px 边细分），全身/远景批渲提速约 2.5 倍。
2. **用户自定义预设（可写，不破坏安装包签名）**：
   - 保存至 Blender 用户配置目录 `toon_workflow_presets/{material_presets, outline_presets}/`，插件升级后依然保留，并在 UI 下拉框中以 `[自定义]` 标签与 `[内置]` 预设统一展示。

## 二、UI 与公共 CLI 入口

- **Blender N-Panel**：
  - `T·三渲二 → 着色（SHADING）`：内置「三渲二预设库 · 材质与描边统一管理」卡片，支持材质预设套用、联动套用描边预设；高级模式展开「三渲二预设库（材质与描边统一管理）」可导出/保存自定义预设。
  - `T·三渲二 → 描边（LINES）`：内置「三渲二预设库 · 角色描边预设（MYGO / MU）」卡片，支持一键扫描 7 类语义部件、切换距离策略（防挤占/防消失曲线 vs 高速纯相对）、景别倍率（1.00 / 1.08 / 0.88 / 0.75 竖屏补偿）与线色模式（按角色材质底色自动派生 vs 锁定预设色板）。
- **公共 CLI**：
  - `blenderctl.ps1 toon-workflow outline-preset --params <request.json> [--output <out.blend>]`
  - 支持 `list`、`detect`、`inspect`、`apply`、`save` 五种受管操作；写入操作自动独立冷重开体检。
