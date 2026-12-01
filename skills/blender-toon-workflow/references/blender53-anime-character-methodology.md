# Blender 5.3 番剧级角色三渲二全链路实战方法论

本手册从完整番剧级二次元角色（现代番剧级二次元角色全四阶段实证：全向面影 → 头发法线与硬边赛璐璐 → 颈身法线平滑与柔边 → 精细调色、连续刘海影、实时眉眼透发、双通道描边与口腔舌影）提炼而来，供制作任意后续动漫角色直接复用，避开重复踩坑。

---

## 一、开工前置体检与官方参考直比体系

1. **先复位默认表情再评估五官线条**：
   - 接手上游绑定工程时，先核查面部形态键与骨架表情面板控制骨（如微笑、笑眼、口型等是否带非零残值或驱动器被静音）；半闭眼或闭嘴微笑会直接造成嘴线断裂、眼白面积误判与眼睑位置失真。
   - **驱动覆盖原则**：带表情面板骨骼驱动的形态键切勿直接写 `shape_keys.key_blocks[name].value`（Depsgraph 求值会被驱动覆写），应直接驱动对应面板控制骨（如 `表情-下巴-开合`、`表情-大笑`）或在明确隔离副本上管理驱动。
2. **保护原 4K 艺术贴图，用独立 `ColorGrade` 节点调色**：
   - 切忌用纯常量 Lit/Shadow 色块覆盖角色原有 4K 腮红、高光点、肩部红晕与细密虹膜贴图；应保持原底图经独立非破坏性 `ColorGrade` 节点组（Hue / Sat / Val / Gamma / Tint）微调色相与明度层级。
3. **工程内视口参考板直比 + 定量色度校准**：
   - 将官方无损公式立绘（定逐部件亮/影色相与描边层级）与番剧剧照（定镜头光色与摄影氛围）直接做成无光照参考平面置入独立集合（如 `ColorRef_Planes`）与专用对比相机，在视口与实渲里 1:1 同框直比；
   - 关键区域（肤色、主发亮/影、颈影、深口腔、舌亮/影、牙齿）用 CIE Lab ΔE 对标采样，正式交付目标 **ΔE ≤ 3.5**。
4. **脱发隔离排查法（`HeadLab`）**：
   - 排查面影、鼻影、颈肩接缝或全身法线异常时，先隐藏前后发网格做大特写扫光（水平 360°、垂直顶底 360°、±45° 斜向大圆），问题根源一眼暴露，验收后再带发复核。

---

## 二、Blender 5.3 逐灯分层质感与三区法线法则

1. **Blender 5.3 `ShaderNodeLightAccumulation` 曝光纪律**：
   - `Diffuse Color = (1, 1, 1, 1)` 时逐灯累积为严格 `1.0×` 线性增益（无 `1/π` 衰减）；`Standard sRGB` 下保持 `lit_key + fill <= 0.97`，避免发丝高光与锁骨过曝泛白。
   - Sun 主光用 `LightInfo.Power` 归一化门控，结合 Light `Attribute` 角色标识彻底解耦 `KEY` / `FILL` / `RIM` / `FaceKey(Role=4)` 职责。
2. **现代番剧角色三区赛璐璐边宽分工**：
   - **头发**：极脆硬边赛璐璐（`Cel width ≈ 0.043`，`-0.015 .. +0.028`），保留干净发束块面与内层腔体深影；
   - **面部**：洁净 2D/3D 球面方向 SDF 影形（不受杂乱物理自阴影干扰）；
   - **躯干与四肢**：适度宽羽化柔边（`Cel width ≈ 0.225`，`-0.070 .. +0.155`）配略脆颌部投射影（`width ≈ 0.16`），兼顾平涂清透感与身体圆润曲线。
3. **头发艺术法线场（非破坏性 GN）**：
   - 严禁把颈根/下巴单点当作整头球心混合法线——会导致前发法线朝上（顶光不入影）且垂落长后发法线朝地（正面/背面大面积死暗、底光倒亮）。
   - 正确做法：在 `ARMATURE` 之后挂非破坏性几何节点（如 `Hair_ArtNormalField`），以绑定头骨的 `Skull_Ref` 为基准输出 `POINT` 属性（艺术法向、宏观法向、内层腔体 AO、相对高度），既保护原网格与 Pencil+ 4 描边，又 100% 通过 `native_surface_witness`；
   - **天使环高光**：采用柱面周向弧度 `k * atan2(sx, sz)` 构造发丝锯齿波并统一前后发高光带高度与宽度，彻底根除纯侧视角白横斑与颞部明暗阶跃缝；边缘光以真实表面法线为主（~72%）+ 紧菲涅耳阈值，防止垂落侧发中段爆白。
4. **颈身与全身法线极简平滑 + 解析头颌椭球影**：
   - 严禁用手写解析柱体或分区水平 `Nz` 代理替代真实人体素体法线（会破坏三维体积并产生假横条）；
   - **最佳通用方案**：在 `ARMATURE` 之后、`SUBSURF` 之前的低模阶段，对真实形变法线做统一拓扑平滑（`Blur Attribute ≈ 64` 轮）并经骨骼权重驱动 `detail_mask` 保留耳/手/脚 3 轮细节，随后由 `SUBSURF` Catmull-Clark 自动高质量插值，既彻底消除腹白线、骨盆蝴蝶斑与颈胸跳阶，又保留 100% 真实动态体积；
   - **头颌投颈阴影**：用骨骼跟随的**径向平滑收束解析头颌椭球影**替代物理 `Shadow Raycast`，根除 3D 鼻尖投肩凸起、正顶光方底边与锁骨碎影。

---

## 三、3D 球面双轴零极点跳变面影 SDF 与三态反转鼻影

1. **双图全覆盖 $S^2$ 球面架构**：
   - 水平 16-bit 2D SDF（精确雕刻斜光颊弧、75° 鼻梁斜切与颧骨亮湾、80°–90° 伦勃朗颊光三角） + 垂直 16-bit RGB SDF（`R = T_top`, `G = T_bot`）；
   - 使用球面极角 `t_3d = acos(clamp(lz, -0.99999, 0.99999)) / pi` 替代水平 `atan2`，彻底消除天顶（`+90°`）与天底（`-90°`）瞬跳；
   - **斜向大圆融合铁律**：`w_top` 与 `w_bot` 保持同量级极点/子午线收束（极点 `54°..78°`，子午线 `0.76..0.96`），且垂直陡峭增益 `(1 + 1.2 * w_v)` 必须**后置**于线性融合 `(w_h*d_h + w_top*d_top + w_bot*d_bot)` 之后，防止 ±45° 斜大圆被底光图劫持。
2. **三态反转独立鼻影面片**：
   - 将鼻尖 8 面屋脊鼻影独立拆出并移出 Pencil+ 4 描边集合（防止面片外缘被描出 0.3px 灰框），外加 `Shrinkwrap(OUTSIDE_SURFACE, 1.0mm)` 防微距穿底；
   - 实时采样同一面部 SDF 鼻心锚点，自动实现「亮面恒定暗影 / 进阴影区自动反转为瓷白鼻高光 / 顶光鼻尖逐像素防冰柱保护」；
   - **防侧面穿帮自动隐藏**：基于头骨动态正交基投影到水平面计算偏航角 `cos_yaw = vz / sqrt(vx² + vz² + 1e-6)`（不可用 3D 锥角 `dot(V, head_fwd)`，否则角色微低头叠加高俯拍 3/4 机位会误隐藏），偏航 `> 52°` 时经几何节点自动隐藏。
3. **鼻线融肤清理**：
   - 排查鼻线死黑时务必检查原面部底图是否在鼻尖 UV 处硬烤了暗灰竖杠；先清理底图暗杠，再用 60%–70% 半透明暖粉棕笔刷绘制单一鼻尖锐边。

---

## 四、连续可控刘海投影与固有阴影无叠加融合法则

1. **前发专属 Shadow Linking 投影隔离**：
   - 在面部/眼部主光（`Role = 4`，经 `COPY_ROTATION` 实时同步场景主光）上配置 Blender 5.3 原生 `Shadow Linking`，`blocker_collection` **仅包含前发对象**；同步关闭上/下睫毛、瞳孔、虎牙、鼻影面片的 `visible_shadow = False`，彻底根除眉毛/睫毛在眼白与脸颊上投出的脏影。
2. **跨眼连续 + 自由控长的刘海投影**：
   - 在 `Face` 与 `EyeCoupled`（眼白、瞳孔、上/下睫毛、眉毛、眼影）着色器中**全部接入**同一套 `Shadow Raycast`（角色 `LightRole=4`），避免刘海投影在眼眶处生硬断裂；
   - 当默认刘海投影偏长压眼时，直接沿头骨前向轴微偏移采样点：`Shadow Raycast.Position = Geometry.Position + Head_Fwd * offset`（典型值 **`8–12mm`**，如 `0.0105m`），在不破坏面部 SDF 仰角的前提下自由缩短刘海影长并保持自然顺畅发梢弧度。
3. **固有阴影无叠加融合铁律（`min` 融合，杜绝黑上加黑）**：
   - 无论是头发手绘固有阴影遮罩、还是舌头程序化固有阴影，严禁在动态阴影之后再做一次乘法叠暗（否则光照阴影落在固有阴影上会产生脏黑二阶斑块）；
   - **标准架构**：在逐灯着色器组（如 `HairSilk_Eval`、`EyeCoupled_Eval`）暴露默认 `0.0` 的 `Fixed Shadow Mask` 接口，内部统一执行 `lit_final = min(lit_dynamic, 1.0 - Fixed Shadow Mask)`，令固有阴影与动态光照/投影无缝融为**同一块纯净阴影色**，并自动随多氛围 `Shadow Tint` 联动。

---

## 五、Blender 5.3 眉眼透发（Eye-Through-Hair）一键工作流

已正式集成进 `Toon Workflow`（`eye_through_53.py` / `eye_through_ui.py` / `blenderctl toon-workflow eye-through`）：

| 模式 | 实现机理 | 适用场景 |
|---|---|---|
| **`SINGLE_VL`（默认推荐，视口实时）** | 前发切 `surface_render_method='BLENDED'`（`use_transparency_overlap=False`, `use_transparent_shadow=False`，排序与 `Shadow Raycast` 0.0000 回归，且跳过 Shader AOV 写入）；特征材质（眉/眼影/上睫毛）注入 `AOV_EyeThru_Color`（直连调色后 `BaseColor`，避开 5.3 `ShaderToRGB(LightAccumulation)` 返黑陷阱）+ 头颅方位角门控 `AOV_EyeThru_Mask`；首位挂载 Blender 5.3 原生 `scene.compositor_effects` 并开启视口合成器 | 日常 Lookdev、动画视口实时预览与绝大多数单层出片镜头（零额外 ViewLayer 渲染开销） |
| **`DUAL_VL`（生产深度隔离）** | 保持前发 `DITHERED`，自动建立受管辅助视图层 `Toon53_EyeThru_Overlay` 排除前发集合，再由同一 5.3 原生合成器效果槽叠合 | 极端发丝穿插深度或需复杂后处理光晕隔离的特写镜头 |

- **UI 快捷入口**：`三渲二工作台 → 面部与影形` 主区点击「一键添加 5.3 眉眼透发」并实时拖动「透发」滑块；高级模式展开「眉眼透发（5.3 实时/双层与双通道描边）」支持扫描材质、勾选目标特征、切换双模式、一键自检与无损还原。
- **公共 CLI 入口**：
  ```powershell
  $ctl = './blenderctl.ps1'
  & $ctl toon-workflow eye-through --params request.json [--output out.blend]
  # operation 支持: detect | inspect | quick-setup | apply | update-opacity | remove
  ```

---

## 六、Pencil+ 4（`toon_viewport_preview`）彩色融合与透发描边铁律

1. **材质彩色透明融合（告别死黑塑料线）**：
   - 清零笔刷纯黑底色，按材质部位拆分独立线组（下睫毛、眼影须各自独立成组；躯干组改为**显式材质选择器**，杜绝与眉/眼影重复叠画或给透明眼部阴影面片套上黑框）；
   - 结合较低融合不透明度（例如下睫毛 `size 0.16 / blend 0.45`，眉毛 `0.23 / 0.52`，眼影 `0.30 / 0.68`，鼻锐边 `0.60 / 0.68`）令描边柔和融入对应材质色域。
   - **原子迁移纪律**：任何新增组、修改边源或笔刷必须通过原生 `group_ui.change` / `wire_ui.apply_migration` 同步更新 `map_amounts_json` 与 `chain_controls_json`，直接手改 JSON 会在渲染期触发 `actual set mismatch`。
2. **`source_routes.py` 两大必避陷阱**：
   - **悬浮开放薄片（如眉毛，`sharp = 0`）严禁启用 `object` 路由**：启用 `object` 会强制 `partition=True` 并用母体网格整体轮廓 `object_parent` 覆盖 `outline`，裁掉约 90% 开放边界仅剩眉尾孤立短杠！必须关闭 `object`，开启 `outline(include_open=True)` + `smooth`。
   - **带显式锐边折线的薄带（如眼影，`sharp > 0`）关闭 `outline` 与 `object`，仅保留 `smooth`**：100% 根除外圈翻折小面产生的多余黑点与双圈杂线。
3. **真双通道透发描边 + 360° 零穿帮遮罩（优于 `draw_hidden_lines_of_targets`）**：
   - 场景开启 `visibility = 'BOTH'`，仅眉/眼影线组开启 `hidden_enabled = True`，其余全部线组锁死 `hidden_enabled = False`；
   - `VISIBLE`（皮肤显露区）与 `HIDDEN`（前发遮挡区）使用独立笔刷参数（`HIDDEN` 更细 ~0.84×、更透明 ~0.68×、更浅柔和樱粉），并在 `line_material_colors` 中将目标双通道材质的 `amount` 设为 **`0.0`** 以保留双通道独立 RGB；
   - 通过原生 `line_functions`（`mask_hidden_lines_of_targets = True`）将**除前发外的全部不透明材质**（后发、面部、躯干、衣料、眼白、瞳孔、睫毛、口腔、牙齿、鼻影）设为隐藏线遮罩——实测背面相机与抬手遮脸 **0.0% 穿帮**。

---

## 七、口腔双区零增槽调色、极坐标舌影与 Blender 5.3 避坑速查

1. **口腔单材质多 UV 岛无损双区调色**：
   - 当深口腔与舌头共用同一材质槽但分占不同 UV 岛（例如深腔 `U ∈ [0.006, 0.080]`、舌头 `U ∈ [0.160, 0.211]`）时，在材质节点树内以 `UV Map → SeparateXYZ.X → MapRange → Mix(RGBA)` 无损分流至独立 `ColorGrade_Cavity`（暖梅褐 `#573943`）与 `ColorGrade_Tongue`（柔和珊瑚粉 `#e59f9c`），**零新增材质槽**且保护全部权重/形态键。
2. **舌头极坐标 UV 新月固有阴影**：
   - 动漫舌头网格通常以舌尖为 UV 圆心 `(u0, v0)`、舌根上拱与嘴角两翼为外圆周展开；构造各向异性距离 `du = max(U - u0, 0) * uw`（`uw < 1` 抹平舌中沟微凹并杜绝下唇误影）、`dv = (V - v0) * vw`（`vw > 1` 令两翼贴嘴角优雅包弧），经 `SMOOTHSTEP MapRange` 乘以舌区掩码接入 `Fixed Shadow Mask`，即可在开颌、大笑虎牙及任意口型下呈现零锯齿的官方同款新月舌影（`#a55c66`），且在侧逆光下与真实光照阴影无叠加融合为同一纯净色。
3. **Blender 5.3 / Toon 1.0.1 高频工程坑速查**：

| 实测陷阱 | 症状 | 正确做法 |
|---|---|---|
| `ShaderNodeShaderToRGB(ShaderNodeLightAccumulation)` | 在 EEVEE 5.3 中恒返回纯黑 `[0,0,0]` | AOV 颜色输出必须直连调色后 `BaseColor` 或 `ColorGrade` 输出 |
| `ShaderNodeMapRange(SMOOTHSTEP)` 反向范围（`From Min > From Max` 或 `To Min > To Max`） | 在 EEVEE 5.3 中静默输出 `0.0` | 严格保证 `From Min < From Max` 且 `To Min < To Max`，反向映射先取负或后接 `1 - x` |
| `ShaderNodeRaycast` `sample_attribute_items` | EEVEE 5.3 中返回 `0.0` | 不依赖该接口在 EEVEE 中做表面属性投影，改用 `Shadow Raycast` / Shader AOV / GN 预处理 |
| 5.3 GN 修改器赋值 `mod[sock_id] = obj` | Object 插槽报 `TypeError` | 改用 `getattr(mod.properties.inputs, sock.identifier).value = obj` |
| GN `Object Info` 引用的空物体设 `hide_viewport = True` | Depsgraph 停止更新其 `matrix_world` | 仅设 `hide_render = True`，保持 `hide_viewport = False` 于启用集合中 |
| `joint_render._line()` 在多 ViewLayer 场景直接调用 | 抛 `Expected the requested RENDER view layer` | 调用前后临时将 `vl.use = (vl == main_vl)` 并在 `finally` 恢复 |
| NumPy `np.stack([a.astype('>u2'), ...])` 写 16-bit PNG | Windows 上静默退回 `<u2` 产生 256 条纹 | 在 `np.stack` **之后**再执行 `.astype('>u2')` 并 `assert dtype == '>u2'` |
| `eye-shadow-overlay`（半透叠底片）高不透明度或 `DITHERED` | 远景与上睫毛粘连成死黑块 | 用 `BLENDED` + 轻度彩色 `Transparent BSDF`（如 `MixFac ≈ 0.08`, `Transparent ≈ (0.65, 0.70, 0.81)`），保留瞳孔清晰度 |
| 头发轮廓光仅用虚拟球面法线 `\|N_macro·V\|` 做菲涅耳门控 | 绕过面颊垂落至胸前的长发片在穿过头骨球心 `Y` 平面时 `N_macro.y` 过零，在正对镜头的发片腹面误触发锯齿状伪轮廓光菱斑（强逆光/夕阳下极明显，易误判为 UV 错乱） | 在 `HairSilk_Eval` 菲涅耳输入端改为 `max(\|N_macro·V\|, Rim_Raw_Normal_Gate × \|N_raw·V\|)`（默认 `0.38`）：凡正对镜头表面（`\|N_raw·V\| ≥ 0.40`）零伪斑，真实轮廓边与头冠大轮廓光 100% 保留，且 360° 视角无关 |
