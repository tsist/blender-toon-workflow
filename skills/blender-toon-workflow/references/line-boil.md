# 手绘重描与旧版骨骼连姿

适用于 Windows x64 上的 Blender 5.3.0 和三渲二工作台 1.5.1。旧工程默认关闭手绘重描。先另存工作副本。这个版本与旧版共用扩展标识，试用时用独立的 Blender 用户配置。

## 先看线条

1. 在三渲二工作台的**描边**页打开**开启视口描边**，再展开**手绘重描**。在预设模式点**一键套用重描分区**。基础模式直接启用，默认按 45% 轻描，手动保护五官。
2. 固定角色、光照和镜头，按画面原尺寸看发梢、衣领和嘴角。默认第 1–3 帧共用一张笔形，第 4 帧换下一张。角色和遮挡仍逐帧更新。转动视角时先显示快速轮廓，停稳后检查完整效果。
3. 若线条像毛刺，先增大**波长**，再降低**弧度**。只看位置变化时将**笔压变化**设为 0。只看线宽时将弧度设为 0。两项分别以 1080p 下 0.8 像素和 10% 为起点，默认波长为 52 像素。
4. **帧间隔**可设 1–250。默认拍三，24 帧/秒时每秒 8 张。默认不断更新，可选择三至五张循环。种子和线组决定笔形，切镜用**从当前帧重新起拍**。不要为了停笔冻结相机、骨架或整张线层。
5. **添加停笔区间**包含首尾帧。从第 1 帧起拍，拍三，指定第 5–10 帧停笔，则第 4–10 帧沿用第二张，第 11 帧开始画第三张。要淡出重描，在**强度**上插关键帧并降到 0。关闭开关会恢复旧的绘线方式。**恢复手绘重描默认设置**还会移除重描的关键帧和局部控制。

## 分区与遮罩

| 画面区域 | 预设起点 | 检查方法 |
| --- | --- | --- |
| 衣褶、发束 | 100% | 看线条长弧和末端能否自然换笔 |
| 脸部外沿、手 | 35% | 转头或举手时检查轮廓是否稳定 |
| 身体、配饰 | 55% | 检查复杂接点。已有衣物与配饰合组按该组设置 |
| 眉睫、眼鼻口、透发线 | 0 | 眨眼、张嘴和发丝遮挡时，应保持当前表演 |
| 交线、拖影 | 另乘 35% | 交线考虑两侧保护，拖影继承源物体及材质 |

- 自动分区按预设、名称和线型识别。未知或混合部位先保留保护。添加线组、物体或材质控制时，0 表示保护，1 表示全量。明确设置的材质优先于物体，其次按线组处理。手动指定可覆盖原有自动保护。
- 选择已有的**顶点颜色遮罩**和 R、G、B 或 A 通道。按线性值 0–1 缩放，支持顶点和面角，冲突处取较小值。缺少指定颜色层的物体会被保护。不要改写模型已有颜色数据。
- 插件优先使用原始网格对应。拓扑变化时尝试已有 UV，难以稳定对应时局部减弱。检查细分前后与 UV 接缝，尤其注意短线和大幅转身。
- 需要在二维合成中沿运动拉开轮廓时，参阅[二维动作拖影与速度线](smear-art-direction.md)。需要旧版连姿时，在姿态模式选手或脚，用**旧版连姿 · 几何拖影 → 用所选骨骼**指定来源。核对网格、相机及帧段，选择轻快双姿、弧线三姿或舒展长弧，点**分析并预览**。先检查主姿势，再调拖影倍率。倍率为 0 只关闭拖影上的重描。

## 用公共命令行保存工作副本

两个 GitHub 仓库并排放置，在 [blenderctl](https://github.com/tsist/blenderctl) 根目录打开 PowerShell 7。使用 Python 3.12 以上版本，把环境变量 `BLENDER_PATH` 设为 Blender 可执行文件的完整路径。这里使用公开仓库构建的插件清单，请勿混用相同版本号的其他构建。

```powershell
$env:BLENDERCTL_TOON_1_5_1_BUNDLE = (Resolve-Path ../blender-toon-workflow-1.5.1/toon_workflow -ErrorAction Stop).Path
$env:PYTHONUTF8 = '1'
$ctl = './blenderctl.ps1'
$opts = @('--blender', $env:BLENDER_PATH, '--edition', 'toon@1.5.1', 'toon-workflow')
& $ctl @opts describe
& $ctl @opts describe --operation line-boil --schema
```

续跑 1.3.0 旧作业时，改用[原版仓库快照](https://github.com/tsist/blender-toon-workflow/tree/a0efa0a62e56e9e1797dc8fff92bf81bcfa074bf)，将 `BLENDERCTL_TOON_1_3_0_BUNDLE` 指向该版本的 `toon_workflow` 目录，并选用 `--edition toon@1.3.0`。

下面假设当前目录有可读的 `shot.blend`，场景和视图层名为 `Scene`、`ViewLayer`，保存帧为 1。运行前请按实际文件修改。每次创建单独的目录用于保存参数和副本。写操作会验证输入校验值，拒绝覆盖，并另起 Blender 重开检查。

```powershell
$src = (Resolve-Path ./shot.blend).Path
$dir = (New-Item -ItemType Directory -Path (Join-Path $PWD ([guid]::NewGuid().ToString('N')))).FullName
$copy = Join-Path $dir 'shot-redrawn.blend'
$doc = @{
  file = $src
  expected_sha256 = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant()
  context = @{ scene = 'Scene'; view_layer = 'ViewLayer'; frame = 1 }
  request = @{ operation = 'update'; patch = @{ enabled = $true; auto_preset = $true; cadence = 3; pressure = 0.10 } }
}
$doc | ConvertTo-Json -Depth 8 | Set-Content "$dir/edit.json" -Encoding utf8NoBOM
& $ctl @opts line-boil --params "$dir/edit.json" --output $copy
if ($LASTEXITCODE) { throw '重描副本保存失败' }
$doc.file = $copy
$doc.expected_sha256 = (Get-FileHash -LiteralPath $copy -Algorithm SHA256).Hash.ToLowerInvariant()
$doc.request = @{ operation = 'inspect' }
$doc | ConvertTo-Json -Depth 8 | Set-Content "$dir/read.json" -Encoding utf8NoBOM
& $ctl @opts line-boil --params "$dir/read.json"
```

替换请求中的 `request`，每次编辑都以最新副本和对应的校验值作为输入，另选尚不存在的输出路径。

| 操作 | request |
| --- | --- |
| 在已有预设模式套用分区 | `{"operation":"apply_preset"}` |
| 只调整弧度和笔压 | `{"operation":"update","patch":{"amplitude":0.8,"pressure":0.1}}` |
| 停笔 | `{"operation":"hold","start":5,"end":10}` |
| 重新起拍 | `{"operation":"restart","frame":49}` |
| 给强度插关键帧 | `{"operation":"key","frame":25,"value":0}` |

移除时用 `unhold`、`unrestart` 或 `remove_key` 并保留区间或帧号。更新 `groups`、`objects` 或 `materials` 会替换该项完整的名称与倍率映射。使用 `inspect` 先读回原值。[面板参数与校验逻辑](https://github.com/tsist/blender-toon-workflow/blob/main/toon_workflow/toon_workflow_addon/line_boil.py)

## 交付检查

- 对同一静止姿势依次算第 1、2、4、1 帧。第一、二帧及重算的第一帧应一致，第四帧发梢有变化。使用无损线层检查，避免编码误差干扰。
- 再用转头、变焦和前景遮嘴的连续帧检查。停笔时口形与遮挡应继续变化。分别验停稳视口、播放预缓存、独立线稿和联合成图。相同笔形不保证材质墨色、眼区处理和抗锯齿参数不同的输出逐像素一致。
- 在第二个模型复查未知分组和遮罩。记录实际手动调整的区域、宿主、版本及帧号。保留原工程。
