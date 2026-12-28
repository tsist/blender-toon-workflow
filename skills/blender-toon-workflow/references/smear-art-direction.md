# 二维动作拖影与速度线

适用于 Windows x64 上的 Blender 5.3.0（构建 `02f0899d78e3`）和 Toon Workflow 1.5.1。用 `screen-smear` 把线色和可选的二维轮廓拉伸序列接入场景合成栈。保留原动作、原始网格和逐帧求值网格。[旧版骨骼连姿和重描](line-boil.md) 使用不同的控制方式。

## 从镜头分析到交片

先读动画和演出意图，确认机位，再做预计算、试片、选型、整段调整和重开复查。缓存逐帧计算，画风参数作用于整段。不要逐帧补画尾巴、插临时姿势、换模型、加三维尾片或按镜头另写算法。

1. 从镜头表或已保存的工程确认场景、视图层、起止帧、画幅、帧率、实际相机、已有合成和依赖。保留原件，所有新文件都进有写入授权的全新目录。在 Blender 中手调过的镜头先另存副本。批处理读磁盘副本，不会读取未保存的改动。
2. 运行 `inspect` 和 `analyze`。用 `data.observed` 核对保存状态，用 `data.summary` 核对机位、切镜、画幅和 `geometry`。重点检查 `data.roles`、`data.analysis.objects`、`data.analysis.protected` 与 `data.analysis.guard_materials`。省略 `options.camera` 沿用已有选项，显式传 `camera=''` 清除指定机位，跟随当前场景及绑定标记。无切镜标记时，`precompute` 会恢复原相机，`apply` 会将指定相机保存到新副本。一个镜头有指定机位时填准确物体名。`context` 只校验打开时的场景、视图层和保存帧，不能用来换机位。镜头与默认机位不同，先在 `options` 里明确。区间与绑定标记冲突就按实际镜头分段，不能强压相机。
3. 本地看已有原片，或 `preview` 加 `source_only:true` 和 `frames:"ALL"`。认清谁在画面中移动，谁应保持清晰。检查起势、峰值、反向、支撑或握点、接触和落定。有障碍物时看物体进出遮挡的连续几帧。不要把镜头移动一律扣掉。跟拍时先看人物在画面中的实际位移，再分别检查甩动的手脚、掠过的前景与远处背景。
4. 第一次 `apply` 可以自动采集。要比较多种画法，先 `precompute` 一次，以这个副本或它的后续副本为输入。改画风、分区、保护、笔宽和消散只重画，查看 `reused_motion:true` 与 `capture_count:0`。没有切换输入到已带缓存的工程，就无法复用。切换画风时不要加 `refresh`。若切换后意外重新采集，暂停后续同类操作。比较上次 `data.observed.summary.signature` 和本次 `analyze` 的 `data.summary.signature`、`geometry`、`cuts`、`cache`，核对同一版本与机位。禁止手改清单或跳过失效检查。
5. 先选一套符合意图的画风，原速看左原片右效果，再按可见问题只改一个整体因素。需要同片风格对照时，选择笔触构成不同的第二套，在相同输入、画幅、节拍下比较。普通近景优先保手形，强拍优先看弧线和落点，竞速优先保识别标记。原片更清楚就关闭受影响的分区。不得追着像素噪声扫参数。
6. 在已另存的工作副本执行 `preview`，用实际帧率编码成片和同速对照。检查整段连续运动和关键帧原尺寸，核对画风切换不会改变原片。交付推荐视频、同速对照、可编辑 `.blend`、`motion_*` 和 `ink_*` 目录、可复用画风 JSON、重开凭据及限制。保留原件哈希、请求与回执。另行确认安装、发布和外发授权。

## 公共入口和完整示例

将 [blenderctl](https://github.com/tsist/blenderctl) 和 [blender-toon-workflow 1.5.1](https://github.com/tsist/blender-toon-workflow/tree/f4f98b62ba3e208bad2afbfb30652438c5207991) 两个配套仓库并排放置。在 `blenderctl` 根目录打开 PowerShell 7，使用 Python 3.12 或更高版本，把 `BLENDER_PATH` 设为 Blender 可执行文件的完整路径。公开版命令行校验公开构建的插件清单，不能混用同版本号的其他构建。

准备自己的 `shot.blend`，放在当前目录或修改下方的 `$src`。选择一个已保存的短动画，使用本地可编辑场景、有效相机、EEVEE 或 Cycles、单视图正交或透视投影，关闭渲染边界。若原合成含启用的文件输出节点，请先在工作副本中旁路。示例按保存的帧段运行，长镜头先缩短 `$shot` 中的区间，确认磁盘空间与渲染耗时。

### 查看镜头和对象分类

```powershell
$ctl = './blenderctl.ps1'
$env:BLENDERCTL_TOON_1_5_1_BUNDLE = (Resolve-Path ../blender-toon-workflow-1.5.1/toon_workflow -ErrorAction Stop).Path
$env:PYTHONUTF8 = '1'
$opts = @('--blender', $env:BLENDER_PATH, '--edition', 'toon@1.5.1', 'toon-workflow')
& $ctl @opts describe --operation screen-smear
& $ctl @opts describe --operation screen-smear --schema
& $ctl @opts screen-smear --help

$src = (Resolve-Path -LiteralPath ./shot.blend -ErrorAction Stop).Path
$job = Join-Path $PWD ('ink-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $job -ErrorAction Stop | Out-Null
function Invoke-ToonScreenSmear {
    param([string]$Source, [hashtable]$Request, [string]$OutputFile)
    $inputPath = (Get-Item -LiteralPath $Source -ErrorAction Stop).FullName
    $document = @{
        file = $inputPath
        expected_sha256 = (Get-FileHash -LiteralPath $inputPath).Hash.ToLowerInvariant()
        request = $Request
    }
    $json = Join-Path $job ([guid]::NewGuid().ToString('N') + '.json')
    $document | ConvertTo-Json -Depth 24 | Set-Content -LiteralPath $json -Encoding utf8NoBOM
    $params = @('--jobs-dir', "$job\jobs", '--timeout', '5400') + $opts +
              @('screen-smear', '--params', $json)
    if ($OutputFile) { $params += @('--output', $OutputFile) }
    $raw = & $ctl @params
    $exitCode = $LASTEXITCODE
    $reply = $raw | ConvertFrom-Json -Depth 100 -AsHashtable -ErrorAction Stop
    if ($exitCode -ne 0 -or !$reply.ok) { throw ($raw -join [Environment]::NewLine) }
    return $reply
}

$state = Invoke-ToonScreenSmear $src @{operation='inspect'}
$state.data.observed.options
$shot = @{}  # 可填写 start、end、camera。省略时沿用工程或上次应用的值。
$analysis = Invoke-ToonScreenSmear $src @{operation='analyze'; options=$shot}
$analysis.data.summary
$analysis.data.roles
```

检查 `$analysis.data.roles`，确认谁应该带笔。若要限定机位和帧段，可将 `$shot` 设为 `@{start=1; end=12; camera='Camera'}`，物体名和帧号按实际工程替换。手和袖子要同时选入。只在有相应物体时才添加名称映射，例如 `$shot.roles = @{Hand='CHARACTER'; Sleeve='CHARACTER'; Prop='OBJECT'; Floor='SCENE'}`。调整后重新运行分析。请在同一 PowerShell 会话中继续。

### 渲原片、预计算、应用和复查

先看原片，再决定是否用动作作画。未预计算的镜头第一次会实际采集。保留运动副本，后续画风从这个文件或其后续副本出发。

```powershell
$original = Invoke-ToonScreenSmear $src @{operation='preview'; source_only=$true; frames='ALL'; options=$shot}
$original.data.preview.folder
$motion = Invoke-ToonScreenSmear $src @{operation='precompute'; options=$shot} "$job\motion.blend"
$motionFile = $motion.data.candidate.file
$look = Invoke-ToonScreenSmear $motionFile @{operation='apply'; preset='SAKUGA'} "$job\arc.blend"
$film = $look.data.candidate.file
if (!$look.data.reused_motion -or $look.data.capture_count -ne 0) { throw '画风应用意外重采运动，请检查两次分析结果' }
$proof = Invoke-ToonScreenSmear $film @{operation='preview'; frames='ALL'}
$look.data.independent_reopen
$look.data.geometry_verified
$look.data.observed.cache.art
$proof.data.preview.folder
$proof.artifacts.result
```

`inspect`、`analyze`、`preview` 和 `export_preset` 不改工程，省略 `--output`。其余操作必须给出不存在的绝对 `.blend` 路径，父目录需存在。每份 `data.candidate.file` 已由独立进程重开验证后提交，回执在 `artifacts.result`。`apply`、`enable`、`precompute` 还记录原始与逐帧求值网格摘要。不要以退出码或摘要代替看画面。`data.active_frames` 和 `data.observed.cache.art.warped_frames` 可用于定位完全没有笔触或拉伸的情况。只有场景或物体在动时可能有速度线而没有角色拉伸。

### 组合、另存、导入和开关

以下可选步骤从相同运动副本出发，用霓虹场景、漫画角色和赛璐璐物体试另一套画风，演示预设往返。若工程已有同名预设，请换成未使用的名字。

```powershell
$mix = Invoke-ToonScreenSmear $motionFile @{
    operation='apply'; preset='CEL'
    mix=@{SCENE='NEON'; CHARACTER='MANGA'; OBJECT='CEL'}
    patch=@{ALL=@{seed=371}; CHARACTER=@{line=2.0; stop='SHRINK'; duration=1}}
} "$job\mixed.blend"
$edited = $mix.data.candidate.file
$saved = Invoke-ToonScreenSmear $edited @{operation='save_preset'; name='流线'} "$job\library.blend"
$exchange = Join-Path $job '流线.json'
$exported = Invoke-ToonScreenSmear $saved.data.candidate.file @{
    operation='export_preset'; preset='流线'; name='流线'; path=$exchange
}
$imported = Invoke-ToonScreenSmear $motionFile @{operation='import_preset'; path=$exchange; name='流线复用'} "$job\imported.blend"
$reused = Invoke-ToonScreenSmear $imported.data.candidate.file @{operation='apply'; preset='流线复用'} "$job\reused.blend"
$off = Invoke-ToonScreenSmear $edited @{operation='disable'} "$job\off.blend"
$on = Invoke-ToonScreenSmear $off.data.candidate.file @{operation='enable'} "$job\on.blend"
$removed = Invoke-ToonScreenSmear $off.data.candidate.file @{operation='clear'} "$job\without-ink.blend"
```

示例把 JSON 导回同一镜头，比较 `$mix.data.observed.settings` 与 `$reused.data.observed.settings`，并在同样机位复查两版画面。跨镜头使用时，在目标片执行分析与预计算，改用目标片的预计算副本导入 JSON。重新核对机位、对象类别和保护名单，不要沿用来源片的运动数据。

按 `preset → mix → patch.ALL → patch.分区` 的顺序合并。省略 `preset` 延续上一次画风。内置套装和工程中另存的名称都能选。`mix` 里按类使用 `OFF` 只关闭该类。`save_preset` 与 `export_preset` 可带同样的组合字段。保存预设会留下新名称，导入只入列表，不自动应用。预设只含画风。`options.only`、保护清单、机位与帧段需要在目标工程单独核对。`disable` 保留画层，`clear` 移除本效果和缓存引用，保留画风、工程预设及磁盘文件。

### 原速视频

`preview` 的 `frames` 可以是无重复的整数数组或 `"ALL"`。稀疏帧用于定位，整段使用连续的 `ALL`。`source_only:true` 可在未应用画风或关闭效果时只渲原片，也是预览中唯一允许指定 `options` 的模式。应用后可用 `compare:true` 在一次作业中依次渲原片与效果，不能与 `source_only:true` 同用。已关效果或场景合成时需先启用才能渲效果或对照。

以下可选步骤使用 PATH 中带 `libx264` 的 FFmpeg 和 FFprobe，将前面 `$original` 和 `$proof` 的连续 PNG 编成无声审片。适合不透明、偶数宽高、非负起始帧的常规 SDR 镜头。需要透明通道时保留 PNG，音轨另行对齐。左边为原片，右边为 `arc.blend` 的效果。

```powershell
$ff = (Get-Command ffmpeg.exe -CommandType Application -ErrorAction Stop).Source
$probe = (Get-Command ffprobe.exe -CommandType Application -ErrorAction Stop).Source
$info = $proof.data.preview
$rawInfo = $original.data.preview
if ($rawInfo.view_transform -ne $info.view_transform -or $rawInfo.fps -ne $info.fps -or ($rawInfo.frames -join ',') -ne ($info.frames -join ',')) { throw '原片与效果显示变换、帧序或帧率不同' }
$folder = $info.folder
$first = $info.frames[0]
$count = $info.frames.Count
$rate = $info.fps.ToString([Globalization.CultureInfo]::InvariantCulture)
$left = @('-framerate',$rate,'-start_number',"$first",'-i',"$($rawInfo.folder)\source\source_%06d.png")
$right = @('-framerate',$rate,'-start_number',"$first",'-i',"$folder\result\result_%06d.png")
$size = & $probe -v error -select_streams v:0 -show_entries stream=width,height -of json $rawInfo.source[0] | ConvertFrom-Json
if ($LASTEXITCODE -or !$size.streams.Count) { throw '无法核对原片尺寸' }
if ($count -ne $info.frames[-1] - $first + 1) { throw '交片要求连续整段' }
if ($first -lt 0 -or $size.streams[0].width % 2 -or $size.streams[0].height % 2) { throw '请先处理负帧号或奇数画幅' }
& $ff -v error -nostdin -n @right -frames:v $count -vf 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p' -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 -crf 15 -movflags +faststart "$job\film.mp4"
if ($LASTEXITCODE) { throw '成片编码失败' }
& $ff -v error -nostdin -n @left @right -filter_complex 'hstack=inputs=2,scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p' -frames:v $count -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:v libx264 -crf 15 -movflags +faststart "$job\compare.mp4"
if ($LASTEXITCODE) { throw '对照编码失败' }
foreach ($name in 'film','compare') {
    $movie = & $probe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,avg_frame_rate,nb_read_frames -of json "$job\$name.mp4" | ConvertFrom-Json
    if ($LASTEXITCODE -or !$movie.streams.Count) { throw '视频解码检查失败' }
    $track = $movie.streams[0]
    $num, $den = $track.avg_frame_rate.Split('/')
    $views = if ($name -eq 'compare') { 2 } else { 1 }
    if ([int]$track.nb_read_frames -ne $count -or [double]$den -le 0 -or
        [math]::Abs([double]$num / [double]$den - $info.fps) -gt 0.0001 -or
        $track.width -ne $views * $size.streams[0].width -or
        $track.height -ne $size.streams[0].height) { throw "请复查 $name 的时基和画幅" }
    $track
}
```

核对两片帧数均等于 `end-start+1`，帧率与保存工程一致。成片宽度与源片一致，对照宽度为两倍。整帧画幅为奇数时 H.264 4:2:0 需先补齐偶数边，注明补边。原片与效果都采用同一色彩转换。抽查强拍、折返、遮挡复出及尾帧，核对实际支撑点。没有原速播放条件时说明实际看过的范围。

## 从角色表演选画风

先看全画幅原片，再看原速同屏版。找到起势、强拍、反向、接触和落定，在每一处对照前后相邻的画面。以下检查点适用于自己的镜头，无需另找样片。

| 动作 | 要看清的部位 | 需要返修的表现 |
|---|---|---|
| 快速转身 | 从支撑脚看到髋和肩，观察手随身体转到发束后、再从另一侧展开。 | 背后仍透出一只手、前臂跨过脸后还留下旧弧。 |
| 舞蹈甩臂 | 由眼神和胸肩找到发力点。对照甩出、反向与上挑时掌缘、指侧和袖口的节拍。 | 原手完整却挂上一块飘带、拇指根大过手掌、等长钩指、腕袖断开、换向后继续拖旧方向。 |
| 前踢回收 | 从蓄力看到收回。鞋尖和裤脚可以一长一短，支撑脚要留在原来的位置。 | 鞋底碎成一排齿、鞋面分叉、静止脚被扫动、碰地时仍向下伸。 |
| 横移跟拍 | 分开追踪画面中的眼线、躯干和挥动的手。按近远景各找一个固定参照物，观察它在相邻画面中的实际位移，再看起步、减速和停住。 | 镜头与主体同速时给整个人加长尾，近景平移却满屏同密度线，停步后环境仍发笔。 |
| 持物或接触 | 在实际动画里核对握点、触碰点和松开的时机，确认前后遮挡。 | 握柄与手错开、物体没触碰就提前连在一起、放开后拖影仍黏在手上。 |

### 张掌挥击的轮廓

角色在大幅舞蹈挥击中需要夸张行程时，沿着肩、上臂、肘、腕到掌指读一遍原片。肩和上臂给出起点与厚度，肘部交代转折。允许前臂、袖口和掌指在最强的一拍连成有起伏的主形。主弧沿刚走过的路径拉长、收薄，袖口更早收住，指侧只露几道短尖。峰值可短暂合指，五指可以看不清，减速和换向时要看清真实手形。

- 用角色的 `SAKUGA`。中近景轮廓取决于可见指段、共同掌根、窄腕和前后运动。正对相机的全身小手可以从较快、较薄的末端与相接的较慢袖面识别，不用数出五指。启用 `options.only` 时同时列入手所在的实际网格与前臂衣料。小手分支依赖不同物体身份与接缝，不读取骨骼名称。单一网格的裸臂、袖面完全不可见、握拳、严重遮挡、行程短或刹停时可能只沿可见边缘出笔。持物或击点应保住接触。
- 横移跟拍时追两次连续强拍。先看回摆时相邻两帧的掌面、指侧和袖缘是否都沿来路收细，再看双手交叉前后的两条弧是否各自跟手。近手进入保护区时优先保留遮挡。不要因为指缝重叠就只给袖子或环境出笔。
- 全身跟拍可以先试 `preset='SAKUGA'` 和 `patch=@{CHARACTER=@{threshold=22; ramp=44; stretch=0.85; length=1.4; density=0.32; stop='CUT'}}`，再据实际画幅、速度和节奏调整。检查环境时启用 `SCENE` 并让近景与远景都在作用范围内，分别观察地面、前景物体、远窗与主体。仅给角色出笔的样片无法验证环境随动。
- 从前臂沿可见的袖口色带一直读到掌缘。让颜色顺同一条弧越走越薄，袖口先收，掌尖再收。检查下缘有没有暗块、跟掌尖平行的独立飘带或穿过指尖的长线。另一侧行程短时不必画得一样长。
- 小手有足够速度且和较厚的袖口接触时，系统从接缝向袖面取一段连续、可见、可双线性采样的颜色，按当帧形状沿掌的来路铺开。运动方向接近视线、前臂投影在掌后、袖带转到背面、相邻物体遮挡或取样区过薄时会缩短或保留原色。先对照同帧的真实袖口。禁止从另一只手或前一拍补一条不存在的色带。若衣肤交界突然断开，检查是否只选了躯干、漏掉袖子，或使用了较早的画层。
- 上挑时把前臂外缘放到原尺寸，检查紧挨主色带的细刺、袖下分叉与折角。回收时看袖下有没有暗块，双臂展开时看肤色是否落回原袖。新增袖峰需要在原袖之外连到主弧，过薄就收住。
- 遇到掌内横线先在新副本上关闭角色分区的速度线核对。此时仍有粉纹就看指侧色阶、轮廓与真实取色。遇到提前截断，先核对前景和五官保护。抗锯齿边缘覆盖最大的物体可能与中心深度、速度的来源不同，不能据单个物体名判断。不要关闭保护或放宽所有遮挡来换取长度。
- 原速看主形和袖口是否顺着同一次摆动，停帧看拇指根、短尖与衣肤交界。换向恢复真实手形的时机比固定的指峰数量更重要。

### 前踢和急收

出脚至最高点前后，分别沿鞋尖、鞋底拼色、裤脚和支撑点查看。从原鞋底就存在的防滑纹开始，分清细纹与突然冒出的长齿。沿着弧线走，若新色面反复穿过同一条拼色边，会显得鞋底被撕开。鞋尖可保留原有短折返，足弓不应挂一排齿。收回时再看鞋帮纹样和落地时的消散。保留真正的拼色折返、遮挡和第三种材质。取色始终来自该帧的可见原画。

### 选择套装

在同一份运动数据上比较四种画风。各套装可以独立应用于三类对象。根据动作意图决定每一类是否需要出笔。

| 选择 | 什么时候用 | 先查什么 |
|---|---|---|
| `SAKUGA` 动作作画 · 拉形 | 原有间隔太大，想让角色二维轮廓本身交代行程。确认 `CHARACTER.stretch` 非零。 | 比较原片与拉形，关线后仍应有实际轮廓变化。出现额外的完整手掌、等长钩指或截断手腕应退回。 |
| `CEL` 赛璐璐 · 短锋 | 重点是手形、接触、服装细节和方向。短促的原色笔，默认立即停止。 | 慢段冒点先查起画速度。强拍没有重音时看实际屏幕速度和角色分区。 |
| `MANGA` 漫画 · 黑白排线 | 需要强调来向，衬底能容纳高反差的主副线。 | 检查排线有没有抢过眼睛和手。过密先减对应类的 `density`。 |
| `NEON` 竞速 · 霓虹裂光 | 需要明显的长短彩线和短暂碎散。 | 色线可能排得像梳子。按前后景和人物分别查看。片中大色块、构图与表演也影响速度感。 |

当已有原片与效果确实同源，重复换风格只需 `preview` 效果。比较前核对相机、帧号、画幅、色彩转换与原合成。固定原尺寸裁切只供局部诊断，保留整段全画幅视频。对动作作画，一并复查原速、放慢、停帧，明确哪些位置更清楚以及哪些地方仍会误读。技术验证不能替代用户对画风的认可。

## 作用范围和参数

- `SCENE` 场景、`CHARACTER` 角色、`OBJECT` 物体。自动判断查看父级、集合、名称、骨架关系和实际世界空间变化，最终画笔跟随屏幕矢量。动态风景和静止道具可能被误分，检查 `roles`。`options.roles` 接受物体名到这三类或 `OFF` 的映射。`options.only` 非空时只有列入的物体发笔。对象关掉仍能遮住后面的笔。恢复自动推断需要显式给 `roles:{}`、`only:[]`，省略即沿用上次设置。
- `protect_face` 默认开启，匹配眼、眉、嘴等已有物体及材质名称。可在 `protect_objects` 和 `protect_materials` 补充准确名称。它不做图像人脸识别，也无法从同一材质中识别画在贴图里的眼睛。外物拖影经过面部没有专门的避让保证。保护范围按整段设定。
- `threshold` 与 `ramp` 以 540 行、24 fps 等效每帧像素位移计。`curve` 小于 1 会较早增强，大于 1 强调峰值。`strength` 总力度，`length` 最长回溯跨度，以帧计。遇到转向、出画、切镜或反向不一致会截短。靠速度与位置变化出笔，静止的整段可以完全透明。
- `stretch` 为 0–1.6。只有角色分区启用 `SAKUGA` 且 `strength`、`fill` 和 `stretch` 均大于零时，才生成二维拉伸序列。内置作画套装的角色拉伸为 1，旧预设缺此字段按 0 导入。设 0 回到原手形加扫弧。场景和物体的同名笔触始终用扫弧。拉伸区通过 UV 取当前可见表面颜色，不能恢复被挡住的手或自动补出画外动作。要缩小轮廓变化先改角色的 `stretch`，要保原轮廓就关闭该项。
- `brush` 选择笔触组合，`fill` 色面浓度、`width` 笔腹、`sharpness` 收锋、`ink_hold` 压暗本类可见区的叠加笔触（0–1，默认 0），不会撤销 UV 采样位移，`line` 线宽、`density` 密度、`accent` 副笔力度。`ink`、`edge`、`dye` 为三个 0–1 的线性 RGB 值，`tint` 控制色面偏色。`scatter` 改长短变化，固定 `seed` 使乱序跳帧可复现。`fill=0` 只留线，`density=0` 只留色面。
- `stop` 可取 `CUT` 立即消失、`SHRINK` 收缩、`BREAK` 破碎、`FADE` 淡出。后三者的 `duration` 为 1–8 帧，受实际静止和遮挡条件限制。停止后的点状碎纹可以是 `BREAK` 的有意演出。若反向后旧笔仍悬空，先看同镜头 `CUT`，不要用延长旧尾巴遮掩问题。

## 面板、缓存与故障恢复

在已启用 1.5.1 插件的独立环境中打开 **3D 视图 → N 侧栏 → 三渲二 → 描边 → 二维拖影与速度线**。独立于开启视口描边的开关。旧版连姿位于另一个折叠区。不要自行安装、升级日常环境或启用外部脚本。

- **一键套用整套** 会使用选中的套装替换三类设置。要混搭，在每类展开分区预设、力度和跨度，选角色的动作作画后可直接调 **轮廓拉伸**，再按需展开速度响应、笔触与色面、速度线与配色、停止与消散。改好点 **应用分区调整**。**创建与交换预设** 用于另存、恢复、导入导出。**镜头、对象与保护** 可加入目标或当前所选。**预计算与审片** 提供原片和效果 PNG 输出。
- **相机预览** 切到相机渲染视图并启用相机合成。完成预计算和应用后可播放、暂停、拖动时间轴。播放锯齿可能比停稳明显。检查 F12 结果，不能以实时视口帧率承诺终稿。未安装插件时，已保存的原生合成序列仍可随工程渲染。
- 原片没开效果时，如果同一帧停下仍有噪点变化，检查 EEVEE 视口的时间重投影，Python 属性为 `scene.eevee.use_taa_reprojection`。在隔离测试副本临时关闭并记录原值，保持采样数不变，比较暂停稳定后的开关差异，再恢复。用项目实际帧率的试片判断运动节奏。
- 1.5.1 角色拉形画层修订为 19，其余画风为 3。旧版画层在依赖齐全时能原生 F12 回放。用新版插件审片时，若画层已过期，先用 `apply` 刷新。要沿用旧片的动作，先 `analyze`，在新副本应用相同画风，核对旧运动复用和新画层修订号。
- `inspect` 检查磁盘文件完整性，`analyze` 重新求值判断镜头输入变化。`STALE` 表示输入或参数与缓存不同，`INVALID` 表示文件缺失或已变，`EMPTY` 表示尚无此缓存。运动失效时重新采集，只有画层失效时重新出笔。直接 F12 不会自动重算。改变动作、相机、帧段、画幅、材质或遮挡后重新 `apply`。预计算使旧画层过期时须再应用。
- 渲染集合可见性、修改器渲染开关、常见灯光参数、图像序列偏移与使用帧内容都参与检查。还会核对已开启景深时的焦距设置、对焦目标与光圈，并检查文字、普通曲线等求值表面。部分细分网格在重开后会因近重合 UV 的浮点尾差误报过期。插件在隔离数据库里复核符合条件的细分链，保留对原始 UV、颜色和实际几何的检查。这个处理只用于判断缓存。出现意外重采时不要全局放宽 UV 检查。旧镜头升级时可能需要补采一次。复杂节点、未追踪的渲染专用设置、程序化实例、模拟或动态外链发生变化时，先核实真实素材，必要时用 `refresh:true`。
- 采集读取 EEVEE 或 Cycles 的 Combined、Vector、Depth、CryptoObject 和 CryptoMaterial。适用于本地已保存的单视图正交或透视镜头。多视图、渲染边界和全景机位不支持，即使已有缓存也应在分析前核对输出。透明层、实例、程序变拓扑、近景强遮挡及缺失速度通道要单独复核。相机标记切换会截断历史，同一相机瞬间跳切建议按镜头分段。预览绕过视频序列编辑器，审片前核对场景实际 F12 输出流。保留原始合成，遇到启用的独立文件输出先在副本处理，不能向旧路径写文件。
- `.blend` 旁有运动和画层目录，画层有区间外保护帧。采用拉形时同目录还包含 `warp_*.exr`，使用非颜色、通道打包和双线性采样。不要让图像编辑器把它按彩色图片重存。旧画层失效但运动仍有效时，按原画风在新副本重新 `apply`，不要强制重算运动。跨目录另存可沿用先前目录的缓存，不自动复制。交付前按 `data.observed.cache` 核实际路径及其他外链。要独立搬走，优先在交付目录对原始镜头初次预计算，然后在同目录出各画风。连同全部依赖复制后再 `inspect`、`analyze`、`preview`，明确无法独立搬移的链接。
- 只完成预计算时，Blender 文本编辑器可见一份名为“二维运动清单”的 JSON 引用。保留原生另存时的相对路径重映射，勿改写外部清单。应用画风后改由图像序列定位。没有这种引用的早期预计算稿可先用公共 `precompute` 另存，确认 `capture_count:0` 后再移动。检查外链时把已追加资产留下的历史来源与运行时依赖分开。可用“文件 → 外部数据 → 报告缺失文件”、实际库与图像路径、独立重开和抽帧渲染交叉核对。

可查阅[请求与保存逻辑](https://github.com/tsist/blender-toon-workflow/blob/main/toon_workflow/toon_workflow_cli_v1/screen_smear_command.py)、[画风参数](https://github.com/tsist/blender-toon-workflow/blob/main/toon_workflow/toon_workflow_addon/motion_style.py)和[镜头与缓存处理](https://github.com/tsist/blender-toon-workflow/blob/main/toon_workflow/toon_workflow_addon/motion_service.py)。
