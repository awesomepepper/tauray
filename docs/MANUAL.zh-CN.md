---
title: Tauray 2.0 用户手册
author: Julius Ikkala
geometry: margin=2.4cm
numbersections: true
documentclass: report
papersize: a4
links-as-notes: true
toc: true
dpi: 96
wrap: auto
tables-hrules: true
output:
  pdf_document:
    md_extensions: +implicit_figures+grid_tables
---

# 简介 {#introduction}

![Tauray 的标志。](images/tauray_logo.png){width=50%}

**Tauray 2.0** 是坦佩雷大学开发的 GPU 加速渲染软件，重点关注速度和可扩展性。
Tauray 既可用于生成数据集，也可用于开发实时渲染算法。它主要作为命令行程序
使用，因此便于编写脚本，也便于通过 SSH 远程使用。

本文档是面向最终用户的手册；它不说明如何为 Tauray 开发新功能。关于如何处理
Tauray 源码，请参见 [`DEVELOPERS.md`](DEVELOPERS.md)。

本文档未必始终完全保持最新。所有可用选项的最新信息可以通过 `tauray --help`
获取。这些信息以一种开发者在添加新选项或修改旧选项时不容易漏更新的方式
汇总而来。

无论如何，你应该先[安装 Tauray](#installing-tauray)并[准备场景](#scene-setup)。
然后，应通过[交互模式](#interactive-rendering)或一次性的[离线渲染](#offline-rendering)
检查场景是否正常工作。之后，再[阅读 Tauray 的配置方式](#configuration)，并根据
需求[选择选项](#options)，最终渲染结果。

# 安装 Tauray {#installing-tauray}

推荐在运行 Ubuntu 22.04 LTS、带有一个或多个 Nvidia RTX GPU 的 PC 上运行 Tauray。

## 构建 Tauray {#building-tauray}

Tauray 有一些依赖项，请先安装：

```bash
sudo apt install libvulkan-dev vulkan-validationlayers vulkan-tools imagemagick libnng-dev \
    libcbor-dev libczmq-dev libglm-dev libsdl2-dev
```

然后即可构建 Tauray。

```bash
cmake -S . -B build
cmake --build build
```

你可以从 `build/tauray` 使用 Tauray（请确保像这样运行；如果在 build 目录中执行
`./tauray`，它会找不到内部的 `data` 文件夹），也可以用下面的命令安装到系统范围：

```bash
sudo cmake --install build
```

本手册后续内容假定已经完成系统范围安装。

# 场景设置 {#scene-setup}

*如果你想跳过这一部分，可以直接使用随附的测试模型 `test/test.glb`*，替代示例
命令中的 `example.glb`。

Tauray 只支持 glTF 2.0 文件作为输入。它们必须采用 `.glb` 二进制格式。这些文件
可以包含几乎所有所需内容，例如几何、相机、灯光，甚至动画。

glTF 2.0 中缺少一些功能。为了绕过这些限制，Tauray 附带了一个 Blender 插件。
使用这个插件不是强制要求，但推荐使用，因为没有它时某些场景功能无法正常工作。
下面会介绍如何安装该插件、如何在 Blender 中创作场景，以及如何为 Tauray 导出。

## Blender 设置 {#blender-setup}

虽然不是唯一选择，[Blender](https://www.blender.org/) 是一个很好的开源 3D 创作工具，
我们推荐用它为 Tauray 准备场景。如果你还没有安装，请先安装最新版本。

接下来安装 Tauray 插件。首先进入 Tauray 文件夹，找到 `blender` 文件夹。将其中的
`tr_gltf_extension` 文件夹打包成 .zip 文件（除非它已经存在）。

现在可以打开 Blender。进入首选项，打开 “Add-ons” 区域。

![在 “Edit” 下拉菜单中选择 “Preferences”。](images/blender_preferences.png)

然后点击 “Install” 按钮。

![点击 Add-ons 区域中的 “Install...” 按钮。](images/blender_addon_install.png)

在打开的文件对话框中，进入 Tauray 文件夹。进入 `blender` 目录并找到刚创建的
.zip 文件。然后点击 `Install Add-on` 按钮。

![在文件对话框中点击 Install 按钮。](images/blender_addon_install2.png)

根据 Blender 版本以及是否已经安装过该插件，它可能会自动显示在 Add-ons 区域。
如果没有，请搜索 “tauray”。无论如何，请勾选名称旁边的复选框，启用
“Tauray glTF extension”。

![启用 Tauray 插件。](images/blender_enable_addon.png)

插件只需要安装并启用一次，Blender 会在不同项目之间记住它。现在可以关闭首选项
窗口并开始处理场景。

## 场景准备 {#scene-preparation}

这里并不适合写完整的 Blender 建模教程。如果你需要自己制作模型，可以使用任何
教程，但请只使用 “Principled BSDF” 材质。另外，请确保场景中有光源，否则你什么
也看不到。设置相机也很重要，否则可能只会得到一个位置很糟糕的默认相机。

你可以从 [Poly Haven](https://polyhaven.com/models)、
[一些 Sketchfab 合集](https://sketchfab.com/nebulousflynn/collections/cc0)，以及
[丹麦博物馆扫描件](https://www.myminifactory.com/users/SMK%20-%20Statens%20Museum%20for%20Kunst)
找到具有良好自由许可的高质量现成模型。可以把其中一些导入 Blender，移动位置，
添加相机和灯光，然后导出。

随意复用网上找到的 `.blend` 格式模型通常会有问题，因为它们往往使用复杂的
Blender 专用材质节点和功能；最好改为导入通用格式的模型。

Tauray 支持刚体动画和骨骼动画。不支持 morph target，因此依赖这类功能的场景
无法正常工作。你还应该确保所有网格都已三角化，尤其是在使用法线贴图时。

## 从 Blender 导出 {#exporting-from-blender}

设计好合适的场景后，就可以从 Blender 导出了。从 File 下拉菜单中选择
Export > glTF 2.0。

![找到正确的导出格式。](images/blender_export_menu.png)

现在，按下图所示的设置导出模型。如果场景使用法线贴图，必须启用 tangents 导出
（无论如何它们也不会带来坏处），并启用 cameras 和 punctual lights。此外，目前
lighting mode 必须是 “Unitless”。

![必须启用 cameras、punctual lights 和 tangents 的导出。](images/blender_export_settings.png)

现在可以点击 “Export glTF 2.0” 按钮。就本手册的范围而言，Blender 部分到此结束。

# 交互式渲染 {#interactive-rendering}

交互模式允许你在场景中实时飞行浏览。它是 Tauray 的默认模式，因此无需设置任何
额外参数即可使用。

```bash
tauray /path/to/example.glb
```

![Tauray 以交互模式运行。](images/tauray_interactive.png)

Tauray 没有加载界面，因此大型场景在加载完成前会只显示黑屏。

你可以使用典型 FPS 控制方式四处飞行。因此，Tauray 运行时也会捕获鼠标光标。
控制方式总结如下。

Table: Tauray 交互模式控制方式。

| 控制          | 功能               |
|:--------------|--------------------|
| Escape        | 关闭程序           |
| W             | 向前飞行           |
| S             | 向后飞行           |
| A             | 向左飞行           |
| D             | 向右飞行           |
| Left shift    | 下降               |
| Space         | 上升               |
| Mouse move    | 转动相机           |
| Scroll up     | 提高飞行速度       |
| Scroll down   | 降低飞行速度       |
| Page up       | 切换到下一个相机   |
| Page down     | 切换到上一个相机   |
| 0             | 将相机重置到原点   |
| F1            | 从窗口释放光标     |
| F5            | 重新加载所有 shader |
| T             | 打印计时信息       |
| Return        | 暂停所有动画       |

现在可以开始尝试不同选项。它们在[选项](#options)章节中说明。某些（但非常少）
选项只适用于交互模式，主要与窗口相关。

# 离线渲染 {#offline-rendering}

离线渲染指的是你不想进行交互式会话，而是希望让计算机长时间渲染高质量图像，
耗时可能从几秒到几天不等。例如，当你想生成数据集时，就会使用这种方式。

离线渲染可以通过 headless 模式完成。该模式不会打开窗口，甚至不要求存在桌面
会话，非常适合在服务器上运行。

下面的命令会渲染与交互模式中相同的示例图像，但输出为静态图像。

```bash
tauray /path/to/example.glb --filetype=png --headless=output
```

现在可以开始尝试不同选项。它们在[选项](#options)章节中说明。某些（但非常少）
选项只适用于 headless 模式，主要与输出格式和动画相关。

# 配置 {#configuration}

Tauray 可以通过三种方式配置：命令行参数、配置文件和命令行界面。

你在本文档前面已经见过命令行参数：`--filetype=png` 就是其中之一。通常，大多数
命令行参数以 `--` 开头，并使用等号指定值，中间没有空格。另外还有短 flag，例如
`-f` 会启用全屏模式。

配置文件可以使用所有相同参数，但语法略有不同。前导短横线会被省略，等号是可选
的，也允许空白字符。配置文件中没有短 flag，因此需要使用长名称（例如使用
`fullscreen` 而不是 `f`）。示例配置文件如下：

```bash
# 假设这个文件名为 my_config.cfg
# 这是一条注释！
film blackman-harris
force-double-sided on
max-ray-depth 5
accumulation on
renderer path-tracer
sampler sobol-z3
samples-per-pixel 1
regularization 0.2

# 配置文件也允许像这样加载其他配置文件，但请避免创建循环。
config base_config.cfg
```

如果把这个文件保存为 `my_config.cfg`，可以在 Tauray 中使用
`--config=my_config.cfg` 参数加载它。

最后是命令行界面（CLI）。它只在交互模式中可用。你可以按 F1 释放 Tauray 窗口
控制，然后 Alt-Tab 切换到启动 Tauray 的控制台/终端。在那里，可以用与配置文件
相同的语法输入命令，而这些命令会在程序运行时生效。

CLI 可用于实验选项，而不必不断重启 Tauray。CLI 还有一些其他地方没有的额外功能：
可以用 `help command-name` 命令获取某个具体命令的帮助，用 `quit` 关闭程序，用
`dump` 打印当前配置。

少数参数无法在程序运行时修改；通常这些参数与窗口或场景加载方式相关。比如，不能
在不重启 Tauray 的情况下切换到 headless 模式、重新选择参与的 GPU、修改显示类型等。

# 选项 {#options}

Tauray 有__很多__选项，大多数内容都可以自定义。这里汇总了最重要的选项，并在
适用时给出示例图像。请记住，最新信息始终可以通过 `tauray --help` 获取。

通常，选项会通过列出可能值的方式来说明。例如，
`--some-algorithm-selection=<algo-a|algo-b|algo-c>` 表示
`--some-algorithm-selection=algo-b` 会从列出的三个选项中选择 `algo-b`。
布尔 flag（`--some-boolean-flag=<on|off>`）还有一种简写形式：可以直接使用
`--some-boolean-flag` 将值设为 `on`。

虽然这里都用命令行参数语法（带 `--` 等）来说明，但这些选项也可以在配置文件中
使用。只需要去掉 `--`，并把等号替换为空格。

## 预设 {#presets}

`--preset=<preset-name>` 加载指定预设。
“Presets” 是随 Tauray 分发的配置文件（位于
`data/presets/preset-name.cfg`），可以用简写名称加载。

+-------------------------------+----------------------------------------------------------------------------------------+
| 预设                          | 图像                                                                                   |
+:=============================:+:======================================================================================:+
| `accumulation`：交互式        | ![](images/preset_accumulation.png)                                                    |
| renderer，会在不移动时逐渐    |                                                                                        |
| 降低噪声。                    |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `ddish-gi`：使用快速全局      | ![](images/preset_ddish-gi.png)                                                        |
| 光照近似的交互式渲染。        |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `denoised`：生成去噪图像的    | ![](images/preset_denoised.png)                                                        |
| 交互式 renderer。             |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `direct`：计算直接光参考的    | ![](images/preset_direct.png)                                                          |
| 交互式 renderer。             |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `quality`：较快生成高质量     | ![](images/preset_quality.png)                                                         |
| 图像的离线 renderer。         |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `reference`：避免有偏图像的   | ![](images/preset_reference.png)                                                       |
| 参考 renderer。               |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `restir-hybrid`：位于         | ![](images/preset_restir_hybrid.png)                                                   |
| ddish-gi 和 restir 之间的     |                                                                                        |
| 混合 renderer。               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `ssc`：用于时间稳定实时渲染的 |                                                                                        |
| Stable Sample Caching 默认    |                                                                                        |
| 配置。                        |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `ssc-restir`：实验性的        |                                                                                        |
| SSC-ReSTIR PT V1 默认配置。   |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+

预设偶尔会发生小幅变化，因此不要依赖某个非常具体的行为（`reference` 预设除外）。

## 全屏 {#fullscreen}

`-f` 或 `--fullscreen=<on|off>` 启用全屏模式。
它会让交互式 Tauray 会话以原生分辨率全屏运行。默认情况下，Tauray 以窗口模式运行。

## 输出分辨率 {#output-resolution}

`-h=<integer>` 和 `--height=<integer>` 设置输出高度，
`-w=<integer>` 和 `--width=<integer>` 设置输出宽度。
默认输出大小为 1280x720。在交互模式中，输出大小是窗口大小；在离线渲染中，输出
大小是图像文件大小。

## 回放模式 {#replay-mode}

`-r` 或 `--replay=<on|off>` 启用回放模式。这意味着即使在交互模式中，用户也不能
控制相机；相机会跟随动画（如果存在）。headless 渲染模式也会强制启用该选项。

## 静默 {#silent}

`--silent` 禁用除错误和计时数据（如果请求了计时数据）之外的所有打印。

## 计时 {#timing}

`-t` 或 `--timing=<on|off>` 会让 Tauray 在每一帧打印计时信息。如果你正在测试
Tauray 性能，请只在交互模式中使用它。如果无论如何都需要使用 headless 模式，请
确保输出 `filetype` 为 `none`，否则 benchmark 最终可能只是在测量磁盘速度。

默认情况下，Tauray 使用自己的计时格式，如下所示：

```
FRAME 617:
	DEVICE 0:
		[skinning] 0.001856 ms
		[scene update] 0.051872 ms
		[light BLAS update] 0.026624 ms
		[path tracing (1 viewports)] 1.55018 ms
		[distribution frame from host] 0.283552 ms
		[stitch (1 viewports)] 0.047136 ms
		[tonemap (1 viewports)] 0.032608 ms
	DEVICE 1:
		[skinning] 0.001568 ms
		[scene update] 0.050688 ms
		[light BLAS update] 0.02576 ms
		[path tracing (1 viewports)] 1.1321 ms
		[distribution frame to host] 1.26109 ms
	HOST: 3.64286 ms
```

此外，可以用 `--trace=trace-event-format` 将计时输出格式改为 “Trace Event Format”。
该输出可以在 Chrome 的 `about://tracing` 中查看。配合
`--timing-output=<filename>` 使用时尤其有用，因为它会把输出转发到另一个文件。

每个设备上每个渲染 stage 的帧索引（第一帧是 `FRAME 0`）和计时都会输出。`HOST`
计时表示 CPU 侧测得的整体帧时间：做 benchmark 时应使用它，并排除最前和最后几
个会让 in-flight 帧启动和收尾的值。

Tauray 运行时也可以按 `T` 键，只打印单帧的相同计时信息。

## 垂直同步 {#vertical-synchronization}

`-s` 或 `--vsync=<on|off>` 可用于启用垂直同步。这只在交互模式中有意义，用于
消除运动中出现的画面撕裂伪影：

| ![tearing](images/vsync_off.png){width=50%}  | ![tear-free](images/vsync_on.png){width=50%} |
|:--------------------------------------------:|:--------------------------------------------:|
| `--vsync=off` 时出现撕裂。                  | `--vsync=on` 时无撕裂。                      |

这些伪影不是 Tauray 特有问题，而是任何不做垂直同步的程序都可能出现。原因是显示器
刷新时图像只被部分更新。

*重要！* 不要在启用垂直同步时对 Tauray 做 benchmark！它会有意限制帧率。

## 帧率限制 {#throttle}

`--throttle=<framerate>`

可用于强制 Tauray 的帧率低于指定速率，适用于交互模式。这对调试高帧率下难以观察
的问题很有用，也能在笔记本电脑上运行时节省电量。

## 验证 {#validation}

`--validation=<on|off>` 设置是否启用 Vulkan validation layers。它们适合调试和
报告问题，但不适合 benchmark。出于性能考虑，大多数预设会显式禁用 validation。

## 进度条 {#progress-bar}

`-p` 可用于显示 ASCII 进度条，它会估计以当前速度渲染还需要多久。它只能与
`--headless` 一起使用。

## 渲染器 {#renderer}

`--renderer=<renderer-name>` 设置 Tauray 使用的 renderer。Tauray 带有多种不同
renderer。下面的表格列出每一种及其示例图像。默认 renderer 是 path tracer。

Table: Tauray 中包含的 renderer 概览。

+-------------------------------+----------------------------------------------------------------------------------------+
| Renderer                      | 图像                                                                                   |
+:=============================:+:======================================================================================:+
| `path-tracer`：易受噪声影响的 | ![](images/path_tracer.png)                                                            |
| 写实算法。                    |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `direct`：只计算直接光的      | ![](images/direct.png)                                                                 |
| 光线追踪。                    |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `raster`：带 shadow mapping   | ![](images/raster.png)                                                                 |
| 的朴素光栅化。                |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `dshgi`：DDISH-GI。           | ![](images/dshgi.png)                                                                  |
+-------------------------------+----------------------------------------------------------------------------------------+
| `restir`：用于实时渲染的      | ![](images/restir.png)                                                                 |
| ReSTIR DI/PT。                |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `restir-hybrid`：与 DDISH-GI  | ![](images/restir-hybrid.png)                                                          |
| 混合的 ReSTIR。               |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `ssc`：用于时间样本复用的     |                                                                                        |
| Stable Sample Caching。       |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `ssc-restir`：实验性的        |                                                                                        |
| SSC/ReSTIR PT 集成。          |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `albedo`：第一次交点的        | ![](images/albedo.png)                                                                 |
| albedo。                      |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `world-normal`：第一次交点的  | ![](images/world_normal.png)                                                           |
| 世界空间法线。                |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `view-normal`：第一次交点的   | ![](images/view_normal.png)                                                            |
| 视图空间法线。                |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `world-pos`：第一次交点的     | ![](images/world_pos.png)                                                              |
| 世界空间位置。                |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `view-pos`：第一次交点的      | ![](images/view_pos.png)                                                               |
| 视图空间位置。                |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `distance`：到第一次交点的    | ![](images/distance.png)                                                               |
| 距离。                        |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `world-motion`：帧间世界空间  | ![](images/world_motion.png)                                                           |
| 运动。                        |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `view-motion`：帧间视图空间   | ![](images/view_motion.png)                                                            |
| 运动。                        |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `screen-motion`：上一帧中     | ![](images/screen_motion.png)                                                          |
| 交点的屏幕坐标。              |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+
| `instance-id`：颜色通道是     | ![](images/instance_id.png)                                                            |
| 与几何相关的 ID。             |                                                                                        |
|                               |                                                                                        |
+-------------------------------+----------------------------------------------------------------------------------------+

### 主要 renderer {#primary-renderers}

这些是 `path-tracer`、`restir`、`ssc`、`ssc-restir`、`raster` 和 `dshgi` renderer。
很多后续选项只影响其中的一部分。

你最可能感兴趣的是其中两个。`restir` 是先进 ReSTIR DI/GI/PT 算法的实现，并且按
实时渲染标准来看噪声非常低。这些方法默认无偏。

对于离线渲染或更简单的实时渲染需求，通常会运行 `path-tracer`，它是一个非常普通
的 forward path tracer，带有 MIS、NEE 和 BSDF 重要性采样。

如果由于缺少光线追踪支持而无法正常运行 Tauray，你仍可能可以运行 `raster`
renderer。但这种情况下，基本也没有太多理由继续运行 Tauray。

`dshgi` 是 DDISH-GI 的底层 renderer。注意，在为 DDISH-GI（`dshgi`）创建场景时，
应在 Blender 中放置一个覆盖场景的 “Irradiance Volume”。DDISH-GI 会用这个体积
来放置 probe。Blender 中为 irradiance volume 选择的分辨率也会被 Tauray 使用。

### ReSTIR DI / GI / PT {#restir-di-gi-pt}

Tauray 中的 ReSTIR 实现极其可配置，以至于三个主要变体都可以通过简单配置变量
实现。关于这些参数具体做什么，请参见
[“A Gentle Introduction to ReSTIR”](https://intro-to-restir.cwyman.org/)。

当 `--max-ray-depth=2` 时，该实现表现为 ReSTIR DI，否则为 PT。特殊的
`restir-hybrid` renderer 类似于 ReSTIR GI。它只做一次 bounce，之后从 DDISH-GI
probe 和 punctual light 收集光照。直接显式光照也会使用 shadow map，因为这有助于
性能，并且如果 PCSS 配置得当，通常不容易被注意到。

`--restir.max-confidence=<int>` 设置 reservoir 的最大 confidence。较大的值通常
噪声更低，但会增加时间帧之间的相关性。默认值是 16，你通常不应设置得更高。虽然
即使较大的 confidence 从技术上也不会随时间产生 bias，但过度 confidence 可能通过
大面积相关区域产生反效果：

| ![VPL-like artefacts](images/restir-overconfident.png) |
|:-------------------------------------------------------------------------------------------------:|
| 过高的 confidence 可能导致类似 VPL 或 MLT 的伪影，具体取决于所选 shift mapping。 |

`--restir.temporal-reuse=<on|off>` 默认开启。它启用 temporal feedback loop，让
ReSTIR 展现其“样本质量爆炸式提高”的特性。它也是时间相关性的来源；如果你想累积并
收敛图像，通常是有害的。

`--restir.canonical-samples=<int>` 设置 canonical sample 数量，即每帧注入 feedback
loop 的新样本数量。它有点类似于 path tracer 中的 SPP。数字越高，噪声越低，但性能
成本线性增加。

`--restir.spatial-samples=<int>` 设置空间复用时考虑的邻居数量。0 会禁用空间复用。
默认值是 2，相比 ReSTIR 文献中的设置偏低，但对于实时场景仍然相当不错。

`--restir.passes=<int>` 默认值为 1。它表示每帧连续执行的空间复用 pass 数量。即使
没有 temporal reuse，它也能帮助优质样本覆盖更大的距离。

`--restir.sample-spatial-disk=<on|off>` 选择搜索空间邻居的方式。默认开启，会从
与表面对齐的圆盘中搜索。如果禁用，搜索区域是屏幕空间圆盘。

`--restir.shift-mapping-type=<reconnection-shift|random-replay-shift|hybrid-shift>`
默认是 `reconnection-shift`。

`reconnection-shift` 速度最快，在粗糙度较高的场景中效果很好，但在镜面表面上不会
比普通 path tracer 更好。

`random-replay-shift` 是一种通用方法，噪声更高且最慢，但基本能处理各种光传输问题。
它的弱点与 Kelemen 风格的 MLT 有些类似。

`hybrid-shift` 旨在结合 `reconnection-shift` 的良好噪声水平和性能，以及
`random-replay-shift` 的鲁棒性。它通常效果不错，只比 `reconnection-shift` 稍慢
一些（取决于场景）。不过它有一个依赖场景的参数
`--restir.reconnection-scale=<float>`，用于控制重连接时考虑的最小光线长度。如果
你在凹角中看到伪影，可能需要调整它。

`--restir.max-search-radius=<float>` 控制空间邻居搜索的最大距离。
`--restir.min-search-radius=<float>` 控制最小距离（它应该非零，以避免采样原始像素
本身）。

默认情况下，该实现是无偏的，所有 `assume-*` 都关闭。你可以启用特定 bias/assumption
以提升性能。

`--restir.assume-unchanged-material=<on|off>` 假设 temporal reuse 中帧间材质未改变，
从而节省材质存储和读取带宽。

`--restir.assume-unchanged-acceleration-structure=<on|off>` 假设 acceleration
structure 中的几何在帧间未改变。如果场景中有移动物体，这会在它们附近引入变亮和
变暗的 bias。

`--restir.assume-unchanged-reconnection-radiance=<on|off>` 允许 temporal reuse 假设
进入 reconnection vertex 的 radiance 未改变。这可以避免在 temporal reuse 中重新
trace 路径剩余部分，对性能有不小帮助。当然，运动或光照变化时会产生 bias。

`--restir.assume-unchanged-temporal-visibility=<on|off>` 允许 temporal reuse 假设将
上一帧样本 shift 到新帧时，reconnection 不会被遮挡。同样，它会在有运动时失效，
有时也会因为选择上一像素时的舍入误差而失效。

### Stable Sample Caching {#stable-sample-caching}

`--renderer=ssc` 选择 Stable Sample Caching renderer。它为每个像素保留多个子像素
可见性和 radiance sample，将其重投影到下一帧，只验证和 shading 选中的 sample，
然后从当前可见的 cache entry 重建输出。路径长度仍由普通的
`--max-ray-depth` 选项控制。实现依据 Philippi、Jensen 与 Frisvad 的论文
[*Stable Sample Caching for Interactive Stereoscopic Ray
Tracing*](https://people.compute.dtu.dk/jerf/papers/abstracts/stablesample.html)。

最快的启用方式是：

```
tauray scene.glb --preset=ssc --devices=0
```

SSC 的运行约束比 Tauray 的其他 path tracer 更严格：

* `--samples-per-pixel` 必须严格等于 1。通常的多 SPP 循环由 SSC 自己的
  shading-rate 控制取代。
* `--max-ray-depth` 必须至少为 1，并控制从缓存 first hit 继续执行的共享
  path integrator。
* 必须只选择一个 GPU。如果 Tauray 在当前系统上会选择多个兼容 GPU，请传入
  `--devices=0`（或另一个单独设备）。
* 输出必须包含一个或两个视图。两个视图时默认启用 stereo fusion。暂不支持三个及
  更多视图，包括典型的 Looking Glass 配置。
* 支持透视和等距柱状投影相机。当前 stable-hit 验证要求所有像素共享相机原点，
  因此正交相机会被明确拒绝。

`ssc` 预设会选择该 renderer、每像素一个样本、ray depth 2，以及下表中的默认值。
该 cache 被有意设计成持久状态：普通的 renderer accumulation reset 不会丢弃它。

SSC 选项如下：

| 选项 | 默认值 | 说明 |
|:-----|:------:|:-----|
| `--ssc.slots=<1..16>` | `12` | 每像素最多驻留的 sample 数。显存使用量大致随该值线性增长。 |
| `--ssc.target-density=<number>` | `4` | 期望平均 cache density。它必须至少为 1 且不能大于 `slots`；使用少于四个 slot 时也要相应降低。 |
| `--ssc.density-tolerance=<number>` | `1` | 增加或删除 sample 前允许的 density 误差。 |
| `--ssc.trace-mode=<single|multi|adaptive>` | `adaptive` | `single` 轮换验证一个驻留 sample，`multi` 验证所有驻留 sample，`adaptive` 使用深度/轮廓测试并辅以后台验证。 |
| `--ssc.shade-mode=<single|multi|adaptive>` | `adaptive` | `single` 为每像素 shading 一个可见 sample，`multi` shading 所有可见 sample，`adaptive` 在全局预算下优先处理历史较少的 sample。 |
| `--ssc.shading-rate=<0..1>` | `0.70` | adaptive shading 的总预算，单位是每个输出像素的预期 shading invocation 数。4×4 baseline、新建 sample 和普通 importance 候选都占用同一预算。 |
| `--ssc.reprojection-mode=<two-pass|single-pass>` | `two-pass` | 重投影 cache sample。Two-pass 先确定 slot ownership，再复制完整 payload。 |
| `--ssc.max-history=<integer>` | `0` | radiance history count 上限。0 表示无上限 running average；非零值必须至少为 1。 |
| `--ssc.stereo-mode=<auto|off>` | `auto` | `auto` 会融合恰好两个视图；`off` 禁用融合。 |
| `--ssc.stereo-sharpness=<0..1>` | `0` | stereo 重建控制：0 更平滑，1 更锐利并趋向插值。 |
| `--ssc.visibility-epsilon=<number>` | `0.001` | 验证 cache 中 first hit 时使用的相对容差。 |
| `--ssc.edge-epsilon=<number>` | `0.005` | adaptive 深度/轮廓检测及 stereo 深度匹配使用的容差。 |
| `--ssc.debug-stats=<on|off>` | `off` | 启用异步 GPU 计数器，统计 reprojection、tracing、validation、fallback、shading、occupancy、非法 mask/first-hit ID、worklist overflow 和非有限输出，并打印 history invalidation 诊断。受 frames-in-flight 回读环影响，完整 GPU 记录会延迟出现，并以 `gpu_ready=1` 标记。 |

Two-pass reprojection 是面向正确性的默认模式。`single-pass` 会在原子预留 slot 后直接
写 payload；多个 sample 竞争同一目标时可能发生竞态。选择它会输出警告，因为它是
实验性的非确定性性能模式；不要把它用于参考图像或要求可复现的比较。

History invalidation 会区分 geometry 与 shading 变化。相机移动和普通 rigid/skinned
动画会保留 cache，并依赖重投影。替换场景或 geometry/topology 变化会 hard reset
可见性和 radiance history。material、texture/sampler、light 或 environment 变化会
保留稳定 first hit，但清除累计 radiance。以新的分辨率、视图布局或 slot 数重新创建
renderer 时，也会从空 cache 开始。

Adaptive shading 不执行预算外 fallback。因此当 shading rate 小于 1 时，空 cache 或
hard history reset 后可能暂时有部分像素没有 radiance estimate；这些像素由
`empty_resolve_pixels` 报告，并会随着高优先级的未着色 sample 在后续帧被选中而收敛。
兼容字段 `shade_forced` 仍保留在 `SSC_STATS` 中，但在 adaptive 模式下恒为 0。

SSC 会把 native cache resolve 为 Tauray 的标准 G-buffer：color、
diffuse/specular lighting、albedo、material、normal、position/depth、
screen motion、instance ID、emission 和 luminance moments。因此现有 tonemap、
TAA、SVGF 与 BMFR 会通过和普通 path tracer 相同的后处理链消费 SSC 输出。
Stereo fusion 写入独立的 color image，不会修改任一眼的 native cache 或 feature
buffer。Resolve color 保存按 `c_s` 加权的一阶 raw moment；SSC moments target 的
RGB 通道保存对应的按 `c_s` 加权二阶 raw moment，alpha 通道保存该像素的总
effective sample count `sum(c_s)`。

由于两个 parity 都要为每个 slot 保留 first-hit（其中打包了 RNG 状态）和 radiance
数据，该 cache 的 device-memory 开销较高。1920x1080、12 slots 的默认配置下，
SSC 核心 cache 每个视图约为 1.6 GiB；加上临时分析纹理和 compact worklist 后，
启动时的整体估算接近 2 GiB，此外还需要 scene 和输出 buffer。stereo 大致会让
按视图计算的部分翻倍。程序会在分配前打印精确估算值和当前可用的
device-local memory。如果 preflight 检查失败，请降低 `--ssc.slots`、分辨率或视图数量。

启用 `TAURAY_ENABLE_GPU_TESTS=ON` 后，CTest 会注册奇数分辨率/不同 slot、
动态场景、environment、stereo 完整性以及固定相机 500 帧 SSC 验收测试。
长测试让 adaptive SSC 和 multi tracing 共用同一份 64 spp 线性参考，逐帧检查
shading 预算，并把报告写到临时目录。若要保留 JSON/CSV 报告，请直接运行
`ssc_benchmark.py` 并指定一个全新的 `--output-dir`。

### SSC-ReSTIR V1 {#ssc-restir-v1}

`--renderer=ssc-restir` 选择 Stable Sample Caching 与 ReSTIR PT 的实验性 V1 集成。
它是单独启用的 renderer；原有 `--renderer=ssc` 路径、`--ssc.*` 选项、调度和重建
行为均保持不变。建议从随附预设开始：

```
tauray scene.glb --preset=ssc-restir --devices=0
```

该预设选择每像素一个样本、hybrid shift mapping 和最大 ray depth 4。SSC-ReSTIR V1
要求只选择一个 GPU、一个输出视图、一个启用的相机，并且只能使用透视投影。
`--samples-per-pixel` 必须为 1，`--max-ray-depth` 必须在 2..64 范围内，且
`--restir.shift-mapping-type` 必须为 `hybrid-shift`。Stereo、正交、等距柱状和多视图
输出会被明确拒绝，而不会静默降级。缓存的 FirstHit 已消耗第一段路径，因此 V1
reservoir 继续追踪 `max-ray-depth - 1` 段，与原生 ReSTIR 的路径长度约定一致。
由于 reservoir codec 以整数保存 confidence，`--restir.max-confidence` 必须至少为 1。

V1 在每个已占用的 SSC slot 中增加一个持久 ReSTIR PT reservoir，同时保留该 slot 的
持久 first hit 与 cached radiance。重建仍然读取 cached radiance；只有本帧选中的 slot
才更新其 reservoir 和 radiance。Geometry-risk、newly-visible 和 shading-update mask
均为每帧重新生成的瞬时状态。以下集合中的 slot 必须刷新。

```
required_s = N_s OR (G(p) AND v_s)
          OR (B_shade(p) AND s = s_baseline)
```

其中 `N_s` 表示新可见 slot，`G(p)` 表示 geometry-risk pixel，`v_s` 表示当前 slot
可见，而 `B_shade` 是旋转方形 baseline lattice。材质、纹理、采样器、光源或环境变化
会触发 radiance reset，刷新全部可见槽。必刷槽优先占用预算，必要时可超过预算。
剩余配额优先分给有效着色历史较短的可见槽，在阈值所在的优先级组内随机抽取。
材质反馈混合每个槽历次更新得到的最终 ReSTIR 亮度。粗糙度较低时，新观测权重较高，
有效着色历史较短。调度器单独使用这个有效样本数。将刷新率设为零并关闭材质反馈可复现原 V1。
V1 尚未实现基于上一帧几何的真正 ReSTIR temporal shift，因此刚体运动与
变形/蒙皮 mesh 会令所有 slot 的 temporal reservoir state 全局失效，避免跨不兼容
几何状态合并；FirstHit、CachedRadiance、mask、telemetry 和 scheduler 均不受这项
维护操作影响。Geometry/topology 变化仍会执行 hard reset。

工作提交与 spatial neighbor 策略可独立切换：

* `direct` 遍历完整 pixel/slot 域，并在 shader 中读取 shading-update mask；
  `explicit` 会先把选中的 slot 压缩为 shading work list。两者实现同一个 scheduler，
  用于正确性与性能对比。
* Spatial 模式 `restir` 保留原 ReSTIR PT 的 update-unaware neighbor 选择；
  `baseline-lattice` 只从旋转 baseline lattice 生成 neighbor-pixel proposal；
  `baseline-lattice-adaptive` 在 lattice proposal 上增加 adaptive active-pixel 分支。
  后两种模式属于实验性的 update-aware proposal，**不提供严格无偏保证**。

V1 的 spatial reuse 只从其他像素采样；同一像素中的 slot 不会互相 reuse。
Reservoir age 只是可选 telemetry，不参与调度、reuse 权重、donor filtering 或
reservoir confidence。

SSC-ReSTIR 专用选项如下：

| 选项 | 默认值 | 说明 |
|:-----|:------:|:-----|
| `--ssc-restir.slots=<1..16>` | `12` | 每像素最多持久保存的 sample 与 reservoir 数。 |
| `--ssc-restir.target-density=<number>` | `4` | 期望平均 cache density；有效值会限制到所选 slot 数。 |
| `--ssc-restir.density-tolerance=<number>` | `1` | 增加或删除 sample 前允许的 density 误差。 |
| `--ssc-restir.trace-mode=<single|multi|adaptive>` | `adaptive` | 继承自 SSC 的 primary visibility validation 策略。 |
| `--ssc-restir.reprojection-mode=<two-pass|single-pass>` | `two-pass` | Cache reprojection 策略；single-pass 仍是实验性的非确定性模式。 |
| `--ssc-restir.baseline-size=<1..16>` | `3` | 旋转方形 baseline lattice 的边长。 |
| `--ssc-restir.shading-rate=<0..16>` | `0.70` | 每像素每帧期望刷新的槽数。零表示只刷新必刷槽。 |
| `--ssc-restir.material-feedback=<on\|off>` | `on` | 根据材质滤波缓存亮度，优先刷新有效历史较短的槽。关闭后各可选槽优先级相同。 |
| `--ssc-restir.worklist-mode=<direct|explicit>` | `explicit` | 完整域 masked dispatch 或显式 compact shading work list。 |
| `--ssc-restir.spatial-mode=<restir|baseline-lattice|baseline-lattice-adaptive>` | `baseline-lattice-adaptive` | 选择原 update-unaware reuse、lattice reuse，或 lattice 加 adaptive active-pixel reuse。 |
| `--ssc-restir.spatial-samples=<0..16>` | `4` | Spatial donor 总预算 `K`。 |
| `--ssc-restir.adaptive-spatial-samples=<0..K>` | `2` | Adaptive active-pixel 部分 `K_A`，不能超过 `K`。 |
| `--ssc-restir.adaptive-max-probes=<0..64>` | `8` | 为寻找 `K_A` 个 adaptive donor 允许的最大 probe 数；必须至少为 `K_A`。 |
| `--ssc-restir.visibility-epsilon=<number>` | `0.001` | Cached first-hit validation 使用的相对容差。 |
| `--ssc-restir.edge-epsilon=<number>` | `0.005` | Geometry-risk 深度/轮廓容差。 |
| `--ssc-restir.reservoir-age-telemetry=<on|off>` | `off` | 仅为诊断记录每个 slot 最后更新 reservoir 的帧号。 |
| `--ssc-restir.debug-stats=<on|off>` | `off` | 启用异步 SSC/V1 GPU 诊断。 |

[刷新对照数据](benchmarks/ssc-restir-refresh.csv)比较原设置、单独提高预算到 0.70、
单独启用材质反馈，以及同时启用两项的结果。MAE 使用线性亮度，参考图采用相同相机姿态、
256 spp 和单次首击自发光。GPU 时间取 RTX 4090 三次回放的中位数，计时关闭图像输出和
调试计数器。[Bathroom 2 镜面局部图](images/ssc-restir-refresh-bathroom.png)从左到右展示
第 30 帧参考图、原 V1 和两项都启用的结果，使用预设中的自适应格点邻居。

共享的 `--restir.canonical-samples`、`--restir.max-confidence`、
`--restir.reconnection-scale`、`--restir.min-search-radius` 和
`--restir.max-search-radius` 会配置 V1 的 hybrid ReSTIR 操作。
`--restir.sample-spatial-disk` 选择 Mode 1 以及 Mode 3 adaptive probe 使用的
同一原生 neighbor generator。

### Feature buffer / AOV renderer {#feature-buffer-aov-renderers}

这些 renderer 包括 `albedo`、`world-normal`、`view-normal`、`world-pos`、`view-pos`、
`distance`、`world-motion`、`view-motion`、`screen-motion` 和 `instance-id`。它们
都使用共同后端，因此大多数影响 feature buffer 的选项通常会同等影响它们。

在上面的表格中，很多颜色通道看起来是黑的或极亮的。这是因为 PNG 文件无法保留
完整数值范围。Feature buffer 在内部会渲染到浮点缓冲区，因此你可能不应该用
`.png` 文件保存 feature buffer 数据集。

请改用 `.exr`，它可以保留负值和大于 1 的值。`.exr` 是 Tauray 的默认图像类型，
这样即使忘记指定 filetype，也不会意外丢失数据。

特别地，`instance-id` renderer 会把 instance ID 放在红色通道，triangle index 放在
绿色通道，mesh index 放在蓝色通道。它们都是整数，所以 `.png` 不够用。

## Alpha 到 transmittance {#alpha-to-transmittance}

`--alpha-to-transmittance=<on|off>`

这是一个粗略近似，会把 alpha + albedo color 转换为 colored transmittance，作用于
场景中 constant alpha factor 低于 1.0 的所有材质。默认禁用。对于一些没有使用
Tauray Blender 插件导出的 .glb 文件，可以用它获得 transmittance。

| ![alpha blended teapot](images/alpha_to_transmittance_off.png) | ![transmissive teapot](images/alpha_to_transmittance_on.png)    |
|:--------------------------------------------------------------:|:---------------------------------------------------------------:|
| 一个包含 alpha blended 茶壶的场景。                           | 同一场景启用 `--alpha-to-transmittance`。                       |

`--transmittance-to-alpha=<number>` 是相反操作，但使用场景很少。该值是以这种方式转换
的材质被赋予的最小 alpha。

## 环境光 {#ambient}

`--ambient=<r,g,b>`

`raster` renderer 不会正确估算周围的间接光照。它会改为对场景中的每个表面应用一个
常量光，称为 “ambient light”。你可以用这个参数调整该 ambient light 的颜色和强度。

| ![raster with zero ambient](images/raster_no_ambient.png)  | ![raster with blue ambient](images/raster_blue_ambient.png) |
|:----------------------------------------------------------:|:-----------------------------------------------------------:|
| `--ambient=0,0,0` 的 `raster` 渲染。                      | 同一场景使用 `--ambient=0.1,0.2,0.4`。                      |

把 ambient 设为零等价于只模拟直接光。注意，该参数在 `dshgi` 或 `path-tracer`
renderer 中不起作用，因为它们不使用 ambient light。

## 动画 {#animation}

`--animation` 或 `--animation=<name>`

Tauray 支持动画，但默认不播放。可以添加 `--animation` flag 来播放动画。如果没有
字符串参数，该 flag 会为场景中的所有对象播放找到的第一个动画。如果给出字符串，它会
尝试播放该名称的动画。

支持刚体动画和骨骼动画。相机和灯光也可以有动画。注意，相机动画在交互模式中不
工作，因为相机由用户控制。如果你想预览动画，可以使用 `-r` flag（回放模式），放弃
用户对相机的控制。

默认情况下，指定该 flag 后，`headless` 模式（离线渲染）会渲染完整动画的所有帧。
可以用 `--frames=<integer>` 把帧数限制为更低值。

如果动画渲染中断且未完成，可以用 `--skip-frames=<integer>` 从离开的帧继续。另外，
可以用 `--skip-render` 完全跳过渲染。这样就能保存相机日志，而不必真的渲染或保存
图像。

在回放和离线渲染模式中，可以用 `--framerate=<number>` 设置动画的模拟帧率。默认是
60 fps。

## 宽高比 {#aspect-ratio}

`--aspect-ratio=<number>`

默认情况下，Tauray 假定像素是正方形。如果你想使用其他比例，可以用
`--aspect-ratio` 强制图像宽高比。

| ![regular aspect ratio](images/aspect_ratio_regular.png) | ![wonky aspect ratio](images/aspect_ratio_wonky.png)     |
|:--------------------------------------------------------:|:--------------------------------------------------------:|
| 默认宽高比，本例中为 1.5。                              | 同一场景使用 `--aspect-ratio=0.75`。                     |

## 相机 {#camera}

有很多命令行选项可以修改场景中包含的相机，因为这样通常比从 Blender 重新导出一个
不同相机的场景更快，更便于比较不同视角。

### 相机选择 {#camera-selection}

`--camera=<name>`

如果场景中有多个相机，可以通过指定 `--camera=nameofthecamera` 选择使用哪一个。
默认相机是第一个。

### 相机位置 {#camera-position}

`--camera-offset=<x,y,z>`

也可以用 `--camera-offset=<x,y,z>` 将相机从原始位置稍微移动一点。

### 相机投影 {#camera-projection}

`--force-projection=<perspective|orthographic|equirectangular>`

可以强制使用与场景中指定内容不同的相机投影。注意，`equirectangular` 投影只适用于
光线追踪。

Table: 可用相机投影概览。

| 投影              | 图像                                                            |
|:-----------------:|:---------------------------------------------------------------:|
| `perspective`     | ![Perspective](images/proj_perspective.png){height=6cm}         |
| `orthographic`    | ![Orthographics](images/proj_ortho.png){height=6cm}             |
| `equirectangular` | ![Equirectangular](images/proj_equirectangular.png){height=6cm} |

### 相机裁剪范围 {#camera-clip-range}

`--camera-clip-range=<near,far>`

该参数强制指定相机的 near 和 far 平面。超出该深度范围的内容会在基于光栅化的
renderer 中被裁剪/剔除。

### 视场角（FOV） {#field-of-view-fov}

`--fov=<number>`

如果想强制使用不同于原始相机的视场角，可以使用 `--fov`。调整 FOV 就像调整相机的
变焦。FOV 越低，放大程度越高。

| ![fov=30](images/fov_30.png){width=50%} | ![fov=40](images/fov_40.png){width=50%}  |
|:---------------------------------------:|:----------------------------------------:|
| `--fov=30`                              | `--fov=40`                               |

### 相机网格 / 简单光场 {#camera-grid-simple-light-fields}

`--camera-grid=<w,h,x,y>`

`--camera-grid-roll=<degrees>`

`--camera-recentering-distance=<distance>`

如果想渲染一组视图而不是单个视图，可以用 `--camera-grid` 选项轻松把一个相机变成
多个相机。它接受四个数字：`w` 和 `h` 分别指定视图网格的水平和垂直尺寸；`x` 和
`y` 分别指定水平方向和垂直方向的视图间距。如果希望网格旋转（不旋转相机本身），
可以使用 `--camera-grid-roll=<degrees>`。

`--camera-recentering-distance` 用于设置到零视差平面的距离。换句话说，位于该深度
的物体会在网格中所有相机的完全相同屏幕坐标处出现。VR 和光场设置通常需要这个参数。

### 相机日志 {#camera-logging}

`--camera-log=<path-to-log>`

可以用该 flag 从动画中写出相机矩阵日志。数据会采用 JSON 格式。

## 网络 {#networking}

Tauray 中有一些设置需要网络。总是会有一个 server 和一个 client。server 会绑定到
一个端口（默认是 3333，可用 `--port=<integer>` 设置）。client 会连接到 server，
地址可以通过 `--connect=<address:port>` 指定（默认是 localhost:3333）。

## 默认值 {#default-value}

`--default-value=<number>`

可以设置 feature renderer 中光线未命中几何体时使用的默认值。默认值是 NaN，可以
存储在 .exr 图像中并被检测出来。

| ![default at zero](images/default_zero.png)   | ![default at one](images/default_one.png)     |
|:---------------------------------------------:|:---------------------------------------------:|
| 一个 `albedo` 渲染，使用 `--default-value=0`。 | 同一场景使用 `--default-value=1`。            |

## 去噪 {#denoising}

`--denoiser=<none|svgf|bmfr|wskp>`

去噪可与 `path-tracer` renderer 一起使用，用来减少图像噪声。通常只有在每像素样本数
很少、导致大量噪声时才需要它。

虽然 SVGF denoiser 在一定程度上对应 “Spatiotemporal Variance Guided Filtering”
论文，但它已经被大幅升级，非常接近实时去噪领域的先进水平。

| ![no denoising](images/denoiser_none.png)       | ![with denoising](images/denoiser_svgf.png)     |
|:-----------------------------------------------:|:-----------------------------------------------:|
| 使用 `--denoiser=none` 的路径追踪渲染。         | 同一场景使用 `--denoiser=svgf`。                |

在离线渲染用例中，你可能希望使用 `--warmup-frames=<number>`，从而在开始实际渲染前
获得一些 temporal history。这样可以降低噪声。通常，去噪也会与
[temporal anti aliasing](#temporal-anti-aliasing) 结合使用。

### SVGF 参数 {#svgf-parameters}

`--svgf=<atrous-diff-iter,atrous-spec-iter,atrous-kernel-radius,sigma-l,sigma-z,sigma-n,min-alpha-color,min-alpha-moments>`

这会设置 SVGF denoiser 的参数。注意，默认值相当通用，修改这些参数通常不太可能
获得很大收益。`atrous-diffuse-iter` 设置 diffuse contribution 的 A-Trous filter
迭代次数，`atrous-spec-iter` 设置 specular contribution 的迭代次数。
`atrous-kernel-radius` 设置 A-Trous filter 尺寸。`sigma-l` 控制 luminance 权重，
`sigma-z` 控制 depth 权重，`sigma-n` 控制 normal 权重。`min-alpha-color` 控制颜色
数据的 temporal accumulation 速度，`min-alpha-moments` 控制用于驱动 variance
guidance 的 moments 的累积速度。

### WSKP 参数 {#wskp-parameters}

`--wskp-model=<path>` 用来选择从 Weight Sharing Kernel Prediction checkpoint
导出的模型。`data/wskp` 中已包含六个可直接运行的模型，默认使用
`classroom.wskp`。其他兼容 checkpoint 可按下面的方式导出：

```
python tools/export_wskp.py checkpoints/classroom/model.pt data/wskp/classroom.wskp
```

`--wskp=<position-limit-squared,normal-limit-squared,min-alpha,albedo-epsilon>`
控制时域预处理。前两个值用于剔除世界坐标或 shading normal 差异过大的重投影
历史；`min-alpha` 限制时域历史的占比；`albedo-epsilon` 用于保护 diffuse 的再调制，
并剔除没有有效 albedo 的表面。默认值（`0.01,1.0,0.2,0.001`）与
`classroom.wskp` 匹配；各模型的阈值见 `data/wskp/README.md`。

该 stage 使用原生 Vulkan compute 实现，运行时不需要 PyTorch、CUDA，也不需要
Vulkan-CUDA 互操作。它直接读取 Tauray G-buffer 中的 1-spp 去调制 diffuse
irradiance、albedo、世界空间 shading normal、线性 depth、世界坐标和 screen
motion。reflection 与 emission 会保留在未过滤的 residual 中，并在 WSKP 后加回。
附带的 checkpoint 使用 BMFR 数据训练，因此当真实场景或材质分布与训练数据差异
较大时，stage 即使运行正常，去噪质量也可能不理想。

附带模型要求使用 `--samples-per-pixel=1` 和 `--accumulation=off`。WSKP 会自行完成
时域累积；离线输出时可用 `--warmup-frames` 预先建立历史。

## 多设备渲染 {#multi-device-rendering}

`--devices=<int,int,...>`

可以用 `--devices` 参数定义使用哪些设备。默认情况下，会使用找到的所有支持光线
追踪的 GPU。如果只想使用一个 GPU，可以使用 `--devices=-1`（选择默认 GPU）或
`--devices=0`（选择第一个），依此类推。也可以给出整数列表，定义要使用的 GPU 子集。

`ssc` renderer 是这里所述多设备支持的例外：它要求恰好只选择一个 GPU。

如果只有一个 GPU，但想调试多 GPU 相关内容，可以使用 `--fake-devices=<N>` 选项，
它会为每个物理设备创建 N 个逻辑设备。

### 分发策略 {#distribution-strategy}

`--distribution-strategy=<duplicate|scanline|shuffled-strips>` 决定渲染工作负载如何
分发给多个 GPU。`duplicate` 会在每个 GPU 上执行所有计算，没什么用。`scanline`
会把扫描线均匀分发给所有 GPU，当 GPU 相同时是不错的选择。`shuffled-strips` 是
默认值，因为它会动态适配不均衡的 GPU 性能。

### 工作负载分发 {#workload-distribution}

使用 `shuffled-strips` 策略时，Tauray 会根据每个 GPU 渲染早期帧所花的时间动态
分发渲染工作负载。若要设置初始分发（例如用于单帧离线渲染），可以使用
`--workload=<gpu1-share,gpu2-share,...>` 设置分配给每个 GPU 的工作负载比例。

## 显示 {#display}

`--display=<headless|window|openxr|looking-glass|frame-server|frame-client>`

显示类型。如果使用 `--headless`，会强制使用 `headless` 显示。否则，可以选择输出到
窗口、通过 OpenXR 输出到 VR HMD，或输出到 Looking Glass 光场显示器。`frame-server`
和 `frame-client` 是特殊模式，参见[帧流式传输](#frame-streaming)。

### Looking Glass {#looking-glass}

`--lkg-params=<viewports,midplane,depthiness,relative_view_distance>`

可以用 `--lkg-params` 选项设置渲染到 Looking Glass 显示器的参数。`viewports` 是要
渲染的离散视口数量，通常在 48 到 128 之间。`midplane` 是会聚平面，即场景中哪个
深度对应显示器到观察者眼睛的实际物理距离。`depthiness` 可用于调整视口之间的距离，
`relative_view_distance` 是用户眼睛相对于显示器尺寸的距离（Y 轴需要这个值，因为
Looking Glass 显示器只有多个水平视图）。

此外，如果 Looking Glass 没有通过 USB 连接到运行 Tauray 的计算机，仍然可以使用。
这种情况下需要使用 `--lkg-calibration=<...>` 参数。更多说明请查看 `tauray --help`。

### 帧流式传输 {#frame-streaming}

Tauray 支持一种非常简单的帧流式传输形式。它可以用于在渲染农场上进行交互式会话，
不过你确实应该以很低的[分辨率](#output-resolution)运行，因为帧会以未压缩形式发送。

为此需要两个 Tauray 实例。它们可以、也通常应该位于不同计算机上。其中一个作为
server，并使用 `--display=frame-server` flag；另一个是 client，使用
`--display=frame-client`。

frame server 负责完整渲染，而 frame-client 会把输入发送给 server，并从 server
接收帧。可以用 `--port=<port-number>` 设置 server 端口，client 则通过
`--connect=url:port` 指定地址。

## 环境贴图 {#environment-map}

`--envmap=<path-to-envmap>`

Environment map 是 glTF 2.0 文件无法包含的少数内容之一。如果希望场景有“背景图像”，
而不是漂浮在无限黑色虚空中，需要用 `--envmap` 参数指定 environment map。可以从
[Poly Haven](https://polyhaven.com/hdris) 找到免费的 CC0 许可 environment map。

| ![no envmap](images/envmap_without.png)  | ![with envmap](images/envmap_with.png)   |
|:----------------------------------------:|:----------------------------------------:|
| 没有 envmap 的路径追踪渲染。            | 同一场景使用 environment map。          |

Environment map 让生成单个物体的真实感图像更容易，因为不必建模合适的周围几何。在较大
场景中它们也同样有用。

默认情况下，environment map 会被重要性采样。这会带来明显的性能影响，有时你可能想
禁用重要性采样。可以用 `--sample-envmap=off` 做到这一点。注意，如果 environment map
中包含太阳或其他小而亮的光源，这种重要性采样基本是必需的：

| ![without](images/envmap_unsampled.png){width=50%} | ![with](images/envmap_sampled.png){width=50%}      |
|:--------------------------------------------------:|:--------------------------------------------------:|
| `--sample-envmap=off`                              | `--sample-envmap=on`（默认）                       |

## 色调映射 {#tone-mapping}

`--tonemap=<filmic|gamma-correction|linear|reinhard|reinhard-luminance>`

`--gamma=<number>`

`--exposure=<number>`

如果想影响最终渲染观感，可以调整 tonemapping 参数。首先，需要用 `--tonemap` 选择一个
tonemapping operator。

Table: 可用 tonemapping operator 概览。

+-------------------------------------+-----------------------------------------------------------------------------------+
| Operator                            | 图像                                                                              |
+:===================================:+:=================================================================================:+
| `filmic`：通常观感良好，但作为 HDR  | ![Filmic](images/tonemap_filmic.png)                                              |
| operator，对比度相对强烈。          |                                                                                   |
|                                     |                                                                                   |
+-------------------------------------+-----------------------------------------------------------------------------------+
| `gamma-correction`：朴素且容易      | ![Gamma](images/tonemap_gamma.png)                                                |
| clipping，但有时科学用途需要。      |                                                                                   |
|                                     |                                                                                   |
+-------------------------------------+-----------------------------------------------------------------------------------+
| `linear`：在普通显示器上看起来不对，| ![Linear](images/tonemap_linear.png)                                              |
| 但如果你打算对输出做数学运算，      |                                                                                   |
| 它很有用。                          |                                                                                   |
+-------------------------------------+-----------------------------------------------------------------------------------+
| `reinhard`：略显朴素，但在 HDR 下   | ![Reinhard](images/tonemap_reinhard.png)                                          |
| 效果不错。文献中经常出现。          |                                                                                   |
|                                     |                                                                                   |
+-------------------------------------+-----------------------------------------------------------------------------------+
| `reinhard-luminance`：在 luminance  | ![Reinhardl](images/tonemap_reinhardl.png)                                        |
| 而不是 color channel 上做 Reinhard。|                                                                                   |
| 技术上不正确，但更能保留饱和度。    |                                                                                   |
+-------------------------------------+-----------------------------------------------------------------------------------+

然后，可以调整 `gamma`，以改变
[gamma curve](https://en.wikipedia.org/wiki/Gamma_correction)。它会影响除 `linear`
之外的所有 operator。除非显示器期望不同 gamma 值，通常最好保持默认值 2.2。

| ![gamma=1.5](images/gamma_1_5.png){width=50%} | ![gamma=2.5](images/gamma_2_5.png){width=50%} |
|:---------------------------------------------:|:---------------------------------------------:|
| 使用 `--gamma=1.5` 的 Filmic tonemapping。    | 同一场景使用 `--gamma=2.5`。                  |

`exposure` 应用于调整图像整体亮度。它就像真实相机上的曝光调整，但以相对量定义。
`--exposure=1` 是 glTF 文件期望的默认曝光。`--exposure=2` 会在 tonemapping 之前把
亮度翻倍。

| ![exposure=0.5](images/exposure_0_5.png)  | ![exposure=2](images/exposure_2_0.png)    |
|:-----------------------------------------:|:-----------------------------------------:|
| 使用 `--exposure=0.5` 的 Filmic tonemapping。 | 同一场景使用 `--exposure=2.0`。       |

## 输出文件 {#output-file}

### 文件格式 {#file-format}

`--filetype=<exr|png|bmp|hdr|raw|none>`

可以用 `--filetype` 修改 [headless 模式](#offline-rendering)的输出数据文件格式。默认是
.EXR，若没有 EXR 查看器可能较难查看，但不会丢失数据。如果只是想生成用于查看的图像，
通常应改用 `--filetype=png`。Tauray 的 PNG 输出限制为 8-bit-per-channel color，并
会裁剪到 0 到 1 之间。

`raw` 文件格式只是把每个像素的 4 个浮点数原样写入磁盘。如果你自己的程序会消费
Tauray 数据，这种格式可能很容易加载，因为不需要处理图像格式。不过，你必须自己
知道图像尺寸，因为它不包含元数据。

`none` 格式表示实际上不会写出任何输出。这对在服务器上 benchmark Tauray 很有用，
避免最终 benchmark 的是磁盘和 EXR 压缩速度。

### 像素格式 {#pixel-format}

`--format=<rgb16|rgb32|rgba16|rgba32>`

该 flag 设置 EXR 文件的像素格式。它们都是浮点格式，只能选择需要 3 个（`rgb`）或
4 个（`rgba`）颜色通道，以及 half floating point 值（`16`）或普通 floating point
值（`32`）。

### 压缩 {#compression}

`--compression=<zip|zips|rle|piz|none>`

目前，该参数只设置 EXR 格式的压缩方案。所有方案都是无损的，但未必被每个 EXR
查看器支持。例如，本手册示例场景的一张 384x256 图像在 `--compression=none` 时
占用 594 KB，在 `--compression=piz` 时占用 403 KB。默认使用 PIZ 压缩方案。

## 抗锯齿 {#anti-aliasing}

有很多参数控制抗锯齿的方式，因为路径追踪和基于光栅化的方法通常有所不同。默认
情况下，抗锯齿**禁用**，因为它会让后续图像后处理更困难。不过，如果只是想展示
漂亮图片，通常确实应该启用它。

### 光栅化 {#rasterization}

在光栅化（即 `raster` 和 `dshgi` renderer）中，有两种相关的抗锯齿方法：
[MSAA](https://en.wikipedia.org/wiki/Multisample_anti-aliasing) 和
[SSAA](https://en.wikipedia.org/wiki/Supersampling)。

两者都通过设置 `--samples-per-pixel=<integer>` 启用，其中 integer 是 1 到 8 之间
的 2 的幂。1 表示无抗锯齿，也是默认值；8 最慢但最好看。

默认使用 MSAA。它只对几何边缘抗锯齿，因此 sharp shadows 等 shading 细节仍可能
出现 aliasing。SSAA 通过设置 `--sample-shading=on` 启用。这个方法非常慢，因为它
会按 `--samples-per-pixel` 的值线性增加工作量。不过，它通常效果最好。

Table: 光栅化抗锯齿方法比较。

| 抗锯齿模式       | 图像                                                  |
|:----------------:|:-----------------------------------------------------:|
| 无抗锯齿         | ![dshgi without aa](images/dshgi_noaa.png){width=32%} |
| 8 x MSAA         | ![dshgi with msaa](images/dshgi_msaa.png){width=32%}  |
| 8 x SSAA         | ![dshgi with ssaa](images/dshgi_ssaa.png){width=32%}  |

### 路径追踪 {#path-tracing}

`--film=<point|box|blackman-harris>`

使用 `path-tracer` 时，可以设置 film filtering 方案。它会按 filter function 抖动
光线原点，以用一种相当物理正确的方法产生抗锯齿。可以用 `--film` 设置 filter 形状。
`box` 看起来类似光栅化中可用的抗锯齿方法，但 `blackman-harris` 伪影更少，因而更
推荐。`point` 是默认值，表示所有光线都从像素中心出发，没有抗锯齿。

`--film-radius=<number>`

对于 `box` 和 `blackman-harris` filter，可以用 `--film-radius` 设置 filter radius。
默认值通常不错，但如果需要，可以让图像看起来更少 aliasing（也更模糊）。radius
越高，图像越模糊。

注意，抗锯齿会在每像素有多个样本后开始显现。因此你需要把 `--samples-per-pixel`
设置为大于 1。

Table: 路径追踪图像抗锯齿 film filter 比较。

| Film filtering                           | 图像                                                | 说明                                                                  |
|:----------------------------------------:|:---------------------------------------------------:|:----------------------------------------------------------------------:|
| `point`                                  | ![point](images/pt_point.png)                       | 无抗锯齿。                                                            |
| `box`                                    | ![box](images/pt_box.png)                           | 有抗锯齿。本例没有展示 box filter 的明显问题。                        |
| `blackman-harris`                        | ![blackman-harris](images/pt_blackman_harris.png)   | 比 `box` 更少模糊，同时仍然有良好抗锯齿。                              |
| `blackman-harris` with `--film-radius=4` | ![blackman-harris4](images/pt_blackman_harris4.png) | 镜头是谁抹花了？                                                      |

### 时间抗锯齿 {#temporal-anti-aliasing}

`--taa=<sequence-length,edge-dilation,anti-shimmer>`

Tauray 还实现了 [Temporal Anti-Aliasing](https://en.wikipedia.org/wiki/Temporal_anti-aliasing)。
它适用于所有 renderer，但除非同时使用[去噪器](#denoising)，否则不推荐与路径追踪一起
使用。`sequence-length` 对应目标等效 SSAA 样本质量，并指 jittering sequence 长度。
`edge-dilation` 默认启用，它有助于跟踪抗锯齿边缘的运动。

TAA 可能在闪亮边缘上造成一些闪烁。`anti-shimmer` 是一个旨在减少该问题的 hack，
但默认未启用。

Table: 超采样抗锯齿和时间抗锯齿比较。

| 抗锯齿模式 | 图像                                      | 说明                                        |
|:-----------:|:-----------------------------------------:|:-------------------------------------------:|
| 8 x SSAA    | ![dshgi with ssaa](images/dshgi_ssaa.png) | SSAA 的目标质量。                           |
| 8 x TAA     | ![dshgi with taa](images/dshgi_taa.png)   | 运动较小时，TAA 通常效果不错。              |

## 面朝向 {#sidedness}

`--force-double-sided=<on|off>`

`--force-single-sided=<on|off>`

通常，Tauray 会遵循每个 glTF 2.0 材质指定的表面 “sidedness”。很多模型被标记为
single-sided，只是因为这样在基于光栅化的方法中更快。然而，在光线追踪中并非如此，
double-sided 表面反而更快。可以用 `--force-double-sided` 和 `--force-single-sided`
强制使用所需的 sidedness。

Single-sided surfaces 也称为 **Backface culling**。

| ![cornell box single-sided](images/cornell_box_ss.png) | ![cornell box double-sided](images/cornell_box_ds.png) |
|:------------------------------------------------------:|:------------------------------------------------------:|
| 原始 single-sided 行为的 Cornell box。                 | 同一场景使用 `--force-double-sided`。                  |

*如果你想提高光线追踪性能，请使用 `--force-double-sided`！*

## 预变换顶点 {#pre-transformed-vertices}

`--pre-transform-vertices=<on|off>` 是另一个性能选项。启用它会消耗更多内存，但在
multi-bounce path tracing 中可能更快，因为只需计算一次顶点变换，而不是在每个像素的
每次 bounce 上都计算。

## HDR {#hdr}

`--hdr=<on|off>`

如果有 HDR 显示器，可以用 `--hdr` 利用它。你可能需要使用不把目标限制在 0 到 1
之间的 tonemapping，因此可能应该直接使用 `--tonemap=gamma-correction`。*注意*：
VR HMD 通常会声明 HDR 支持，配合它们时你会希望启用此选项。

## 隐藏灯光 {#hide-lights}

`--hide-lights=<on|off>`

在路径追踪中，光源本身也会被渲染。例如，球形灯会显示为一个明亮的球体。可以用
`--hide-lights` 在 primary rays 中禁用这一点。

| ![with visible light](images/fov_40.png){width=50%}  | ![without visible light](images/fov_40_hide.png){width=50%} |
|:----------------------------------------------------:|:-----------------------------------------------------------:|
| 注意光源是可见的。                                  | 使用 `--hide-lights` 后，它被隐藏了。                       |

## Firefly 缓解（path space regularization 与 indirect clamping） {#firefly-mitigation-path-space-regularization--indirect-clamping}

`--regularization=<number>`
`--indirect-clamping=<number>`

如果图像受到 fireflies 影响，有两种方式可以消除它们：用 `--regularization` 进行
path space regularization，以及用 `--indirect-clamping` 进行 indirect clamping。

Path space regularization 是推荐方法。它会通过策略性调整 indirect bounces 的粗糙度
来让 fireflies 无法出现，从而对图像引入 bias。实时渲染的合适值通常在 0.1 到 0.5
之间。值越高，caustics 会越模糊。

Indirect clamping 是较旧但很强力的减少或移除 fireflies 的方法。不过，它相当激进，
会比 path space regularization 造成更多 bias 和能量损失。通常，较好的 indirect
clamping 值大约是 10 到 100；更低的值会过度影响图像。

| ![fireflies](images/fireflies.png)               | ![clamped away](images/fireflies_clamped.png)    | ![regularized](images/fireflies_regularized.png) |
|:------------------------------------------------:|:------------------------------------------------:|:------------------------------------------------:|
| 在炮的阴影中可以看到 fireflies。                | 同一场景使用 `--indirect-clamping=5`。           | 同一场景使用 `--regularization=0.5`。            |

## 光线 bounce {#ray-bounces}

`--max-ray-depth=<integer>`

该参数设置 ray tracer 中路径的最大边数。bounce 数量比它少一。较高数值通常更慢，但更
真实、更明亮。虽然默认值是 8，但通常 3 到 4 就足够。尤其是在明亮户外区域，可以用
较低 bounce 数。2 表示只有直接光（camera-\>surface-\>light）。1 只显示 emissive
object（camera-\>light）。

| ![dark cornell box](images/cornell3.png){width=50%} | ![bright cornell box](images/cornell8.png){width=50%} |
|:---------------------------------------------------:|:-----------------------------------------------------:|
| `--max-ray-depth=3`                                 | `--max-ray-depth=8`                                   |

## 最小光线距离 {#minimum-ray-distance}

`--min-ray-dist=<number>`

为防止自相交，光线必须有一个会行进的最小距离。可以用该 flag 设置距离。在大型场景中，
如果该值太小，可能遇到精度问题；在小型场景中，可能看到光线越过墙体一小段距离造成
漏光。默认值 0.0001 通常相当不错。

## 加速结构策略 {#acceleration-structure-strategy}

`--as-strategy=<per-material|per-model|static-merged-dynamic-per-model|all-merged>`

该参数设置几何如何分配到 BLAS。`per-material` 会为每个对象的每个材质 primitive
创建唯一 BLAS，非常低效。`per-model` 为每个 model 创建一个 BLAS，比较直接。

`static-merged-dynamic-per-model` 是默认值，会把所有静态（非动画）mesh 合并到单个
BLAS，并为每个动态 model 创建一个 BLAS。这是在光线追踪性能和 acceleration
structure 构建性能之间的良好折中。

`all-merged` 是离线渲染最快选项，因为它会把所有几何直接放入一个 BLAS。但它更新
有点慢，所以不推荐用于实时渲染。

## 阴影贴图 {#shadow-mapping}

在 `raster` 和 `dshgi` renderer 中，阴影通过
[shadow mapping](https://en.wikipedia.org/wiki/Shadow_mapping) 实现。有多个参数可以
控制它们。

### Percentage Closer Filtering {#percentage-closer-filtering}

`--pcf=<integer>`

Percentage Closer Filtering（PCF）技术会让阴影看起来更平滑。可以设置采样的 PCF
sample 数量。低值噪声更多但更快。`--pcf=0` 禁用 PCF，改用双线性插值。默认设为
64，这相当慢，但基本无噪声。没有 [PCSS](#percentage-closer-soft-shadows) 时，PCF
会使用相对于光源尺寸的常量模糊半径。

Table: 可视化增加 PCF sample 数量效果的图像。

| PCF        | 图像                                    |
|:----------:|:---------------------------------------:|
| `--pcf=0`  | ![pcf=0](images/pcf0.png){height=6cm}   |
| `--pcf=1`  | ![pcf=1](images/pcf1.png){height=6cm}   |
| `--pcf=8`  | ![pcf=8](images/pcf8.png){height=6cm}   |
| `--pcf=64` | ![pcf=64](images/pcf64.png){height=6cm} |

### Percentage Closer Soft Shadows {#percentage-closer-soft-shadows}

`--pcss=<integer>`

Percentage Closer Soft Shadows（PCSS）与
[Percentage Closer Filtering](#percentage-closer-filtering) 配合工作，用于创建真实的
阴影半影。`--pcss=0` 会禁用它；低值有噪声，默认是 32。注意，PCSS 要工作，
`--pcf` 必须不是 0。

遗憾的是，PCSS 只适用于方向光（例如太阳），因此点光源不工作。对于下面的表格，
场景中的点光源已替换为方向光。

Table: 可视化增加 PCSS sample 数量效果的图像。

| PCSS        | 图像                                      |
|:-----------:|:-----------------------------------------:|
| `--pcss=0`  | ![pcss=0](images/pcss0.png){height=6cm}   |
| `--pcss=1`  | ![pcss=1](images/pcss1.png){height=6cm}   |
| `--pcss=8`  | ![pcss=8](images/pcss8.png){height=6cm}   |
| `--pcss=32` | ![pcss=32](images/pcss32.png){height=6cm} |

如果想避免 PCSS 阴影变得过于锐利，可以用 `--pcss-minimum-radius=<number>` 强制设置
最小半径，而不是允许任意锐利。

### Shadow map bias {#shadow-map-bias}

`--shadow-map-bias=<number>`

Shadow map biasing 是一种移除由精度问题造成的 “shadow acne” 伪影的技术。较高的
bias 值能有效移除 acne，但也会造成 “peter panning”，即阴影与投射物分离。默认值是
0.05。

Table: 几个不同 bias 值的比较。注意最高 bias 会造成明显 peter panning（即阴影从
投射物分离），最低 bias 会造成 “shadow acne”。

| PCSS        | 图像                                              |
|:-----------:|:-------------------------------------------------:|
| Bias = 0.0  | ![shadow acne](images/bias_acne.png){height=6cm}  |
| Bias = 0.05 | ![good](images/bias_good.png){height=6cm}         |
| Bias = 0.5  | ![peter panning](images/bias_pan.png){height=6cm} |

### Shadow map cascades {#shadow-map-cascades}

`--shadow-map-cascades=<integer>`

Tauray 为方向光实现了 cascaded shadow maps。这意味着同一个 shadow map 会以多个
不同缩放级别渲染。附近区域使用最高缩放级别显示，较远区域则逐步使用精度更低的
shadow map。这让 shadow map 可以覆盖很大距离。

对于小场景，可以通过设置 `--shadow-map-cascades=1` 禁用 cascades。

### Shadow map depth {#shadow-map-depth}

`--shadow-map-depth=<number>`

如果场景非常大，默认 shadow map 距离范围 100 可能不够。如果发现阴影被截断，应
增加该范围。

### Shadow map radius {#shadow-map-radius}

`--shadow-map-radius=<number>`

通常不需要修改该值，除非想禁用 shadow map cascades。如果禁用，就需要找一个足够
覆盖场景的半径。较低 radius 值可以把 shadow map 分辨率分配到更小区域，让它看起来
更精细。

### Shadow map resolution {#shadow-map-resolution}

`--shadow-map-resolution=<integer>`

在 Tauray 中，shadow map 只是方形图像。可以用该参数设置方形尺寸。更高分辨率可以
保留更多阴影细节，但渲染也更慢。较低分辨率也更容易出现 shadow acne。

Table: 分辨率对 shadow map 质量的影响。每种情况下都手动调整 bias，使其刚好避免
shadow acne。

| Resolution | 图像                                       |
|:----------:|:------------------------------------------:|
| 256        | ![256](images/shadow256.png){height=6cm}   |
| 1024       | ![1024](images/shadow1024.png){height=6cm} |
| 4096       | ![4096](images/shadow4096.png){height=6cm} |

## 采样 {#sampling}

### 随机数种子 {#random-number-seed}

`--rng-seed=<integer>`

通常，Tauray 渲染是可复现的，因为 RNG seed 始终相同。如果你想在其他条件相同的
渲染中获得不同噪声，应使用 `--rng-seed` 设置随机数生成器种子。

### Sampler {#sampler}

`--sampler=<uniform-random|sobol-owen|sobol-z2|sobol-z3>`

Sampler 会为 path tracer 中的 Monte Carlo integration 选择样本。`uniform-random`
就是普通随机值，`sobol-owen` 实现
[Practical Hash-based Owen Scrambling](https://jcgt.org/published/0009/04/01/)。
`sobol-z2` 和 `sobol-z3` 与
[Screen-Space Blue-Noise Diffusion of Monte Carlo Sampling Error via Hierarchical Ordering of Pixels](http://abdallagafar.com/publications/zsampler/)
相关。区别在于 `sobol-z2` 使用典型的 2D Morton curve，而 `sobol-z3` 使用 3D
Morton curve，其中 frame index/time 是第三个轴。

`sobol-z3` 是默认值，因为它在多数情况下似乎表现不错。对于低 spp 渲染，可能更想
选择 `sobol-z2`。若追求最高性能，`uniform-random` 最快。

| ![uniform random](images/sampler_uniform_random.png){width=20%} | ![sobol owen](images/sampler_sobol_owen.png){width=20%}         | ![sobol z2](images/sampler_sobol_z2.png){width=20%}             | ![sobol z3](images/sampler_sobol_z3.png){width=20%}             |
|:---------------------------------------------------------------:|:---------------------------------------------------------------:|:---------------------------------------------------------------:|:---------------------------------------------------------------:|
| `uniform-random`                                                | `sobol-owen`                                                    | `sobol-z2`                                                      | `sobol-z3`                                                      |

### Russian roulette 采样 {#russian-roulette-sampling}

`--russian-roulette=<number>`

Russian Roulette sampling 是一种随机终止场景中深层光线的方法。它通常用于需要大量
光线 bounce、但仍希望较快渲染图像的情况。数值越高，光线输掉 roulette 的概率越高。
可以把这个数字理解为转轮手枪的弹巢数，其中只有一个弹巢*没有*子弹。

| ![regular](images/cornell100.png)               | ![russian roulette](images/cornell100rr.png)    |
|:-----------------------------------------------:|:-----------------------------------------------:|
| 100 bounces，100k spp，无 russian roulette：22s | 相同设置，但使用 `--russian-roulette=4`：3s    |

注意：因为该方法依赖让某些样本具有比平常更高的权重，所以它对 `--indirect-clamping`
响应很差。

### BSDF 采样 {#bsdf-sampling}

`--bounce-mode=<hemisphere|cosine|material>`

该参数选择 path tracer 和 ReSTIR 如何选择下一次 bounce。默认设为 `material`，基于
GGX VNDF 重要性采样。`hemisphere` 会从半球均匀采样方向，`cosine` 会采样 cosine
hemisphere。后两者主要用于教学目的，因为它们会显著增加噪声。

### 多重重要性采样（MIS） {#multiple-importance-sampling-mis}

`--multiple-importance-sampling=<off|balance|power>`

该参数设置 path tracer 的 MIS 类型。默认是 `power`，因为它通常噪声最低。也可以用
`off` 禁用 MIS，但这主要用于教学目的，因为任何非平凡场景的图像都会充满 fireflies。

注意，无论该设置如何，ReSTIR 始终使用 balance heuristic。

### 点光源 {#point-lights}

`--sample-point-lights=<float>` 可用于设置 next event estimation 中采样点光源的相对
权重。较高值会比其他光源类型更强调点光源。0 会禁用点光源的 next event estimation。

### 方向光 {#directional-lights}

`--sample-directional=<float>` 可用于设置 next event estimation 中采样方向光的相对
权重。较高值会比其他光源类型更强调方向光。0 会禁用方向光的 next event estimation。

### Environment maps / 无限区域光 {#environment-maps-infinite-area-lights}

`--sample-envmap=<float>` 可用于设置 next event estimation 中从 environment map 采样
方向的相对权重。较高值会相对于其他光源类型更强调 envmap。0 会禁用 envmap 的 next
event estimation。Envmap sampling 通过 alias table 实现，因此无论 environment map
分辨率如何都是 O(1)。

### 三角形面积光 {#triangle-area-lights}

`--sample-emissive-triangles=<float>` 可用于设置 next event estimation 中采样 emissive
triangle 的相对权重。较高值会比其他光源类型更强调 triangle lights。0 会禁用 emissive
triangle 的 next event estimation。

`--tri-light-mode=<area|solid-angle|hybrid>` 控制 triangular area lights 的采样方式。
`area` 方法鲁棒但噪声大。`solid-angle` 噪声较小，但对非常小的三角形不够鲁棒。
`hybrid` 应该既鲁棒又低噪，但也更慢。

### 每像素样本数 {#samples-per-pixel}

`--samples-per-pixel=<integer>`

该 flag 根据 renderer 有两种含义，但二者有一定关联。对于基于光栅化的 renderer
（例如 `raster` 和 `dshgi`），它是每像素采集的[抗锯齿](#anti-aliasing)样本数。

对于路径追踪，它是采集的 Monte Carlo 样本数。较低数字速度快但噪声大；较高数字
速度慢但噪声少。

`ssc` renderer 是一个例外：它要求该值为 1，并用 `--ssc.shading-rate` 和
`--ssc.shade-mode` 控制每帧工作量。

通常，`--samples-per-pixel=4096` 适合使用路径追踪进行离线渲染。默认值是 1，适合
所有上下文中的实时使用。

Table: 每像素样本数（SPP）对路径追踪噪声的影响。

| ![1](images/pt1.png){width=12%}       | ![4](images/pt4.png){width=12%}       | ![16](images/pt16.png){width=12%}     | ![64](images/pt64.png){width=12%}     | ![256](images/pt256.png){width=12%}   | ![1024](images/pt1024.png){width=12%} | ![4096](images/pt4096.png){width=12%} |
|:-------------------------------------:|:-------------------------------------:|:-------------------------------------:|:-------------------------------------:|:-------------------------------------:|:-------------------------------------:|:-------------------------------------:|
|            1 SPP                      |            4 SPP                      |            16 SPP                     |            64 SPP                     |            256 SPP                    |            1024 SPP                   |            4096 SPP                   |

出于性能考虑，可以考虑设置 `--samples-per-pass=8` 左右。该参数会让一个 shader pass
计算更多样本，从而降低整体开销。不过，过高的值可能造成 driver timeout，因为如果
一个 pass 运行太多秒，驱动的 watchdog 会终止 Tauray。

## DDISH-GI {#ddish-gi}

很多参数只影响 DDISH-GI（`--renderer=dshgi`）。

### Temporal reuse {#temporal-reuse}

`--dshgi-temporal-ratio=<number>`

若要调整 temporal reuse（它会影响 probe data 中可见的闪烁），可以使用
`--dshgi-temporal-ratio` 参数。参数取值在 0 到 1 之间，1 表示所有数据都来自当前帧，
接近 0 的值会越来越多地使用来自前几帧的数据。

### 每个 probe 的样本数 {#samples-per-probe}

`--samples-per-probe=<integer>`

该参数调整每帧每个 probe trace 多少条 path。较高值会让更新更慢，但降低闪烁。

### 球谐阶数 {#spherical-harmonics-order}

`--sh-order=<integer>`

默认情况下，probe data 使用最高 L2 的 spherical harmonics。可以选择 1 到 4 之间的
order。较高 order 存储更详细的信息，这在反射中可能可见，但会越来越慢。

| ![l2 spherical harmonics](images/sh_l2.png){width=50%} | ![l4 spherical harmonics](images/sh_l4.png){width=50%} |
|:------------------------------------------------------:|:------------------------------------------------------:|
| 使用 `--sh-order=2` 的 DDISH-GI。                      | 相同设置，但使用 `--sh-order=4`。                      |

### Probe visibility 近似 {#probe-visibility-approximation}

`--use-probe-visibility=<on|off>`

该 flag 可以减少 probe 的漏光，但也可能造成奇怪伪影并显著降低渲染速度。默认禁用。

| ![l2 spherical harmonics](images/sh_l2.png) | ![with visibility](images/sh_l2_vis.png)    |
|:-------------------------------------------:|:-------------------------------------------:|
| 使用 `--use-probe-visibility=off` 的 DDISH-GI。 | 相同设置，但使用 `--use-probe-visibility=on`。 |

## 重投影 {#reprojection}

Reprojection 可以与路径追踪一起使用，以复用来自前几帧或其他视口的数据。它们分别是
*temporal* 和 *spatial* reprojection。

### 空间重投影 {#spatial-reprojection}

`--spatial-reprojection=<int,int,...>`

这种 reprojection 只对光场渲染有用。你列出要渲染的 viewport index，剩余视口随后会
从这些视口重投影得到。

### 时间重投影 {#temporal-reprojection}

`--temporal-reprojection=<number>`

Temporal reprojection 也可用于常规渲染，不过它在[交互模式](#interactive-rendering)
中最有用。该方法会复用上一帧的像素值，以提供噪声更少的图像。给定数字会影响从
上一帧复用的数据比例，其中 0 表示不复用，0.5 表示新旧帧各占 50%。

## 累积 {#accumulation}

`--accumulation=<on|off>`

在交互式 path tracer 中启用 accumulation，表示新帧会与前几帧混合，直到你移动。
这样可以快速且交互式地预览高 SPP 场景：你可以正常飞行浏览，然后停止以累积高 SPP
图像。不要在 headless 模式中使用 accumulation。

## 透明背景 {#transparent-background}

`--transparent-background=<on|off>`

如果想渲染背景透明的抠图图像，可以使用 `--transparent-background` 实现。

## 景深 {#depth-of-field}

`--depth-of-field=<f-stop,distance,sensor-size,sides,angle>`。

可以用 `--depth-of-field` 选项启用基于 thin-lens model 的简单非针孔相机模拟。
`f-stop` 控制[光圈大小](https://en.wikipedia.org/wiki/F-number)，`distance` 设置到
焦平面的距离，`sensor-size` 设置相机传感器尺寸（默认：0.036），`sides` 设置光圈
形状（0 = 圆形，3 及以上 = 多边形），`angle` 设置多边形光圈的角度。

![常规场景，但使用 `--depth-of-field=0.05,10,0.036,6`。](images/depth_of_field.png)

## 第一次 bounce 强制白色 albedo {#force-white-albedo-for-first-bounce}

`--use-white-albedo-on-first-bounce=<on|off>`

该 flag 面向一个非常具体的用例：去噪研究。可以强制每个材质在第一次交点处的
albedo 为白色，从而观察到达表面的光照，而不受纹理干扰。在后续 bounce 中，材质会
恢复为通常颜色，所以仍然会有 color bleeding。

![常规场景，但使用 `--use-white-albedo-on-first-bounce`。](images/white_albedo.png)

## Up 轴 {#up-axis}

`--up-axis=<x|y|z>`

这会旋转场景，使给定轴指向上方。默认情况下，Y 轴向上。

# 限制 {#limitations}

Tauray 有一些处理得不好的情况。在这些情况下，你可能应该改用其他工具。随着我们
继续实现缺失功能，这个限制列表未来也可能改变。具体包括：

* 不支持 morph target 动画。
* 尚不支持高级材质模型，只支持基本 GGX metallic-roughness + transmission。
* 需要复杂光传输的场景。虽然 ReSTIR 可能可以解决一些 caustics，但它仍远没有
  VCM 等方法鲁棒。

# 结语 {#conclusion}

感谢使用 Tauray。
