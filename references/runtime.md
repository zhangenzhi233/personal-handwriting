# 运行公开演示与本地渲染

## 公开演示

在仓库根目录运行 `python tools/verify_showcase.py` 会列出四种方案在留出三遍上的整行宽度和相邻间距误差。`--json` 输出同一组数值和现成样张的绝对路径。公开数据均在 `docs/data`，画册入口是 `docs/index.html`。下载仓库后可直接在浏览器打开画册。

## 连接自己的资料

渲染器读取与第 23 版兼容的资料结构。已有私有项目或完整本地包时，把环境变量指向含有 `work` 的上一级目录。公开仓库提供执行代码，省去了在资料目录放置 Python 源码的要求。

~~~powershell
$env:PERSONAL_INK_PROJECT = 'D:/my-handwriting'
$env:PERSONAL_INK_PYTHON = (Resolve-Path './.venv/Scripts/python.exe').Path
./scripts/write.ps1 -Text '朋友坐在窗边看书。' -Seed 42 -OutputDir './手写稿'
~~~

新环境先准备与机器兼容的 PyTorch、torchvision，再在同一 Python 环境安装 `requirements.txt`。PDF 也可使用独立环境，通过 `PERSONAL_INK_PDF_PYTHON` 指向含 Pillow、reportlab、pypdf 的解释器。模型的出处见[上游说明](../THIRD_PARTY.md)。

| 本地数据 | 用途 |
| --- | --- |
| `work/study/browser-bank.json` 和各轮 `profile.json` | 亲笔变体、基线、相邻字距和标点 |
| `work/round7`、后续配准记录、`work/originals` | 蓝线位置、有效书写范围、实拍光影和透视 |
| `work/model`、本地书写参考 | 内容字表、模型权重、推断尚未采到的汉字 |
| 采样页导出的个人字样 JSON | 用 `-Samples ./字样.json` 在已有笔迹资料上补充或覆盖符号 |

从零采样可参照[制作记录](../docs/process.md)和 `work/` 中的采样、拟合、验证代码。各轮脚本记录了本次实验的坐标、原始输入摘要和人工复核点。换作者或换纸张时要重新测量并生成相应资料。获取上游权重只是其中一步。

## 命令行接口

短句用 `-Text`，长文用 `-TextFile`。`-Pages` 指定页数，`-Seed` 固定同一套数据和依赖下的输出，`-Photos` 可按页指定已标定取景名，`-OutputDir` 选择保存位置。缺省写入当前目录下的“手写稿”。`-Samples` 导入额外的已采字样。所有页校验成功后一起交付。

任意系统均可把 UTF-8 JSON 送入 `python -B -X utf8 scripts/manuscript.py` 的标准输入。将下列内容保存为 `request.json`，在 bash 中执行 `python -B -X utf8 scripts/manuscript.py < request.json`。先设置 `PERSONAL_INK_PROJECT`，或在 JSON 加入 `project`。

~~~json
{"text":"朋友坐在窗边看书。","seed":42}
~~~

重放本仓库的千字稿时，使用 `docs/assets/essay.txt`、标题“一张会响的地图”、两页和种子 `20261201`。同一台机器上，发布代码接入原资料后，两张 PNG 与原成稿逐字节一致，PDF 两页的内嵌图像逐像素一致。PDF 的内部对象名可能随输出目录改变。
