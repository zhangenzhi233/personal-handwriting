---
name: personal-handwriting
description: 用个人笔迹生成中文短句、算式和多页信纸 PDF，展示五遍实写对照。用户提供手写照片及誊抄底稿时，可逐页逐行核对转录、标点和疑难字。
---

# 个人中文笔迹

**看效果或研究结果**。从技能根目录运行下列命令。它返回公开画册、两张成稿、PDF 和逐项复算的盲测结果，用其中的文件路径交付即可。此操作只需 Python 3.10 或更高版本。

~~~shell
python tools/verify_showcase.py --json
~~~

**生成指定文字**。渲染需要本地配置好的个人笔迹资料。通过 `-ProjectRoot` 或环境变量 `PERSONAL_INK_PROJECT` 指定包含 `work` 的资料目录。保留用户原文和标点。用户请你写文章时先完成正文。长文存为 UTF-8 文本，一段一行。

~~~powershell
./scripts/write.ps1 -Text '朋友坐在窗边看书，我抬头看了看时间。' -Seed 42
./scripts/write.ps1 -TextFile './正文.txt' -Title '一张会响的地图' -Pages 2
~~~

成功时从返回的 JSON 取 `images`、`preview` 和 `pdf`。正文汉字数在 `body_han`，本次推写的不同字数在 `inferred_types`，每页所用取景和逐行原文在 `layout`。把输出说明为个人笔迹生成样张。

遇到缺资料、缺字符或页数装不下时，把脚本报出的具体项目告诉用户。手头只有公开仓库时，可以直接交付《一张会响的地图》的现成演示。需要新的正文则需接入本地资料。传入符号采样、指定照片、Linux/macOS 调用与重放步骤见[运行说明](references/runtime.md)。

**核对誊抄手稿**。用户补充底稿出处或要求核对字样时，使用 `scripts/compare_copy.py` 对齐底稿和按照片整理的逐行转录，再按页、行、列回看墨迹。照片中确实增写、略写或涂改的地方按纸面记录。[命令与两行示例](references/copy-source.md)
