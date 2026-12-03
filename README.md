# 个人中文笔迹实验

输入一篇文章，在两张蓝线信纸上排出一个人的笔迹。这个项目从一句“小车停在白线前”开始。每次先生成并封存预测，再请同一位书写者自然写五遍，拿实写检查字形、字距和停顿。这里保留了校准前后的样子，也保留了改得不理想的例子。

**[打开在线对照画册](https://zhangenzhi233.github.io/personal-handwriting/)**　·　[下载双页 A4 PDF](docs/assets/manuscript.pdf)　·　[阅读制作记录](docs/process.md)　·　[使用 Agent Skill](SKILL.md)

[![《一张会响的地图》两页生成信纸，分别呈现两次真实取景的透视与光影](docs/assets/preview.jpg)](docs/assets/manuscript.pdf)

*《一张会响的地图》为原创演示散文，正文恰好 1000 个汉字。第一页 499 字、18 行（含标题），第二页 501 字、17 行。点击页图可以放大看字。* [第一页原尺寸图](docs/assets/page-01.png) · [第二页原尺寸图](docs/assets/page-02.png) · [文字稿](docs/assets/essay.txt)

## 写出来有多接近

在第十三轮，测试句为“我看了看时间，朋友还在窗边看书。”书写者的五遍行宽依次为 **466、462、466、471、473** 个纸面像素。只用前两遍调整，同后三遍比较。每种方案都保留同一组对照。

| 生成方案 | 预测行宽 | 整行宽度平均绝对误差 | 35 处相邻间距平均绝对误差 |
| --- | ---: | ---: | ---: |
| 动笔前的封存预测 | 521 | 51 | 4.00 |
| 只换字形 | 506 | 36 | 4.00 |
| 只调字距 | 488 | 18 | 2.97 |
| 同时校准字形和字距 | 480 | 10 | 2.89 |

单位是透视校正后的纸面像素。这一句里，只调字距就使行宽误差从 51 降到 18。即使两项都调，逗号前“间”的右缘到“朋”的左缘仍预测为 30，留出的三遍实写只有 25、18、15。[查看逐遍测量值](docs/data/round13.json)

![动笔前、只换字形、只调字距、同时校准，以及五遍亲笔的等比例整行对照](docs/assets/chinese-holdout.png)

## 制作过程

| 当时遇到的问题 | 怎样处理 | 看实物 |
| --- | --- | --- |
| “小”的右点容易切给“车” | 回到五遍原图局部，逐笔核对分割归属，同时保留“车”向左伸出的长横 | [原图局部、分割和单字](docs/assets/segmentation.png) |
| 三页书评里，哪些字是抄写时改的，哪些是后来转录读错的？ | 用课程誊抄底稿逐行定位，再回看照片。订正了三处旧转录，保留了副标题末尾手写的“书评” | [底稿与纸面局部](docs/assets/copy-source.png) · [复核方法与可运行示例](references/copy-source.md) |
| 新字能不能带出个人笔迹 | 先用 SDT 推写“桥、边、方、有、信、号”，收到五遍原稿后对照并校准 | [六字逐列对照](docs/assets/new-characters.png) |
| 单写符号与写进算式时大小、留白不同 | 从孤立符号进入两道连续算式，再比较集合式、百分号和换序概率式 | [孤立符号](docs/assets/operators.png) · [两道算式](docs/assets/expressions.png) · [集合式](docs/assets/sets.png) · [百分数](docs/assets/percent.png) · [概率式](docs/assets/probabilities.png) |
| 两页信纸曾有相同的背景 | 用同款信纸的 10 次实拍测量蓝线、透视和光照。成稿两页分别取自不同拍摄视角，顶部纸线向右下倾 1.39°、3.27° | [双页成稿](docs/assets/preview.jpg) · [取景测量摘要](docs/data/results.json) |
| 换小模型调用时容易丢正文、截字或弄错页数 | 把原文、页数和种子交给一个脚本，脚本负责换行、取景、验页和导出 | [技能入口](SKILL.md) · [排版器](scripts/ink_layout.py) |

算式也揭示了局部改善的代价。两道算式在 48 处间距上的平均绝对误差从 4.19 降到 3.04 像素，整行宽度误差却从 6.50 升到 6.83。换序概率式中，两组表达式之间的留白更接近实写，整行宽度的误差也更大了。[更多对照与局限](docs/process.md)

## 能运行什么

**看样张、复算结果**只需 Python 3.10 或更高版本，从仓库根目录执行。下载后直接打开 `docs/index.html` 也可以离线放大样张、切换实验方案。

~~~shell
python tools/verify_showcase.py
~~~

**核对已有誊抄稿**也只需 Python 标准库。以下命令比对书评的两行节选，返回每处差异在底稿和纸面转录里的位置。换成自己的两个 UTF-8 文件即可使用。

~~~shell
python scripts/compare_copy.py --reference examples/copy-source/draft.txt --transcript examples/copy-source/transcript.txt --output comparison.json
~~~

**生成新原文**需要在本机接入与第 23 版兼容的个人笔迹资料。渲染流程会调用个人字样、上下文间距、SDT 和已标定的信纸取景。完整个人字库与手稿原照由书写者本地保存。公开仓库提供代码、测量值、对照图与生成成稿。[运行环境与数据目录](references/runtime.md)

~~~powershell
./scripts/write.ps1 -ProjectRoot 'D:/my-handwriting' -TextFile './docs/assets/essay.txt' -Title '一张会响的地图' -Pages 2 -Seed 20261201
~~~

第 23 版的离线记录包含 **335 个不同的亲笔汉字**。模型内容字表有 **6763 字**，千字演示用到 **176 个需要推写的不同字**。当前已在同机用发布源码和原资料逐字节重放两张 PNG。换一位作者、任意新字的相似程度，以及不同小模型自动选中技能的成功率，仍待独立检验。

**源码入口**　[切字与笔画归属](work/round2_extract.py) · [第十三轮留出评分](work/round13_study.py) · [字距和墨迹排放](work/generate_text.py) · [实拍取景合成](work/capture_paper.py) · [本地渲染](scripts/manuscript.py) · [第三方工作与署名](THIRD_PARTY.md)
