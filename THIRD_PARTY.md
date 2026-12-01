# 上游与署名

本项目的生字推写基于 Gang Dai 等人的论文 *Disentangling Writer and Character Styles for Handwriting Generation*（CVPR 2023）。上游仓库提供论文、数据说明和模型下载入口。[SDT 官方仓库](https://github.com/dailenson/SDT)

`work/model/sdt.py` 沿用了 handnote 对 SDT 的 PyTorch 整理版本。本项目的本地推理路径支持按生成结束状态提前停止。公开源码保留了原文件中的版权声明。handnote 的参照版本为 `966d66ad4ba0689083d1972a0954ae99e376ebfa`。[固定版本源码](https://github.com/zh271/handnote/blob/966d66ad4ba0689083d1972a0954ae99e376ebfa/handnote/model/sdt.py) · [SDT 的 MIT 文本](third_party/SDT-LICENSE.txt) · [handnote 的 MIT 文本](third_party/handnote-LICENSE.txt)

本项目贡献涵盖手稿采样与校对、字形和字距建模、算式上下文、实拍纸面配准、多页排版、实验对照和 Agent Skill。发布范围包括项目代码、有限的对照样张、成稿和测量数据。作者保存在本机的全量手稿、个人字库与上游模型权重由各自的来源管理。
