# Adaptive RAG Lab

在 BEIR SciFact 的 5,183 篇文献中检索证据。平均每题只能重新阅读 20 篇候选时，按两路检索结果的分歧分配深度，能否提高前十名的排序质量？

**研究结论**　300 条官方测试查询上，自适应的 nDCG@10 为 0.6535，固定 20 为 0.6400。配对分差的 95% 区间为 [−0.00074, 0.02784]，包含零。直接使用 RRF 融合达到 0.6809，超过本次全部神经重排配置。单数据集、单重排模型，不能推断普遍效果。

[实验报告](REPORT.md)　·　[冻结协议](PROTOCOL.md)　·　[中文课程](docs/index.html)　·　[答辩幻灯片](docs/defense.pptx)　·　[第一天练习](docs/day01.md)

## 从哪里开始

- **只想学习**　下载或克隆整个仓库，双击 `docs/index.html`。无需安装环境即可浏览 6 课、切换预算、手算 BM25、逐题查看 300 道测试题。GitHub 文件预览只显示 HTML 源代码。
- **在已配置的 Windows 电脑上**　双击 `learn.bat`，等待本机服务打开浏览器。保留命令窗口即可提问。退出按 Ctrl+C。若 8765 端口已有本项目实例，直接访问 [本地页面](http://127.0.0.1:8765/)。
- **只跑标准库版本**　已有 scifact.zip 时，双击 `start.bat` 或分别运行 `python baseline.py`、`python depth.py`。两者会覆盖本地 dev.csv 和 depth.csv，不动 results/。
- **练习顺序**　先讲清 #1241，再手算第二课 D2 的得分，最后解释 #303 为何掉出前十。每课都有独立练习和复试追问。勾选仅在浏览器本地保存。

## 在新机器上复现

参考环境为 Windows x64、Python 3.12、支持 AVX2 的 CPU。默认使用 CPU 与 4 个推理线程，首次需联网访问 PyPI、BEIR 和 Hugging Face。下载约 124 MB 数据及模型，另需 Python 依赖。无需 API 密钥。请遵守原数据与各模型的使用条款。权重、原始数据、用户记录和环境均未入库。

在仓库根目录打开 PowerShell，使用单独的 Python 3.12 环境。系统 Python 3.15 无需卸载。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare.py
.\.venv\Scripts\python.exe neural.py
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe serve.py --open
```

在 Linux x86-64 上使用 `python3.12 -m venv .venv`，下文解释器换成 `.venv/bin/python`。本项目实测环境为 Windows。若 8765 被其他服务占用，加 `--port 8766`。

### 复现研究结果

以下命令会更新相应 results 文件。先保留已有 Git 版本。仅在复现已冻结方案时调用 test，任何新策略先在训练池和验证集开发。

```powershell
.\.venv\Scripts\python.exe prepare.py --offline
.\.venv\Scripts\python.exe experiment.py dev
.\.venv\Scripts\python.exe experiment.py test
.\.venv\Scripts\python.exe lessons.py
.\.venv\Scripts\python.exe -m unittest -v
```

`--offline` 逐个核验 SHA-256。第一次运行自动构建向量库。实验保存本地 .cache/dev.json 和 .cache/test.json，追加 `--replay` 可重算指标而跳过神经推理。更换模型、语料、文本处理方式或批大小时请先将 .cache 改名备份，重建索引及缓存。教学数据随 lessons.py 更新，报告文字、示例和 PPT 记录首轮结果，换实验后需重新核对。不同 CPU、线程和库版本可能导致细微数值和排序差异。计时随系统负载变化。

### 运行问答示例

```powershell
.\.venv\Scripts\python.exe -X utf8 answer.py "What is the primary energy-generating system in most eukaryotic cells?" --depth 20
.\.venv\Scripts\python.exe -X utf8 answer.py --batch examples.txt
```

示例只将重排第一篇的开头片段送入生成器，同时展示备选文献编号。问答为英文研究演示，逐字匹配不能证明答案正确。单题使用指定的固定深度。批量模式每行一个英文问题，非空行数为 3 的正整数倍，以非空行序号作为编号。先分配再实际运行相应篇数的神经重排，每 3 题总计 60 对。示例题来自教学演示，不参与结果表评分。

## 文件导航

| 文件 | 从这个函数读起 | 负责的工作 |
| --- | --- | --- |
| [baseline.py](baseline.py) | BM25.search、metrics | 倒排索引、词频饱和、指标 |
| [prepare.py](prepare.py) | prepare | 下载固定版本并核验哈希 |
| [neural.py](neural.py) | Pipeline.retrieve、score | 向量召回、RRF 融合与交叉编码 |
| [experiment.py](experiment.py) | allocate、summarize、bootstrap | 预算、对照、置信区间 |
| [answer.py](answer.py) | Demo.ask | 问题、证据、逐词生成 |
| [serve.py](serve.py) | Handler.do_POST | 本机网页和推理接口 |
| [results/](results/) | dev/test 的 JSON 与 CSV | 汇总、逐题排名和分数 |
| [test_rag.py](test_rag.py) | UnitTests | 分区、指标、预算与页面一致性 |

## 数据、模型和方法来源

- [SciFact 原论文](https://aclanthology.org/2020.emnlp-main.609/)讨论科学论断核验。[BEIR 版本](https://huggingface.co/datasets/BeIR/scifact)提供这里用的文档相关性标注，无法直接给生成答案判真伪。
- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 生成 384 维向量。[TinyBERT](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2) 给查询文档对评分。[FLAN-T5-small 的 ONNX 版本](https://huggingface.co/Xenova/flan-t5-small) 负责生成。均采用发布者提供的预训练权重，本项目未微调。
- [Cormack 等，SIGIR 2009](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) 提出倒数排名融合。[Meng 等，2024](https://arxiv.org/abs/2404.18185)研究检索后、重排前的候选截断。本实验用小模型和交集启发式检验预算分配，没有复刻论文全部设置，也不主张发明了动态截断。
- [Lewis 等，2020](https://arxiv.org/abs/2005.11401)讨论检索增强生成。本仓库采用分阶段推理，未联合训练检索器与生成器。

项目包含 AI 协助实现的代码与教学材料。研究讨论请注明数据分区、模型、配置与实测结果，并区分个人已完成的工作和工具协助部分。
