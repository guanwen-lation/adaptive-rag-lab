# Adaptive RAG Lab

在 BEIR SciFact 的 5,183 篇文献中检索证据。V2 用两组岭回归预测重排能提高多少分，逐题选择跳过、重排 10 篇或 20 篇。

**[打开在线教学站](https://guanwen-lation.github.io/adaptive-rag-lab/)**　·　[V2 实验报告](V2_REPORT.md)　·　[V2 冻结方案](V2_PROTOCOL.md)　·　[逐题结果](results/v2/holdout.csv)

| V2 内部留出集，176 条查询 | 平均重排篇数 | nDCG@10 | Recall@10 |
| --- | ---: | ---: | ---: |
| 直接融合 RRF | 0 | 0.6772 | 0.8082 |
| 固定 MiniLM 20 | 20 | 0.6538 | 0.7983 |
| V2 按需重排 | 5.51 | 0.6868 | 0.8338 |

V2 比固定 20 少处理 72.4% 的查询文档对。主比较相对直接融合的平均分差为 +0.00964，按文献组重抽样的 95% 区间为 [−0.01206, 0.03347]，尚不能确认稳定提升。V2 没有重用 V1 官方测试分数选参，两个版本的分区和重排器不同。

**V1 历史实验**　300 条官方测试查询上，自适应的 nDCG@10 为 0.6535，固定 20 为 0.6400。配对分差的 95% 区间为 [−0.00074, 0.02784]，包含零。直接使用 RRF 融合达到 0.6809，超过 V1 全部神经重排配置。

[V1 实验报告](REPORT.md)　·　[V1 冻结协议](PROTOCOL.md)　·　[V1 答辩幻灯片](docs/defense.pptx)　·　[第一天练习](docs/day01.md)

## 从哪里开始

- **只想学习**　直接访问教学站，或下载仓库后双击 `docs/index.html`。可浏览 8 课、调整验证集计算成本、手算 BM25，回放 V1 官方测试及 V2 内部留出结果。公开站点上的问答仅回放两道实测示例。
- **在已配置的 Windows 电脑上**　双击 `learn.bat`，等待本机服务打开浏览器。保留命令窗口即可提问。退出按 Ctrl+C。若 8765 端口已有本项目实例，直接访问 [本地页面](http://127.0.0.1:8765/)。
- **只跑标准库版本**　已有 scifact.zip 时，双击 `start.bat` 或分别运行 `python baseline.py`、`python depth.py`。两者会覆盖本地 dev.csv 和 depth.csv，不动 results/。
- **练习顺序**　先讲清 #1241，再手算第二课 D2 的得分，最后解释 #303 为何掉出前十。每课都有独立练习和复试追问。勾选仅在浏览器本地保存。

## 在新机器上复现

参考环境为 Windows x64、Python 3.12、支持 AVX2 的 CPU。默认使用 CPU 与 4 个推理线程，首次需联网访问 PyPI、BEIR 和 Hugging Face。下载约 153 MB 数据及模型，另需 Python 依赖。无需 API 密钥。请遵守原数据与各模型的使用条款。仓库含拟合后的轻量路由参数，外部预训练大文件和原始数据需运行 prepare.py 获取。V1 老用户请重新运行 prepare.py 补齐 MiniLM 重排器。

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

### 运行与复现 V2

单题使用 `--auto`，也可在本地网页选择“V2 自动”。直接使用仓库中的模型即可。想从零重训时，按下面顺序复现，输出会覆盖 results/v2 和 docs/routing.js。不要用留出表现挑选下一版参数。

```powershell
.\.venv\Scripts\python.exe -X utf8 answer.py --auto "How do mitochondria generate energy?"
.\.venv\Scripts\python.exe v2_split.py
.\.venv\Scripts\python.exe v2_collect.py development
.\.venv\Scripts\python.exe v2.py train
.\.venv\Scripts\python.exe v2_collect.py holdout
.\.venv\Scripts\python.exe v2.py holdout
.\.venv\Scripts\python.exe -m unittest -v
```

[router.py](router.py) 实现训练与推理，[v2_split.py](v2_split.py) 按相关文献分组，[v2.py](v2.py) 负责选参和分组置信区间。前两个采集与训练步骤只处理训练和验证样本。V2 沿用双路召回，重排改用 [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)。首次研究冻结于提交 ec16fb5。

### 复现 V1 研究结果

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
