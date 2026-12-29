# ChatGLM + RAG PDF：本地 PDF 片段检索原型

简体中文 | [English](README_EN.md) | [Deutsch](README_DE.md)

一个面向中文 PDF 的本地检索实验项目：从文字版 PDF 提取文本，切分片段，通过 Sentence Transformers 生成向量并使用 FAISS 检索最相关片段。

**目前实现的是检索阶段，而不是完整的 ChatGLM 问答系统。** ChatGLM 答案生成、总结、原文引用定位和 OCR 尚未实现。命令行返回原文片段，不生成答案。

## 项目结构

| 路径 | 用途 |
|---|---|
| [scripts/build_index.py](scripts/build_index.py) | PDF → 分块 → FAISS 索引文件 |
| [scripts/query.py](scripts/query.py) | 读取已建索引，返回排序片段 |
| [pdf_parser.py](src/chatglm_rag/parser/pdf_parser.py) | pdfplumber 文本提取 |
| [faiss_index.py](src/chatglm_rag/index/faiss_index.py) | text2vec-base-chinese 编码、IndexFlatL2 索引 |
| [chatglm_rag.py](src/chatglm_rag/rag/chatglm_rag.py) | 实际 CLI 使用的检索函数 |
| [notebooks/01_prototype.ipynb](notebooks/01_prototype.ipynb) | 早期 PDF 提取示例（失败时有模拟文本），不是已执行的问答 notebook |
| [data/](data/) | 历史 PDF 与 pickle 索引；取证或测试时不使用来源不明的索引 |
| [setup.py](setup.py)、[requirements.txt](requirements.txt) | 早期安装配置，存在下述限制 |

## 快速开始

### 1. 环境与依赖

源码使用 Python 3.10+ 类型注解语法；建议新建隔离环境。原 `requirements.txt` 固定 CUDA 12.8 PyTorch，并把 `--index-url` 放在同一依赖行，该选项在 [pip 规范](https://pip.pypa.io/en/stable/reference/requirements-file-format/#global-options) 中是全局选项，而非单包索引配置；不要直接将此 CUDA 组合视为跨平台安装方案。

从源码运行的建议步骤（完整依赖组合及模型下载未在本次审计中验证）：

```bash
git clone https://github.com/roclee2692/chatglm-rag-pdf.git
cd chatglm-rag-pdf
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
# 先按设备安装 PyTorch（参照官方安装指南），例如：
python -m pip install torch
# 旧版导入路径依赖 LangChain 1.0 之前的接口；需核对具体版本：
python -m pip install pdfplumber "langchain<1" sentence-transformers faiss-cpu
export PYTHONPATH="$PWD/src"
# Windows PowerShell: $env:PYTHONPATH = "$PWD\src"
```

请核对 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 和所选环境的兼容性。这里没有锁定完整依赖，也未验证当前命令组合可以直接安装。

[setup.py](setup.py) 使用 `find_packages(where="src")`，而 parser、index 目录没有 `__init__.py`；实测包发现仅返回 `chatglm_rag` 与 `chatglm_rag.rag`。可编辑安装不等于 wheel 会包含这些子目录；因此这里显式使用源码路径，不声称已验证安装包。

### 2. 建立索引

准备自己有权处理且含文字层的 PDF。显式指定路径，避免脚本中的历史 Windows 绝对路径和默认索引文件。

```bash
python scripts/build_index.py --pdf_path "/path/to/your.pdf" --out_path "data/index/my-document.pkl"
```

### 3. 检索原文片段

```bash
python scripts/query.py --index_path "data/index/my-document.pkl" --question "这篇文档主要讨论什么？"
```

CLI 默认请求五条最相近的片段（不是 ChatGLM 回答），按照 FAISS L2 距离检索。两条命令使用同一默认模型 ID：`shibing624/text2vec-base-chinese`；首次加载可能需要网络下载，本地编码不等于全新环境离线可用。索引没有保存模型版本，建议构建与查询使用相同模型快照；更换模型后重建索引。

## 检索流程与限制

1. pdfplumber 提取有文字的页面，拼接文本；完全无文字时会报错。没有 OCR，也没有页面级引用信息。
2. RecursiveCharacterTextSplitter 默认按 500 字符、75 字符重叠切分。
3. Sentence Transformers 编码为 float32 之后使用 FAISS IndexFlatL2（欧氏距离平方）建立索引。默认模型的 [Sentence Transformers 配置](https://huggingface.co/shibing624/text2vec-base-chinese/blob/main/sentence_bert_config.json) 当前为最大 128 token；500 字符并不等于 500 token，较长片段可能被截断后编码，而返回的仍是完整文本，因此片段尾部可能未参与向量检索。这是源码和配置层面的限制，未测量召回影响。
4. 固定 top_k=5，当总片段数不足五条时，FAISS 可能填充 -1；当前 Python 索引取值会重复末尾片段。不要把重复返回当作独立命中。本次隔离小测试复现了该行为。
5. 实际 CLI 使用 `rag/chatglm_rag.py`；另一个 [search.py](src/chatglm_rag/rag/search.py) 引用了未定义的 HFEmbedder，不是当前 CLI 入口。

## 索引安全与隐私

索引 pickle **包含提取后的原文片段和 FAISS 数据，不仅是向量**。不要公开上传私人 PDF 生成的索引，避免复用来源不明的 pickle。Python pickle 反序列化只能用于可信数据，详见 [Python 官方文档](https://docs.python.org/3/library/pickle.html)。建议在临时目录用自建合成文档测试；此处不对历史样本及索引内容作来源或权利确认。

## 审计与测试状态

- 在 Python 3.12 中用两页自建合成 PDF 验证了实际解析函数能提取文字。
- 使用 FAISS 1.16.1 与**仅测试用的确定性替代编码器**，运行实际索引函数、检索函数及新建合成 pickle 的读写；六块数据 top-5 首位命中，两块数据请求五条时重复末块。
- 未下载或执行真实 text2vec 模型，未加载仓库原有 pickle；未完成完整 CLI、CUDA、wheel 或真实语义相关性验证。
- [tests/test_index.py](tests/test_index.py) 为空，CI 文件仅占位，不能作为测试通过的证据。

## 许可证

仓库根目录 [LICENSE](LICENSE) 为 MIT 许可文本，版权年份和权利人仍是占位符，未在本次文档审计中修改。第三方模型、库、示例 PDF 的许可需分别核对；仓库许可不能代替素材权利确认。
