<div align="center">
  <h1><img src="assets/rockmatrix-transparent.png" alt="" width="44" height="44" align="absmiddle" /> EdgeRock</h1>
  <p><strong>恒定显存下的强大推理能力</strong></p>
  <p><a href="https://rockmatrix.ai">rockmatrix.ai</a> &nbsp;·&nbsp; <a href="README.md">English</a> · <b>简体中文</b></p>
  <p>
    <a href="https://arxiv.org/abs/2610.10118"><img src="assets/readme-arxiv.svg" alt="arXiv" height="30" /></a>&nbsp;
    <a href="docs/whitepaper/rock-matrix-whitepaper-zh.pdf"><img src="assets/readme-whitepaper-zh.svg" alt="白皮书" height="30" /></a>
  </p>
  <p>
    <a href="https://huggingface.co/rockmatrix-ai/EdgeRock"><img src="assets/readme-huggingface.svg" alt="Hugging Face" height="30" /></a>&nbsp;
    <a href="https://modelscope.cn/models/rockmatrix/EdgeRock"><img src="assets/readme-modelscope.svg" alt="ModelScope" height="30" /></a>
  </p>
</div>

**强推理，KV 缓存不增长。** EdgeRock 是岩芯矩阵的固定记忆模型系列。首个开源版本 EdgeRock-4B 理解文本和图像，生成文本，用于推理、编程和 Agent 工作流。

递推状态概括上下文，局部注意力处理眼前信息，**记忆岩锚（Rock Memory Anchors，RMA）**保留远处的关键细节。三者共同把历史状态控制在固定容量内，推理越长，历史内存也不增长。同一张 GPU 因而能服务更多请求，让长程生成更省显存、更经济。

- **强数学推理：** AIME 平均 pass@1 达到 **82.9%**，参与评测的有界状态基线中最高为 18.8%。
- **O(1) 历史内存：** 每条序列的注意力 KV 固定为 **72 MiB**，比 Qwen3.5-4B 减少 **99.1%**。
- **更高服务吞吐：** 最佳实测 batch 下，输出吞吐达到 Qwen3.5-4B 的 **6.42 倍**。

[快速开始](#quick-start) · [核心结果](#capability) · [模型目录](#model-directory) · [白皮书](#rock-matrix-whitepaper) · [文档与引用](#documentation)

![EdgeRock-4B：推理能力、恒定 KV 内存与推理效率](assets/hero_capability.png)

*AIME 为 2024–2026 三年平均 pass@1；KV 对比采用 256K 上下文。服务吞吐在单张 Hopper 80GB 上以 32K 输入、32K 输出测得，各模型采用最佳实测 batch；仅统计输出 token，耗时包含预填充。*

<a id="rock-matrix-whitepaper"></a>

## 岩芯矩阵：走向 Ultra-Fast Token

Agent 和软件要随用随生，关键是生成快，而不只是读入需求快。白皮书将三条互相配合的技术路线连在一起：

- **EdgeRock：固定记忆。** 保留文本与图像推理能力，让 KV 缓存不再随上下文增长。
- **DiffusionRock：并行生成。** 一次生成一整块，再用几轮集中修改；从高速文本生成，走向 any-to-any 多模态生成。
- **SiliconRock：模型固化。** 主权重做成电路，固定容量的状态放进片上 SRAM，目标是**单用户每秒百万 token**。

EdgeRock 和 DiffusionRock 可以独立使用，也可以组合。白皮书介绍完整的模型与芯片路线，本仓库提供 EdgeRock 的推理和评测代码。

**阅读白皮书：**[PDF](docs/whitepaper/rock-matrix-whitepaper-zh.pdf) · [官网下载页](https://rockmatrix.ai/research/#whitepaper)

<a id="quick-start"></a>

## 快速开始

| 模型 | 输入模态 | 模型权重 |
| --- | --- | --- |
| **EdgeRock-4B** | 文本、图像 | [Hugging Face](https://huggingface.co/rockmatrix-ai/EdgeRock) · [ModelScope](https://modelscope.cn/models/rockmatrix/EdgeRock) |

```bash
git clone https://github.com/rockmatrix-ai/EdgeRock.git
cd EdgeRock
python -m venv .venv
source .venv/bin/activate
python -m pip install ./wheels/transformers-5.7.0.dev0-py3-none-any.whl -e .
hf download rockmatrix-ai/EdgeRock --local-dir checkpoints/EdgeRock-4B \
  --include '*.safetensors' '*.json' '*.jinja' 'tokenizer*' 'vocab*' 'merges*' \
  --exclude 'evaluation_data/*'
cp config.json configuration_edgerock.py modeling_edgerock.py checkpoints/EdgeRock-4B/
python run.py demo --model checkpoints/EdgeRock-4B \
  --prompt 'Solve 17 × 23, explaining your reasoning.' --max-new-tokens 2048
```

**推荐系统提示词：**

```text
You are a helpful assistant who gives concise, natural replies.
```

**聊天示例**

```python
from run import Engine

messages = [
    {"role": "system", "content": "You are a helpful assistant who gives concise, natural replies."},
    {"role": "user", "content": "我有一碗米饭和两个鸡蛋，能做什么？"},
    {"role": "assistant", "content": "可以做蛋炒饭。"},
    {"role": "user", "content": "我只有一口锅，具体怎么做？"}
]

engine = Engine(model="checkpoints/EdgeRock-4B")
rows, _ = engine.generate([{"messages": messages}], cap=1024)
print(rows[0]["response"])
```

优化推理与服务部署见[推理指南](USAGE.md)。

<a id="model-directory"></a>

## 模型目录

按运行时选择版本，或浏览 [EdgeRock 公开模型合集](https://huggingface.co/collections/hkust-aaron/edgerock-models-and-quantized-releases-6ad672506320a5546779b18c)。各包的安装方法、许可和验证范围见对应模型卡。

### 原版模型与紧凑 PyTorch

| 模型仓库 | 格式 / 运行时 |
| --- | --- |
| [EdgeRock-4B（原版）](https://huggingface.co/rockmatrix-ai/EdgeRock) | BF16 · 文本与图像 |
| [EdgeRock-4B-NF4](https://huggingface.co/rockmatrix-ai/EdgeRock-4B-NF4) | NF4 · 仓库专用加载器 |
| [EdgeRock-4B-INT8](https://huggingface.co/rockmatrix-ai/EdgeRock-4B-INT8) | INT8 · 仓库专用加载器 |
| [EdgeRock-4B-FP8](https://huggingface.co/rockmatrix-ai/EdgeRock-4B-FP8) | FP8 · 仓库专用加载器 |
| [EdgeRock-4B-AWQ](https://huggingface.co/hkust-aaron/EdgeRock-4B-AWQ) | AWQ 4-bit · 仓库内 INT4 GPU 运行时 |
| [EdgeRock-4B-GPTQ](https://huggingface.co/hkust-aaron/EdgeRock-4B-GPTQ) | GPTQ 4-bit · 仓库内 INT4 GPU 运行时 |
| [EdgeRock-4B-NVFP4](https://huggingface.co/hkust-aaron/EdgeRock-4B-NVFP4) | NVFP4 W4A16 · BF16 参考加载 |

紧凑 PyTorch 包已在 Hopper 上验证文本推理；转换检查详见各模型卡。原版模型的评测分数不代表量化包的完整能力或吞吐。

### MLX

| 模型仓库 | 格式 / 运行时 |
| --- | --- |
| [EdgeRock-4B-MLX-8bit](https://huggingface.co/hkust-aaron/EdgeRock-4B-MLX-8bit) | 8-bit · 分组 64 |
| [EdgeRock-4B-MLX-6bit-g64](https://huggingface.co/hkust-aaron/EdgeRock-4B-MLX-6bit-g64) | 6-bit · 分组 64 |
| [EdgeRock-4B-MLX-4bit-g32](https://huggingface.co/hkust-aaron/EdgeRock-4B-MLX-4bit-g32) | 4-bit · 分组 32 |
| [EdgeRock-4B-MLX-4bit-mixed](https://huggingface.co/hkust-aaron/EdgeRock-4B-MLX-4bit-mixed) | 混合 4-bit |

这些包使用仓库内的 EdgeRock MLX 运行时。功能检查在 Linux CUDA 上完成；尚未验证 Apple Metal。

### GGUF 与 ONNX

| 模型仓库 | 格式 / 运行时 |
| --- | --- |
| [EdgeRock-4B-GGUF](https://huggingface.co/hkust-aaron/EdgeRock-4B-GGUF) | 7 种配置 · 专用 EdgeRock 后端 |
| [EdgeRock-4B-ONNX-Q4-g32](https://huggingface.co/hkust-aaron/EdgeRock-4B-ONNX-Q4-g32) | 4-bit · ONNX Runtime CUDA |
| [EdgeRock-4B-ONNX-Q4-CPU-g32](https://huggingface.co/hkust-aaron/EdgeRock-4B-ONNX-Q4-CPU-g32) | 4-bit · ONNX Runtime CPU |
| [EdgeRock-4B-ONNX-Q8](https://huggingface.co/hkust-aaron/EdgeRock-4B-ONNX-Q8) | 8-bit · ONNX Runtime CUDA |

GGUF 需要专用 EdgeRock RMA 后端，不支持直接使用原版 llama.cpp/Ollama；所附原生程序面向 Linux x86-64 Hopper。ONNX 包需使用仓库内管理状态的运行器；尚未验证移动端 ONNX Runtime。

### 移动端开发预览

| 模型仓库 | 格式 / 运行时 |
| --- | --- |
| [EdgeRock-4B-LiteRT-LM-INT8](https://huggingface.co/hkust-aaron/EdgeRock-4B-LiteRT-LM-INT8) | INT8 · LiteRT-LM CPU 预览 |
| [EdgeRock-4B-LiteRT-LM-INT4](https://huggingface.co/hkust-aaron/EdgeRock-4B-LiteRT-LM-INT4) | INT4 · LiteRT-LM CPU 预览 |

面向 Google AI Edge Gallery 的开发预览。完整模型长记忆检查和 Android 真机验证仍在进行中；不包含图像与音频输入。

<a id="capability"></a>

## 模型能力

<a id="strong-reasoning-within-the-bounded-state-class"></a>

### 恒定历史内存下的强大推理

EdgeRock-4B 在恒定显存下实现了强大的数学推理能力：**AIME 2024–2026 的平均 pass@1 为 82.9%**，参与评测的有界状态基线中最强结果为 18.8%。在全部 29 项文本评测中，EdgeRock-4B 在 24 项上领先，等权均分为 **77.2%**，高于 AHN-GDN Qwen2.5 14B 23.8 个百分点。

<details>
<summary>查看全部 17 个有界状态模型</summary>

![有界状态模型能力：17 个模型的全部评测均分与 AIME 均分](assets/bounded_comparison.png)

**有界状态模型对比。** 分数均以百分比表示。29 项均分对各评测等权计算，AIME 对 2024–2026 三个年份等权计算。粗体表示每列最高值，包含并列结果。W2047 表示 Phi-3 Medium 配置的 2,047-token 注意力窗口。

| 模型 | 29 项均分 | AIME 均分 | MATH-500 | MMLU-Pro | LiveCodeBench v6 | IFEval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | **77.2** | **82.9** | **97.5** | **79.8** | **61.6** | **88.0** |
| AHN-GDN Qwen2.5 14B | 53.4 | 11.4 | 80.0 | 63.5 | 32.9 | 77.4 |
| RWKV-7 G1j 13.3B | 52.3 | 18.8 | 77.2 | 47.6 | 30.7 | 77.8 |
| Phi-3 Medium 4K Instruct (W2047) | 45.4 | 2.2 | 49.0 | 54.0 | 19.1 | 61.4 |
| RWKV-7 G1j 7.2B | 43.5 | 8.1 | 64.2 | 46.2 | 21.3 | 66.5 |
| RWKV-7 G1i 7.2B | 42.9 | 9.4 | 68.6 | 44.9 | 18.8 | 53.4 |
| AHN-GDN Qwen2.5 3B | 40.9 | 4.2 | 66.2 | 42.8 | 14.6 | 58.6 |
| RWKV-7 G1j 2.9B | 37.0 | 2.2 | 48.2 | 37.9 | 12.1 | 56.4 |
| RWKV-7 G1i 2.9B | 35.3 | 1.8 | 43.8 | 37.8 | 11.6 | 43.1 |
| QRWKV7 7B Instruct | 32.6 | 0.0 | 41.0 | 23.0 | 12.4 | 59.0 |
| Falcon3-Mamba 7B Instruct | 31.6 | 1.2 | 41.8 | 26.1 | 9.3 | 64.7 |
| RecurrentGemma 9B IT | 29.9 | 0.4 | 22.8 | 13.4 | 7.9 | 39.7 |
| RWKV-7 G1j 1.5B | 28.4 | 1.1 | 31.4 | 16.6 | 6.3 | 46.2 |
| RWKV-7 G1i 1.5B | 27.9 | 0.3 | 28.2 | 13.3 | 7.2 | 37.0 |
| ARWKV-R1 7B | 18.1 | 0.1 | 33.2 | 8.8 | 2.6 | 10.4 |
| xLSTM 7B | 16.0 | 0.0 | 25.0 | 4.6 | 2.2 | 34.0 |
| ARWKV-R1 1.5B | 9.9 | 0.0 | 13.6 | 7.5 | 0.3 | 11.1 |

</details>

<a id="compact-model-comparison"></a>

### 与主流小模型的对比

EdgeRock-4B 在保持**恒定持久历史状态**的同时，具备有竞争力的数学、知识、代码和指令遵循能力。在 29 项文本评测中，有 28 项超过 LFM2.5-2.6B。下表对比模型的历史状态均随序列增长。AIME 为 2024–2026 三个年份的等权均分；粗体表示每列最高值。

| 模型 | AIME | MMLU-Pro | SuperGPQA | GPQA-Diamond | LiveCodeBench v6 | IFEval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | 82.9 | **79.8** | **60.0** | 64.6 | 61.6 | 88.0 |
| Qwen3.5-4B | 86.1 | 77.7 | 52.8 | **77.3** | 75.7 | 89.6 |
| Gemma4-E4B-it | 40.1 | 69.0 | 41.1 | 55.6 | 69.1 | 84.3 |
| Nemotron-3-Nano-4B | 57.1 | 56.8 | 37.4 | 43.4 | 66.4 | 89.5 |
| Phi-4-mini-reasoning | 38.9 | 38.5 | 32.2 | 48.0 | 35.3 | 45.7 |
| MiniCPM5-2B | **87.8** | 65.3 | 40.9 | 67.7 | **83.3** | 86.3 |
| LFM2.5-2.6B | 56.2 | 59.9 | 27.1 | 58.2 | 59.7 | **93.3** |

<a id="backbone-retention"></a>

### 源模型能力保留

在以固定容量历史状态替换全注意力后，EdgeRock-4B 保留了 Qwen3.5-4B 骨干 **96.3%** 的 AIME 平均分。其 MATH-500 准确率为 **97.5%**，并在包括 MMLU-Pro、SuperGPQA、HumanEval 和 MBPP 在内的八项文本评测中超过骨干模型。

<details>
<summary>查看完整能力保持结果</summary>

![架构转换后的能力：EdgeRock-4B 与 Qwen3.5-4B 在全部 29 项文本评测上的对比](assets/backbone_delta.png)

柱形表示 EdgeRock-4B 相对 Qwen3.5-4B 的分数差，单位为百分点，并按差值从高到低排序。表格列出绝对分数，粗体表示每组对比中的较高值。保留比例为 EdgeRock-4B 分数占 Qwen3.5-4B 分数的百分比。

| 评测 | EdgeRock-4B | Qwen3.5-4B | 保留比例（%） |
| --- | ---: | ---: | ---: |
| AIME 2024 | 86.7 | **89.6** | 96.8 |
| AIME 2025 | 77.4 | **80.8** | 95.8 |
| AIME 2026 | 84.6 | **87.9** | 96.2 |
| HMMT Feb 2025 | 71.8 | **74.6** | 96.2 |
| HMMT Nov 2025 | 69.8 | **78.3** | 89.1 |
| HMMT Feb 2026 | 63.6 | **65.9** | 96.5 |
| MATH-500 | 97.5 | **98.0** | 99.5 |
| AIME 三年均分 | 82.9 | **86.1** | 96.3 |

#### 与源模型的完整对比

| 评测 | EdgeRock-4B | Qwen3.5-4B |
| --- | ---: | ---: |
| GSM8K | 94.5 | **94.8** |
| MATH-500 | 97.5 | **98.0** |
| AIME 2024 | 86.7 | **89.6** |
| AIME 2025 | 77.4 | **80.8** |
| AIME 2026 | 84.6 | **87.9** |
| HMMT Feb 2026 | 63.6 | **65.9** |
| MMLU | **88.2** | 85.2 |
| MMLU-Pro | **79.8** | 77.7 |
| MMLU-Redux | **92.0** | 89.8 |
| CMMLU | 73.3 | **83.9** |
| C-Eval | 74.6 | **84.0** |
| GPQA-Diamond | 64.6 | **77.3** |
| SuperGPQA | **60.0** | 52.8 |
| WinoGrande | 77.9 | **87.1** |
| HellaSwag | 64.9 | **80.6** |
| ARC-C | 95.5 | **96.8** |
| ARC-E | 98.0 | **98.4** |
| BBH | 85.4 | **86.2** |
| BBEH | 28.9 | **34.6** |
| HumanEval | **96.7** | 86.0 |
| MBPP | **87.8** | 71.0 |
| LiveCodeBench v6 | 61.6 | **75.7** |
| IFEval | 88.0 | **89.6** |
| IFBench | **65.3** | 60.3 |
| DROP | **77.2** | 76.0 |
| MuSR | 60.4 | **64.9** |
| LogiQA2 | 72.2 | **82.2** |
| HMMT Feb 2025 | 71.8 | **74.6** |
| HMMT Nov 2025 | 69.8 | **78.3** |

</details>

<a id="visual-reasoning"></a>

### 视觉推理

EdgeRock-4B 支持文本与图像推理，视觉评测等权平均准确率达到 **84.9%**，保留了 Qwen3.5-4B 平均准确率的 **95.3%**。

<details>
<summary>查看六项视觉评测与 MME 分数</summary>

下表为六项视觉评测的答案准确率，单位为百分比。保留比例为 EdgeRock-4B 分数除以 Qwen3.5-4B 分数。粗体表示每行较高的准确率。

| 评测 | EdgeRock-4B | Qwen3.5-4B | 保留比例（%） |
| --- | ---: | ---: | ---: |
| MMBench EN | 88.3 | **90.1** | 98.0 |
| MMBench CN | 89.0 | **91.4** | 97.4 |
| POPE | 85.4 | **88.8** | 96.2 |
| MME | 83.0 | **86.8** | 95.6 |
| ChartQA | 83.9 | **90.3** | 92.9 |
| AI2D | 80.0 | **87.0** | 92.0 |
| 等权均分 | 84.9 | **89.1** | 95.3 |

MME 答案准确率与标准 MME 分数反映不同维度的表现。标准 MME 分数单独列于下表。

| MME 指标 | EdgeRock-4B | Qwen3.5-4B |
| --- | ---: | ---: |
| 感知（分） | 1,600.4 | **1,738.3** |
| 认知（分） | 728.2 | **751.8** |
| 总计（分） | 2,328.7 | **2,490.1** |

</details>

<a id="inference-efficiency"></a>

## 推理效率

以下结果均在单张 Hopper 80GB GPU 上测得。

<a id="constant-history-and-gpu-memory"></a>

### 恒定历史状态与显存占用

EdgeRock-4B 的注意力 KV 相对于序列长度保持 **O(1)**。每条序列固定占用 72 MiB，在 256K 上下文下比 Qwen3.5-4B 的全注意力 KV **减少 99.1%**。下表为根据配置计算的 BF16 注意力 KV 容量，不含模型权重与循环状态。

| 模型 | 32K 上下文（MiB） | 64K 上下文（MiB） | 128K 上下文（MiB） | 256K 上下文（MiB） | 历史状态增长 |
| --- | ---: | ---: | ---: | ---: | --- |
| **EdgeRock-4B** | **72** | **72** | **72** | **72** | **O(1)** |
| Qwen3.5-4B | 1,024 | 2,048 | 4,096 | 8,192 | O(N) |

<details>
<summary>显存构成、实测分配与测试设置</summary>

![显存扩展：并发变化及固定 batch 下的输入长度变化](assets/memory_capacity.png)


**批量运行时每条序列的持久历史状态。** 各项容量固定；局部环形缓存保存此前的 1,023 个位置，解码器提供当前 token。

| 组成 | 每序列 MiB |
| --- | ---: |
| 已提交 RMA 锚点 | 32.00 |
| 待提交 RMA 候选 | 8.00 |
| 局部窗口 KV | 31.97 |
| FP16 循环矩阵 | 24.00 |
| 卷积状态 | 1.50 |
| 元数据 | 0.29 |
| **持久历史状态合计** | **97.76** |

实测显存分配包括模型权重、历史状态、输入输出缓冲区和执行工作空间。单请求 128K 输入、128K 输出时，分配峰值为 **16.02 GiB**；batch size 512 的长生成测试中，峰值为 **61.26 GiB**。图中展示了 4K 输入 + 2K 输出下的并发扩展，以及 4K–32K 输入、32K 输出下的显存分配。

**运行性能测试设置。** 1K = 1,024 token。EdgeRock 各配置独立运行三次，单项工作负载结果取中位数；加权 batch 速度汇总 16 种长度组合及三次重复。计时不含模型加载、预热、分词和文本解码。测试使用合成 token，单独进行 256-token 预热，忽略 EOS，temperature 为 1.0、top-k 为 20、top-p 为 0.95、presence penalty 为 1.5。batch 网格中，每个输入提示由八条续写共享，各续写保留独立历史状态。batch size 表示提交的请求数；EdgeRock 维持目标并发，vLLM 则在缓存预算内调度。

以下结果均在单张 **Hopper 80GB GPU** 上获得，使用 BF16 权重与 KV、普通自回归解码，状态驻留 GPU。EdgeRock-4B 在 batch size 为 1 时使用 FP32 GDN 状态，其余 batch 使用 FP16 状态存储，更新计算均保持 FP32；Qwen3.5-4B 使用 FP32 GDN 状态。EdgeRock 将 CUDA Graphs 与融合 BF16 算子结合，并共享原始投影与打包投影的权重存储，消除 4.95 GiB 的重复权重，在保持历史容量不变的情况下支持 batch size 512。

通用后端支持通过 PyTorch 在 CPU 和 CUDA 上运行。Hopper 优化路径需要安装[推理指南](USAGE.md)中列出的额外依赖。**fast** 配置使用 BF16 权重与 KV；batch size 为 1 时使用 FP32 GDN 状态，批量运行时使用 FP16 状态存储，更新计算均保持 FP32，不使用 INT8。

</details>

### 单请求解码与服务吞吐

![长上下文推理：单请求解码与最佳 batch 输出吞吐](assets/runtime_scaling.png)

#### 最佳 batch 服务吞吐

**最佳 batch 服务吞吐：输出长度为 32K。** 表中数值为输出 token/s，括号中为吞吐最高的实测 batch size。分子**仅统计输出 token**，耗时**包含预填充**。在 32K 输入 + 32K 输出下，EdgeRock-4B 的端到端输出吞吐为 Qwen3.5-4B 的 **6.42 倍**。

| 模型 | 4K 输入 | 8K 输入 | 16K 输入 | 32K 输入 |
| --- | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | **12,479** (512) | **12,325** (512) | **12,330** (512) | **12,124** (512) |
| Qwen3.5-4B | 3,103 (64) | 2,853 (64) | 2,472 (64) | 1,889 (64) |
| Gemma 4 E4B | 3,940 (128) | 3,432 (128) | 2,880 (128) | 2,196 (64) |
| MiniCPM5-2B | 3,152 (64) | 2,938 (64) | 2,575 (32) | 2,117 (32) |
| LFM2.5-2.6B | 1,673 (64) | 1,771 (64) | 1,695 (32) | 1,727 (64) |

在这四种工作负载上，EdgeRock-4B 相对 Qwen3.5-4B 的平均吞吐倍数为 **4.94 倍**，相对 LFM2.5-2.6B 为 **7.18 倍**。各模型在每个输入长度下均采用吞吐最高的实测 batch size。

#### 单请求解码

**单请求：128K 输入 + 128K 输出，batch size = 1。** 解码速度不含预填充，从首个输出 token 之后开始统计，包含采样与状态更新。EdgeRock-4B 持续达到 **233.7 token/s**，为 Qwen3.5-4B 的 **1.54 倍**。

| 模型 | 解码 token/s |
| --- | ---: |
| **EdgeRock-4B** | **233.7** |
| Qwen3.5-4B | 151.3 |
| Gemma 4 E4B | 133.8 |
| MiniCPM5-2B | 164.5 |
| LFM2.5-2.6B | 229.6 |

在同为 256K 总长度的 **254K 输入 + 2K 输出**配置下，EdgeRock-4B 的解码速度为 **226.6 token/s**，Qwen3.5-4B 为 133.9 token/s，前者为后者的 **1.69 倍**。

### 并发扩展能力

EdgeRock-4B 在单张 Hopper 80GB 上支持 **512 条长生成序列并发**。跨 16 种输入输出长度组合，加权解码吞吐为 **12,497 token/s**，显存分配峰值为 **61.26 GiB**。

<details>
<summary>并发曲线与完整 batch 测试</summary>

![并发扩展：batch size 32–512 的总解码速度与单序列速度](assets/batch_scaling.png)

在 4K、8K、16K、32K 输入和输出长度构成的全部 16 种组合中，EdgeRock-4B 均支持 **512 条序列并发**。加权解码吞吐为首个 token 之后的输出 token 总数除以总解码时间；单序列速度为总吞吐除以 batch size。显存列报告对应工作负载中的最大值。

| Batch size | 加权解码 token/s | 单序列 token/s | 分配峰值 GiB | 预留峰值 GiB |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 4,128 | 129.0 | 18.94 | 19.49 |
| 64 | 6,685 | 104.5 | 20.16 | 21.80 |
| 128 | 9,049 | 70.7 | 26.74 | 27.92 |
| 256 | 11,231 | 43.9 | 39.90 | 41.77 |
| 320 | 11,074 | 34.6 | 46.49 | 50.69 |
| 384 | 12,099 | 31.5 | 53.06 | 57.27 |
| 512 | **12,497** | 24.4 | 61.26 | 66.97 |

</details>

### 短上下文解码

在 4K 输入、2K 输出下，解码速度从 batch size 1 的 **229.6 token/s** 扩展至 batch size 512 的 **12,481 token/s**，不含预填充。

<details>
<summary>查看短上下文测试</summary>

**4K 输入 + 2K 输出。** 解码速度不含预填充。batch size 为 1–512 时均使用 BF16 权重与 KV；batch size 为 1 时使用 FP32 GDN 状态，其余 batch 使用 FP16 状态存储，更新计算均保持 FP32。

| Batch size | 解码 token/s | 单序列 token/s | 分配峰值 GiB |
| ---: | ---: | ---: | ---: |
| 1 | 230 | 229.6 | 14.27 |
| 2 | 358 | 178.8 | 14.27 |
| 4 | 692 | 172.9 | 14.27 |
| 8 | 1,322 | 165.2 | 14.40 |
| 16 | 2,442 | 152.6 | 15.21 |
| 32 | 4,053 | 126.7 | 16.84 |
| 64 | 6,698 | 104.7 | 20.10 |
| 128 | 9,066 | 70.8 | 26.60 |
| 256 | 11,100 | 43.4 | 39.62 |
| 320 | 11,062 | 34.6 | 46.14 |
| 384 | 12,086 | 31.5 | 52.64 |
| 512 | **12,481** | 24.4 | 60.71 |

</details>

<a id="how-rock-memory-anchors-work"></a>

## RMA 工作原理

**记忆锚点**是一条经学习生成、存放于固定容量记忆库中的键值记录。当原始信息离开局部注意力窗口后，后续查询仍可检索这条记录。写入器决定记录表达的内容，准入机制决定保留哪些记录，检索机制决定已存信息如何参与当前计算。

![EdgeRock-4B 架构：循环状态、滑动窗口注意力和 Rock Memory Anchors](assets/architecture_overview.png)

EdgeRock-4B 改造了 Qwen3.5-4B 骨干中的八层全注意力，同时保留 24 层 Gated DeltaNet 和前馈模块：

```text
[GDN, GDN, GDN, sliding-window attention ∥ RMA] × 8
```

| 历史状态组成 | 作用 | 容量 |
| --- | --- | --- |
| 循环状态 | 概括变化中的上下文 | 固定维度矩阵 |
| 局部注意力 | 处理近期 token 之间的交互 | 1,024 个位置 |
| RMA 锚点库 | 保留可独立检索的远程记录 | 每个 KV 组 1,024 条记录 |
| 待提交候选 | 收集下次准入更新的候选记录 | 256 个位置 |

学习得到的写入器生成专用键值记录。每处理 256 个 token，准入机制在四个 KV 组中分别保留优先级最高的记录。查询读取**已提交**的记忆库，新选中的记录从下一个块开始可见。保留的记录保持独立，内容不被改写。依赖查询的读取与有符号门控将检索信息和局部注意力结合起来。

持久历史状态的各个组成部分都具有固定容量。历史存储相对于序列长度的复杂度为 **O(1)**；在模型与记忆维度固定时，有界历史访问使 N 个输出 token 的生成计算量为 **O(N)**。总显存还包括模型权重、输入输出缓冲区、CUDA Graphs 和工作空间。

<a id="distant-memory-that-reasoning-can-use"></a>

### 远程记忆效果

在 256 段输入长度为 16K–130,000 token 的上下文中，EdgeRock-4B 的远程记忆查询准确率为 **94.1%**，并在 **80.1%** 的上下文中正确回答全部四个问题。评测覆盖精确检索、状态更新、跨文档组合和变量绑定。

<details>
<summary>查看记忆评测与干预结果</summary>

![不同适配阶段及 RMA 开关设置下的远程记忆推理](assets/memory_diagnostic.png)

**适配阶段。** 查询准确率衡量单个答案的正确性；整段上下文成功要求四个答案全部正确。各阶段均使用相同的 256 段上下文、1,024 次查询进行评测。

| 适配阶段 | 查询准确率（%） | 四题全对比例（%） |
| --- | ---: | ---: |
| RMA 适配（M0） | 79.4 | 54.7 |
| 联合适配（R） | **96.1** | **87.9** |
| 监督微调（S） | 93.8 | 82.4 |
| 强化学习（RLVR） | 94.1 | 80.1 |

**RMA 的作用。** 两种设置均保留最终模型的循环骨干和局部注意力。启用全部八个 RMA 模块后，模型恢复了对远程证据的访问。

| 最终模型设置 | 正确查询数 / 总数 | 查询准确率（%） | 四题全对上下文数 / 总数 | 四题全对比例（%） |
| --- | ---: | ---: | ---: | ---: |
| 启用 RMA | **964 / 1,024** | **94.1** | **205 / 256** | **80.1** |
| 关闭 RMA | 4 / 1,024 | 0.4 | 0 / 256 | 0.0 |

**分任务结果。** 每项任务包含 64 段上下文，每段均要求正确回答四个问题。

| 任务 | 四题全对上下文数 / 总数 | 四题全对比例（%） |
| --- | ---: | ---: |
| 精确检索 | 58 / 64 | 90.6 |
| 状态更新理解 | 56 / 64 | 87.5 |
| 跨文档组合 | 57 / 64 | 89.1 |
| 变量绑定 | 34 / 64 | 53.1 |
| 全部任务 | 205 / 256 | 80.1 |

**配对证据变化。** 每对中的两个答案均正确才计为成功。

| 远程证据变化 | 正确配对数 / 总数 | 配对准确率（%） |
| --- | ---: | ---: |
| 答案应改变 | 230 / 256 | 89.8 |
| 答案应保持不变 | 247 / 256 | 96.5 |

</details>

<a id="full-text-benchmark-tables"></a>

## 完整评测结果

下表完整列出全部 29 项文本评测，**每张表均包含 EdgeRock-4B**。分数采用各评测的主要指标，统一为 0–100 标度。**粗体标出各对比列中的最高值，包含并列结果。** 有界状态模型与历史状态随序列增长的模型分别列出。

<details>
<summary>有界状态模型对比：全部 29 项评测</summary>

本组包含 EdgeRock-4B 和 16 个有界状态基线。Phi-3 Medium 使用配置为 2,047 token 的注意力窗口。

#### 数学

| 模型 | GSM8K | MATH-500 | AIME 2024 | AIME 2025 | AIME 2026 | HMMT Feb 2025 | HMMT Nov 2025 | HMMT Feb 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | 94.5 | **97.5** | **86.7** | **77.4** | **84.6** | **71.8** | **69.8** | **63.6** |
| ARWKV-R1 1.5B | 24.8 | 13.6 | 0.0 | 0.0 | 0.0 | 0.4 | 0.8 | 1.1 |
| RWKV-7 G1i 1.5B | 60.3 | 28.2 | 0.0 | 0.4 | 0.4 | 1.7 | 5.0 | 0.0 |
| RWKV-7 G1j 1.5B | 57.2 | 31.4 | 1.2 | 2.1 | 0.0 | 1.7 | 4.2 | 0.0 |
| RWKV-7 G1i 2.9B | 71.7 | 43.8 | 1.7 | 1.7 | 2.1 | 1.7 | 5.0 | 0.8 |
| RWKV-7 G1j 2.9B | 74.1 | 48.2 | 0.4 | 4.6 | 1.7 | 2.1 | 5.0 | 0.4 |
| AHN-GDN Qwen2.5 3B | 83.8 | 66.2 | 7.1 | 2.1 | 3.3 | 2.9 | 6.7 | 4.9 |
| ARWKV-R1 7B | 51.2 | 33.2 | 0.0 | 0.0 | 0.4 | 0.8 | 1.7 | 1.1 |
| Falcon3-Mamba 7B Instruct | 61.4 | 41.8 | 1.7 | 0.8 | 1.2 | 0.8 | 5.4 | 2.7 |
| QRWKV7 7B Instruct | 65.5 | 41.0 | 0.0 | 0.0 | 0.0 | 0.0 | 6.7 | 0.0 |
| xLSTM 7B | 43.4 | 25.0 | 0.0 | 0.0 | 0.0 | 1.7 | 5.0 | 1.5 |
| RWKV-7 G1i 7.2B | 85.1 | 68.6 | 8.8 | 11.7 | 7.9 | 2.1 | 5.0 | 3.4 |
| RWKV-7 G1j 7.2B | 81.8 | 64.2 | 8.3 | 11.2 | 4.6 | 4.2 | 4.2 | 0.8 |
| RecurrentGemma 9B IT | 51.7 | 22.8 | 0.4 | 0.8 | 0.0 | 1.2 | 5.4 | 1.9 |
| RWKV-7 G1j 13.3B | **94.6** | 77.2 | 17.5 | 27.5 | 11.2 | 3.3 | 5.8 | 12.1 |
| AHN-GDN Qwen2.5 14B | 93.6 | 80.0 | 13.8 | 10.0 | 10.4 | 7.5 | 10.0 | 4.9 |
| Phi-3 Medium 4K Instruct | 85.3 | 49.0 | 3.3 | 3.3 | 0.0 | 6.7 | 2.5 | 3.0 |

#### 知识与科学

| 模型 | MMLU | MMLU-Pro | MMLU-Redux | CMMLU | C-Eval | GPQA-Diamond | SuperGPQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | **88.2** | **79.8** | **92.0** | 73.3 | **74.6** | **64.6** | **60.0** |
| ARWKV-R1 1.5B | 17.4 | 7.5 | 17.9 | 15.6 | 15.2 | 13.1 | 5.8 |
| RWKV-7 G1i 1.5B | 49.7 | 13.3 | 55.4 | 33.6 | 33.0 | 26.8 | 17.7 |
| RWKV-7 G1j 1.5B | 49.3 | 16.6 | 53.8 | 35.3 | 33.3 | 26.3 | 16.1 |
| RWKV-7 G1i 2.9B | 63.6 | 37.8 | 63.4 | 36.1 | 32.5 | 26.8 | 21.6 |
| RWKV-7 G1j 2.9B | 64.7 | 37.9 | 58.9 | 37.9 | 36.5 | 31.8 | 21.8 |
| AHN-GDN Qwen2.5 3B | 62.7 | 42.8 | 65.7 | 62.4 | 62.9 | 31.3 | 23.0 |
| ARWKV-R1 7B | 32.3 | 8.8 | 35.2 | 29.0 | 29.0 | 13.1 | 8.8 |
| Falcon3-Mamba 7B Instruct | 57.7 | 26.1 | 64.8 | 33.4 | 35.2 | 20.7 | 12.2 |
| QRWKV7 7B Instruct | 64.6 | 23.0 | 34.1 | 57.7 | 56.0 | 8.6 | 15.4 |
| xLSTM 7B | 19.6 | 4.6 | 37.9 | 16.9 | 19.5 | 12.1 | 5.3 |
| RWKV-7 G1i 7.2B | 69.4 | 44.9 | 73.5 | 49.8 | 51.6 | 30.3 | 25.7 |
| RWKV-7 G1j 7.2B | 67.5 | 46.2 | 72.7 | 50.8 | 48.9 | 36.9 | 25.3 |
| RecurrentGemma 9B IT | 55.5 | 13.4 | 55.0 | 43.4 | 41.7 | 24.7 | 19.5 |
| RWKV-7 G1j 13.3B | 76.7 | 47.6 | 81.8 | 67.4 | 66.3 | 42.4 | 31.8 |
| AHN-GDN Qwen2.5 14B | 77.2 | 63.5 | 83.5 | **75.0** | 74.2 | 40.9 | 35.5 |
| Phi-3 Medium 4K Instruct | 76.3 | 54.0 | 81.4 | 53.3 | 51.3 | 26.8 | 25.6 |

#### 常识与推理

| 模型 | WinoGrande | HellaSwag | ARC-C | ARC-E | BBH | BBEH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | 77.9 | 64.9 | **95.5** | **98.0** | **85.4** | **28.9** |
| ARWKV-R1 1.5B | 31.4 | 7.4 | 19.6 | 22.3 | 9.8 | 1.6 |
| RWKV-7 G1i 1.5B | 46.6 | 33.4 | 68.6 | 83.0 | 27.8 | 4.6 |
| RWKV-7 G1j 1.5B | 49.3 | 24.6 | 66.2 | 80.8 | 31.4 | 5.0 |
| RWKV-7 G1i 2.9B | 57.4 | 62.7 | 81.9 | 92.2 | 30.3 | 4.5 |
| RWKV-7 G1j 2.9B | 58.1 | 65.9 | 83.3 | 91.6 | 39.5 | 6.5 |
| AHN-GDN Qwen2.5 3B | 61.7 | 52.3 | 76.6 | 86.1 | 39.5 | 4.6 |
| ARWKV-R1 7B | 34.4 | 10.0 | 47.4 | 56.8 | 16.6 | 2.4 |
| Falcon3-Mamba 7B Instruct | 57.5 | 38.6 | 74.8 | 87.6 | 32.8 | 3.4 |
| QRWKV7 7B Instruct | 61.8 | 48.0 | 86.3 | 95.4 | 37.4 | 1.9 |
| xLSTM 7B | 28.3 | 7.9 | 25.1 | 28.2 | 12.8 | 3.3 |
| RWKV-7 G1i 7.2B | 60.4 | 70.2 | 84.5 | 94.5 | 38.8 | 7.0 |
| RWKV-7 G1j 7.2B | 59.4 | 71.7 | 83.7 | 94.5 | 41.4 | 7.7 |
| RecurrentGemma 9B IT | 56.4 | 45.8 | 73.3 | 87.2 | 35.5 | 3.2 |
| RWKV-7 G1j 13.3B | 72.1 | **77.4** | 91.8 | 96.3 | 48.7 | 7.7 |
| AHN-GDN Qwen2.5 14B | 74.0 | 67.9 | 91.5 | 94.0 | 52.0 | 5.3 |
| Phi-3 Medium 4K Instruct | **79.6** | 74.0 | 89.8 | 95.3 | 53.3 | 3.1 |

#### 代码与指令遵循

| 模型 | HumanEval | MBPP | LiveCodeBench v6 | IFEval | IFBench |
| --- | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | **96.7** | **87.8** | **61.6** | **88.0** | **65.3** |
| ARWKV-R1 1.5B | 4.3 | 5.4 | 0.3 | 11.1 | 8.3 |
| RWKV-7 G1i 1.5B | 42.1 | 36.6 | 7.2 | 37.0 | 14.7 |
| RWKV-7 G1j 1.5B | 41.5 | 38.6 | 6.3 | 46.2 | 16.0 |
| RWKV-7 G1i 2.9B | 58.5 | 49.2 | 11.6 | 43.1 | 17.0 |
| RWKV-7 G1j 2.9B | 58.5 | 48.2 | 12.1 | 56.4 | 17.3 |
| AHN-GDN Qwen2.5 3B | 67.7 | 49.0 | 14.6 | 58.6 | 26.3 |
| ARWKV-R1 7B | 16.5 | 21.2 | 2.6 | 10.4 | 8.3 |
| Falcon3-Mamba 7B Instruct | 34.1 | 39.2 | 9.3 | 64.7 | 18.7 |
| QRWKV7 7B Instruct | 62.2 | 30.2 | 12.4 | 59.0 | 21.3 |
| xLSTM 7B | 36.6 | 9.2 | 2.2 | 34.0 | 14.7 |
| RWKV-7 G1i 7.2B | 65.2 | 59.0 | 18.8 | 53.4 | 17.7 |
| RWKV-7 G1j 7.2B | 72.6 | 58.0 | 21.3 | 66.5 | 18.3 |
| RecurrentGemma 9B IT | 37.2 | 19.0 | 7.9 | 39.7 | 12.7 |
| RWKV-7 G1j 13.3B | 86.0 | 67.4 | 30.7 | 77.8 | 27.3 |
| AHN-GDN Qwen2.5 14B | 75.6 | 68.6 | 32.9 | 77.4 | 33.3 |
| Phi-3 Medium 4K Instruct | 73.8 | 59.4 | 19.1 | 61.4 | 22.0 |

#### 阅读理解与多步推理

| 模型 | DROP F1 | MuSR | LogiQA2 |
| --- | ---: | ---: | ---: |
| **EdgeRock-4B** | **77.2** | **60.4** | 72.2 |
| ARWKV-R1 1.5B | 5.6 | 8.6 | 17.5 |
| RWKV-7 G1i 1.5B | 23.0 | 19.3 | 38.7 |
| RWKV-7 G1j 1.5B | 24.9 | 29.1 | 36.1 |
| RWKV-7 G1i 2.9B | 24.6 | 31.9 | 47.6 |
| RWKV-7 G1j 2.9B | 30.7 | 34.5 | 45.4 |
| AHN-GDN Qwen2.5 3B | 32.8 | 37.8 | 50.1 |
| ARWKV-R1 7B | 11.1 | 15.4 | 26.8 |
| Falcon3-Mamba 7B Instruct | 19.9 | 29.1 | 41.4 |
| QRWKV7 7B Instruct | 21.2 | 2.6 | 33.2 |
| xLSTM 7B | 29.0 | 19.3 | 20.0 |
| RWKV-7 G1i 7.2B | 33.3 | 49.6 | 53.1 |
| RWKV-7 G1j 7.2B | 34.2 | 48.6 | 56.4 |
| RecurrentGemma 9B IT | 37.1 | 35.2 | 40.2 |
| RWKV-7 G1j 13.3B | 51.5 | 51.4 | 66.6 |
| AHN-GDN Qwen2.5 14B | 66.5 | 56.4 | **72.3** |
| Phi-3 Medium 4K Instruct | 51.5 | 51.1 | 62.7 |

</details>

<details>
<summary>与历史状态随序列增长的模型对比：全部 29 项评测</summary>

EdgeRock-4B 的持久历史状态保持恒定；本组其余 11 个模型的历史状态随序列长度增长。

#### 数学

| 模型 | GSM8K | MATH-500 | AIME 2024 | AIME 2025 | AIME 2026 | HMMT Feb 2025 | HMMT Nov 2025 | HMMT Feb 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | 94.5 | 97.5 | 86.7 | 77.4 | 84.6 | 71.8 | 69.8 | 63.6 |
| Qwen3.5-4B | **94.8** | **98.0** | **89.6** | 80.8 | 87.9 | 74.6 | 78.3 | 65.9 |
| Gemma4-E2B-it | 90.1 | 78.8 | 38.3 | 33.8 | 33.8 | 21.7 | 17.5 | 20.1 |
| MiniCPM5-2B | 93.6 | 97.0 | 87.5 | 85.4 | 90.4 | 76.7 | 74.6 | 63.3 |
| LFM2.5-2.6B | 91.0 | 92.7 | 63.4 | 56.3 | 48.9 | 34.7 | 42.9 | 32.9 |
| Qwen3.5-2B | 87.6 | 86.8 | 41.2 | 34.2 | 35.4 | 26.2 | 23.3 | 25.4 |
| Granite4.2-3B | 93.8 | 97.8 | 85.0 | 78.8 | 82.9 | 75.8 | 72.5 | 59.5 |
| Phi-4-mini-reasoning | 93.6 | 91.6 | 45.4 | 32.5 | 38.8 | 25.0 | 28.7 | 24.6 |
| Gemma4-E4B-it | 91.3 | 88.2 | 42.1 | 40.0 | 38.3 | 25.4 | 32.9 | 28.8 |
| Nemotron-3-Nano-4B | 92.4 | 94.8 | 60.8 | 56.7 | 53.8 | 40.0 | 47.1 | 36.4 |
| Granite4.2-8B | 94.4 | **98.0** | 88.3 | **87.9** | **91.7** | **81.7** | **86.7** | **73.9** |
| MiniCPM4.1-8B | 93.6 | 96.4 | 77.1 | 70.0 | 70.8 | 58.3 | 59.6 | 49.2 |

#### 知识与科学

| 模型 | MMLU | MMLU-Pro | MMLU-Redux | CMMLU | C-Eval | GPQA-Diamond | SuperGPQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | **88.2** | **79.8** | **92.0** | 73.3 | 74.6 | 64.6 | **60.0** |
| Qwen3.5-4B | 85.2 | 77.7 | 89.8 | **83.9** | **84.0** | **77.3** | 52.8 |
| Gemma4-E2B-it | 72.2 | 47.0 | 78.2 | 60.2 | 61.2 | 46.5 | 34.1 |
| MiniCPM5-2B | 79.6 | 65.3 | 85.3 | 79.2 | 78.3 | 67.7 | 40.9 |
| LFM2.5-2.6B | 75.3 | 59.9 | 81.7 | 57.2 | 59.5 | 58.2 | 27.1 |
| Qwen3.5-2B | 72.5 | 62.8 | 79.5 | 68.2 | 68.7 | 54.5 | 39.3 |
| Granite4.2-3B | 77.2 | 66.4 | 81.6 | 59.1 | 60.8 | 58.6 | 39.5 |
| Phi-4-mini-reasoning | 77.5 | 38.5 | 78.3 | 45.3 | 42.4 | 48.0 | 32.2 |
| Gemma4-E4B-it | 81.2 | 69.0 | 86.4 | 68.7 | 68.6 | 55.6 | 41.1 |
| Nemotron-3-Nano-4B | 75.8 | 56.8 | 81.5 | 54.6 | 56.4 | 43.4 | 37.4 |
| Granite4.2-8B | 78.6 | 72.0 | 86.3 | 55.1 | 58.4 | 61.6 | 45.7 |
| MiniCPM4.1-8B | 82.7 | 67.0 | 87.8 | 80.2 | 79.0 | 51.5 | 40.6 |

#### 常识与推理

| 模型 | WinoGrande | HellaSwag | ARC-C | ARC-E | BBH | BBEH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | 77.9 | 64.9 | 95.5 | 98.0 | 85.4 | 28.9 |
| Qwen3.5-4B | **87.1** | **80.6** | **96.8** | **98.4** | 86.2 | **34.6** |
| Gemma4-E2B-it | 63.2 | 50.9 | 89.2 | 94.8 | 80.3 | 11.6 |
| MiniCPM5-2B | 69.8 | 52.2 | 91.9 | 97.0 | 82.1 | 25.4 |
| LFM2.5-2.6B | 67.9 | 40.7 | 91.6 | 96.5 | 76.7 | 13.1 |
| Qwen3.5-2B | 71.5 | 59.3 | 91.4 | 95.5 | 79.1 | 14.9 |
| Granite4.2-3B | 74.0 | 67.4 | 92.4 | 97.1 | 85.5 | 24.5 |
| Phi-4-mini-reasoning | 75.8 | 62.6 | 90.2 | 94.4 | 72.5 | 12.9 |
| Gemma4-E4B-it | 76.5 | 53.5 | 94.3 | 97.7 | 84.1 | 17.4 |
| Nemotron-3-Nano-4B | 65.6 | 46.3 | 91.9 | 96.7 | 79.3 | 10.8 |
| Granite4.2-8B | 76.2 | 63.1 | 90.9 | 94.6 | **88.9** | 31.5 |
| MiniCPM4.1-8B | 78.2 | 49.8 | 93.4 | 97.4 | 86.6 | 14.0 |

#### 代码与指令遵循

| 模型 | HumanEval | MBPP | LiveCodeBench v6 | IFEval | IFBench |
| --- | ---: | ---: | ---: | ---: | ---: |
| **EdgeRock-4B** | 96.7 | 87.8 | 61.6 | 88.0 | 65.3 |
| Qwen3.5-4B | 86.0 | 71.0 | 75.7 | 89.6 | 60.3 |
| Gemma4-E2B-it | 90.9 | 79.6 | 59.6 | 82.4 | 29.0 |
| MiniCPM5-2B | 97.6 | 94.8 | 83.3 | 86.3 | 64.0 |
| LFM2.5-2.6B | 92.9 | 73.6 | 59.7 | 93.3 | 56.2 |
| Qwen3.5-2B | 54.9 | 35.4 | 25.0 | 81.5 | 43.7 |
| Granite4.2-3B | 97.0 | 92.6 | 75.9 | 92.2 | 74.3 |
| Phi-4-mini-reasoning | 79.9 | 64.0 | 35.3 | 45.7 | 14.3 |
| Gemma4-E4B-it | 93.9 | 79.2 | 69.1 | 84.3 | 34.7 |
| Nemotron-3-Nano-4B | 90.9 | 72.2 | 66.4 | 89.5 | 57.7 |
| Granite4.2-8B | 96.3 | **95.4** | **85.6** | **94.6** | **77.0** |
| MiniCPM4.1-8B | **98.2** | 92.2 | 70.4 | 73.4 | 23.7 |

#### 阅读理解与多步推理

| 模型 | DROP F1 | MuSR | LogiQA2 |
| --- | ---: | ---: | ---: |
| **EdgeRock-4B** | 77.2 | 60.4 | 72.2 |
| Qwen3.5-4B | 76.0 | 64.9 | **82.2** |
| Gemma4-E2B-it | 72.9 | 58.9 | 59.4 |
| MiniCPM5-2B | 76.0 | **65.3** | 73.7 |
| LFM2.5-2.6B | 72.3 | 60.4 | 63.2 |
| Qwen3.5-2B | 73.7 | 61.3 | 66.3 |
| Granite4.2-3B | **83.7** | 65.1 | 69.5 |
| Phi-4-mini-reasoning | 50.6 | 56.7 | 58.5 |
| Gemma4-E4B-it | 72.9 | 62.2 | 72.6 |
| Nemotron-3-Nano-4B | 72.6 | 58.2 | 67.9 |
| Granite4.2-8B | 76.9 | 62.4 | 73.8 |
| MiniCPM4.1-8B | 78.3 | 64.5 | 75.7 |

</details>

<details>
<summary>能力评测设置</summary>

大多数任务报告准确率，DROP 在 29 项均分中使用 F1。先按照各评测要求汇总学科或子任务，再对评测等权计算均分。AIME 在各年份内汇总回答结果，随后对三个年份等权平均。不同模型和评测的重复次数有所不同。

EdgeRock 文本评测使用 temperature 0.6、top-p 0.95、top-k 20、presence penalty 0、seed 20260923，最大回答长度为 131,072 token。题目少于 100 道的评测，每题独立生成 64 条回答；100–10,000 道时生成 16 条；超过 10,000 道时生成 1 条。视觉与记忆评测使用参考计算路径。验证与判分细节见技术报告附录 A。

</details>

<a id="documentation"></a>

## 文档与资源

- [USAGE.md](USAGE.md)：安装、生成、服务部署与评测命令。
- [docs/runtime.md](docs/runtime.md)：计算精度、优化执行路径和复现条件。
- [docs/results.md](docs/results.md)：有界状态模型、小型模型、源模型与视觉评测结果。
- [技术报告](docs/report/EdgeRock_Technical_Report_zh-CN.pdf)。
- [岩芯矩阵技术白皮书](docs/whitepaper/rock-matrix-whitepaper-zh.pdf)（2026 年 10 月）。
- [docs/report/latex/main.tex](docs/report/latex/main.tex)：技术报告源码及原始图表。
- `runtime/`：推理、模型实现、优化算子、评测与判分。
- [llms.txt](llms.txt)：模型定义、结果与推理文档的简明导航。

<a id="frequently-asked-questions"></a>

<details>
<summary>常见问题</summary>

### EdgeRock-4B 是什么？

EdgeRock-4B 是 ROCK MATRIX 首个开源的 4B 多模态推理模型，支持文本与图像推理，持久历史状态容量恒定。[模型权重](https://huggingface.co/rockmatrix-ai/EdgeRock)与[推理代码](USAGE.md)均已开放。

### O(1) 内存中，哪些部分保持恒定？

批量运行时，EdgeRock-4B 每条序列的持久历史状态为 **97.76 MiB**，包括注意力 KV 和循环状态，不随序列长度增长。GPU 总显存还包含模型权重与执行缓冲区，并随并发数变化。

### RMA 为滑动窗口注意力补充了什么？

滑动窗口注意力读取近期 token。RMA 将选中的远程信息保留为可单独检索的键值记录，使模型在固定容量记忆库内，仍能直接访问局部窗口之外的信息。

### 运行需要量化或投机解码吗？

报告中的推理采用**未量化的 BF16 权重与 KV**、FP32 GDN 更新和普通自回归解码。GDN 状态在 batch size 为 1 时以 FP32 存储，其余 batch 使用 FP16。固定容量的历史状态节省内存，CUDA Graphs 与算子融合加速执行。详见[运行配置](docs/runtime.md)。

</details>

<a id="citation"></a>

## 引用

```bibtex
@techreport{edgerock2026,
  title = {EdgeRock: Strong Reasoning at Constant Memory},
  author = {Ji, Huishan and Zhang, Weiming and Ye, Qirui and Xu, Jinchao and Guo, Yike and Xu, Hua},
  institution = {Rock Matrix},
  year = {2026},
  eprint = {2610.10118},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2610.10118}
}
```

<a id="license"></a>

## 许可

运行时代码采用 [Apache-2.0](LICENSE) 许可。模型权重遵循[模型许可](MODEL_LICENSE)。归属说明和第三方条款见 [NOTICE](NOTICE)。
