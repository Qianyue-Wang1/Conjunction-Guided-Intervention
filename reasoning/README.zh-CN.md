# 交互式推理

[English](README.md)

在项目根目录下使用 Bash 执行以下命令。自动反馈模式使用三个终端，分别运行目标模型、Judge 和推理客户端。每个终端都应激活相应的 Python 环境。

## 1. 准备目标模型（Backbone）

本仓库不提供训练好的权重。推理时请使用 **DeepSeek-R1-Distill-Qwen-7B**、扩展后的分词器和交互式 GRPO 训练得到的 LoRA 适配器。

- 已有合并后的完整模型时，直接跳到第 3 节配置模型路径。
- 从原始基座开始时，先按[训练指南第 2 节](../training/README.zh-CN.md#2-添加反馈标记)运行 [prepare_tokens.py](../training/prepare_tokens.py)。该步骤将 `<reasoning_feedback>` 和 `</reasoning_feedback>` 分别注册为单个 token，ID 为 151665 和 151666。随后按[训练指南第 5 节](../training/README.zh-CN.md#5-配置并启动训练)训练适配器。

在支持 vLLM 的推理环境中安装依赖。

    python -m pip install -r requirements.txt

## 2. 设置暂停条件

[run.py](run.py) 中的 `STOPS` 默认包含以下六个区分大小写的字符串。

    ["\n\nWait", "Wait", "wait", "But wait", "alternative", "Alternative"]

这些字符串用于 vLLM 的 `stop` 参数，无需加入词表。两个反馈标记用于界定插入的反馈内容。如需调整暂停条件，请直接修改 [run.py](run.py) 中的 `STOPS`。

## 3. 启动目标模型（终端 1）

下方命令使用 [paper.json](../training/paper.json) 中的默认训练输出目录 `training/trained_lora_adapter/paper`。若训练时更改了输出目录，请将 `--adapter` 或 `LORA_PATH` 指向实际保存的适配器目录。

### 方式一：加载已合并的模型

若已有合并模型，直接运行下方启动命令。若需合并自己训练得到的适配器，请在训练环境中按[训练指南第 6 节](../training/README.zh-CN.md#6-合并-lora-权重)运行 [merge_lora.py](../training/merge_lora.py)，并指定适配器路径。

    python training/merge_lora.py --adapter training/trained_lora_adapter/paper

在推理环境中启动服务。合并模型已包含 LoRA 权重，取消设置 `LORA_PATH` 可避免重复加载。

    export MODEL_PATH="$PWD/training/merged_model"
    unset LORA_PATH
    CUDA_VISIBLE_DEVICES=0 python -m reasoning.server

### 方式二：运行时加载 LoRA

保留基座和适配器两个目录时，改用以下命令启动同一个服务。

    export MODEL_PATH="$PWD/training/updated_model"
    export LORA_PATH="$PWD/training/trained_lora_adapter/paper"
    python training/check_adapter.py "$LORA_PATH"
    CUDA_VISIBLE_DEVICES=0 python -m reasoning.server

[目标模型服务](server.py) 在 `http://127.0.0.1:7107/generate` 接收请求。采样温度为 0.6，`top_p` 为 0.95。上下文窗口为 8192 个 token，包含提示词、生成内容和反馈。保持服务运行。

## 4. 部署 Judge（终端 2）

使用 **Qwen2.5-72B-Instruct** 评估尚未完成的推理。已部署兼容服务时可直接复用。下面的同机示例将 GPU 0 留给目标模型，GPU 1 至 4 共同加载一份 Judge。请按可用显存调整设备编号和张量并行度。

    CUDA_VISIBLE_DEVICES=1,2,3,4 vllm serve Qwen/Qwen2.5-72B-Instruct \
      --served-model-name judge --tensor-parallel-size 4 --max-model-len 32768 \
      --host 127.0.0.1 --port 7022

Judge 根据[评估提示词](../prompts/judge.json)判断当前推理是否完整、是否需要继续、局部修正或更换思路。客户端使用[反馈模板](../prompts/feedback3.json)构造反馈。判定完整后，目标模型再生成一段最终回答。

## 5. 运行推理（终端 3）

等待两个服务加载完成。[示例输入](../examples/questions.jsonl) 采用 JSONL 格式，每行一个 JSON 对象，必填字段为 `question`。其他字段会保留在结果中。

    {"question":"What is 17 times 23?"}

自动反馈模式下，`JUDGE_MODEL` 必须与 `--served-model-name` 一致。以下地址和名称也是[客户端默认值](../configs/settings.py)。

    export TARGET_URL=http://127.0.0.1:7107/generate
    export JUDGE_URL=http://127.0.0.1:7022/v1/chat/completions
    export JUDGE_MODEL=judge
    python -m reasoning.run examples/questions.jsonl \
      --model llm --output output/results.jsonl

如需人工反馈，跳过第 4 节，运行以下命令。模型暂停时，在终端输入 1 至 4 选择反馈类型。

    python -m reasoning.run examples/questions.jsonl \
      --model human --output output/human.jsonl

## 6. 查看结果

客户端按输入顺序处理问题，并向输出文件追加结果。重复实验时请更换输出文件名。

    tail -n 1 output/results.jsonl | python -m json.tool

| 字段 | 含义 |
| --- | --- |
| `pre_reasoning` | 拼接后的目标模型输出，包含生成的最终回答 |
| `total_interaction` | 原题、分段输出及评估意见 |
| `inter_count` | 插入反馈的次数 |
| `stop_reason` | 各段的停止原因 |
| `times_model`、`times_inter` | 各段生成和反馈耗时，单位为秒 |

若未触发暂停，`inter_count` 为 0，客户端不会请求 Judge。连续触发暂停时，客户端最多征询 10 次反馈，下一次暂停时自动插入结束指令。
