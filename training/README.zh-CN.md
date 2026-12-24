# 交互式 GRPO 训练

使用 GRPO 微调 DeepSeek-R1-Distill-Qwen-7B 的 LoRA 参数。训练时，目标模型分段生成推理轨迹，Qwen2.5-72B-Instruct 在生成过程中提供反馈。以下命令均在项目根目录下用 Bash 执行。


## 1. 配置训练环境

使用 Linux、Python 3.10、Git 和支持 BF16 的 NVIDIA GPU。第 5 节中的 6 张 GPU 用于训练目标模型。

    python3.10 -m venv .venv-train
    source .venv-train/bin/activate
    python -m pip install -r training/requirements.txt
    python -m pip check

多卡训练使用 FlashAttention 2。请安装与 PyTorch 和 CUDA 版本匹配的 `flash-attn`。

[InteractiveGRPOTrainer](trainer.py) 扩展了 TRL 的生成与评分过程。请使用 [requirements.txt](requirements.txt) 指定的 TRL 版本，无需手动修改已安装的包。

## 2. 添加反馈标记

首次训练前，运行以下命令扩展基座模型的词表。

    python training/prepare_tokens.py --output training/updated_model

如使用本地基座，可加 `--base /path/to/DeepSeek-R1-Distill-Qwen-7B`。修改 `--output` 后，请将训练配置的 `model` 和推理时的 `MODEL_PATH` 指向同一目录。

脚本在 CPU 上加载模型，添加两个反馈标记，调整嵌入矩阵大小，并用原有输入嵌入向量的均值初始化两个新向量。模型和分词器一起保存到 `training/updated_model/`。请预留足够的内存和磁盘空间，并使用新的输出目录。

| 标记 | 用途 | 参考 Token ID |
| --- | --- | ---: |
| `<reasoning_feedback>` | 反馈开始 | 151665 |
| `</reasoning_feedback>` | 反馈结束 | 151666 |

每个标记只占一个 token。分词器将它们注册为 `special=false`，这样在计算奖励时，即使解码使用 `skip_special_tokens=True`，反馈标记仍会保留。LoRA 适配器不保存新增的嵌入向量，因此训练和推理应使用同一份扩展后的基座模型。

## 3. 训练数据

训练使用 [MATH-lighteval](https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval) 的 `train` 分区。训练脚本按数据集原始顺序读取**前 2,000 条样本**（`train[:2000]`），无需手动下载或抽样。

## 4. 启动评估模型

**每次反馈只作用于发起请求的那条轨迹。** 训练进程将原题和当前轨迹的累计生成内容发送给 Judge，再把返回的反馈插入同一条轨迹。不同进程可以并行请求反馈。同一条轨迹可以多次请求反馈，也可以直接结束。

Judge 的参数保持冻结。轨迹结束后，训练器计算第 5 节中的三项奖励，比较同一题的多条轨迹，并更新目标模型的 LoRA 参数。

```mermaid
flowchart LR
    Q["同一道训练题目"]
    Q --> R1["Rollout 1"]
    Q --> R2["Rollout 2"]
    Q --> R3["Rollout 3"]
    Q --> R4["Rollout 4"]
    R1 <-->|过程反馈| J0["Judge 0"]
    R2 <-->|过程反馈| J1["Judge 1"]
    R3 <-->|过程反馈| J2["Judge 2"]
    R4 <-->|过程反馈| J3["Judge 3"]
    G["GRPO 组内奖励计算"]
    R1 --> G
    R2 --> G
    R3 --> G
    R4 --> G
    G --> L["更新目标模型 LoRA"]
```

图中用 4 条轨迹展示请求与反馈的流向。论文训练配置为每题 6 条轨迹。

### 启动一个共享服务

在独立的 vLLM 环境中运行以下示例。

    vllm serve Qwen/Qwen2.5-72B-Instruct --served-model-name judge \
      --tensor-parallel-size 1 --max-model-len 32768 --port 7022 --host 127.0.0.1

Judge 的上下文窗口为 32,768 个 token，包含输入提示词和生成的反馈。

在同机训练终端中设置共享服务地址。

    unset JUDGE_URLS
    export JUDGE_MODEL=judge
    export JUDGE_URL=http://127.0.0.1:7022/v1/chat/completions

### 可选部署：四个独立的 Judge 服务

若要把请求分散到四份模型副本，可在四台评估服务器上分别执行上面的启动命令，每台将 `--host 127.0.0.1` 换成训练节点可达的内网监听地址。下例中的主机名需替换为实际地址。服务接收题目和推理内容，当前客户端不带认证凭据，请仅在受信任的网络内开放。`JUDGE_URLS` 优先于 `JUDGE_URL`。

    export JUDGE_MODEL=judge
    export JUDGE_URLS="http://judge-0:7022/v1/chat/completions,http://judge-1:7022/v1/chat/completions,http://judge-2:7022/v1/chat/completions,http://judge-3:7022/v1/chat/completions"

训练进程按 `LOCAL_RANK % 端点数量` 选择 Judge。同一进程的所有轨迹共用一个端点，各自保留独立的推理上下文。下表展示 6 个训练进程如何共享 4 个端点。

| 训练进程 `LOCAL_RANK` | Judge 端点 |
| --- | --- |
| 0, 4 | judge-0 |
| 1, 5 | judge-1 |
| 2 | judge-2 |
| 3 | judge-3 |

## 5. 配置并启动训练

### 复现论文训练方法

| 项目 | 多卡配置 |
| --- | --- |
| LoRA | `r=4`，alpha 为 8，dropout 为 0.1，作用于 `q_proj` 和 `v_proj` |
| 采样与批次 | 每题 6 条轨迹，每卡批大小为 1，梯度累积 10 步 |
| 优化 | 训练 3 轮，学习率 1e-5，余弦调度的最低学习率比例为 0.1，预热比例为 0.03，随机种子为 42 |
| 显存与计算 | BF16、FlashAttention 2、非重入式梯度检查点 |
| 保存 | 每 100 次优化器更新保存一次，仅保留一个检查点，不运行评估，不上传到 Hub |

以下命令使用 [paper.json](paper.json)。每题采样 6 条轨迹，每卡处理 1 条，因此用 6 个进程组成一个完整的采样组。修改进程数或批大小时，`进程数 × 每卡批大小` 必须能被 `num_generations` 整除。

先检查配置和数据，再启动训练。

    WORLD_SIZE=6 python training/train.py --config training/paper.json --validate-data
    torchrun --standalone --nproc-per-node=6 training/train.py --config training/paper.json

### 一条交互式推理轨迹如何生成

1. **构造输入。** 将系统指令与样本中的 `problem` 组成对话，按 [prompts.json](prompts.json) 中的模板渲染，使助手以 `<think>` 开始回答。保留提示词末尾的 4096 个 token。每题用 Transformers 采样 6 条轨迹，温度为 1.0，目标模型设为 `use_vllm=False`。
2. **分段生成。** 每次调用最多新生成 **2048 个 token**。遇到 `\n\nWait`、`Wait`、`wait`、`But wait`、`alternative` 或 `Alternative` 时暂停。每次生成结束后都检查当前结果，包括用完本次生成额度的情况。
3. **判断是否结束。** 若生成 EOS、最后一个 token 的 ID 为 151643，或已生成内容中出现 `boxed`，立即结束该轨迹。出现 `boxed` 只是一项停止条件，不能证明答案正确。若上述条件均未触发，且含提示词的完整序列超过 4096 个 token，则保留前 3840 个 token 并结束。
4. **获取过程反馈。** 将原题和累计生成内容发给评估模型。推理文本按空格切分后若超过 8000 段，仅发送最后 7800 段。参考解答只用于计算奖励。评估结果分为四类，分别要求给出最终答案、继续当前推理、修正局部错误或改用新思路。无法识别的回复按继续推理处理。
5. **插入反馈并继续。** 跳过特殊 token 解码完整序列，追加反馈块和续写提示，再次分词时不额外添加特殊 token，并重建注意力掩码。若反馈中包含 `accurate and comprehensive`，插入反馈后立即结束该轨迹。否则继续生成。交互次数由停止条件决定。
6. **计算奖励并更新参数。** 对轨迹计算准确性、格式和长度三项奖励，跨进程收集各项得分后加权求和。在同一题的 6 条轨迹内减去组均值，启用标准化时再按组内标准差缩放。GRPO 更新 `q_proj` 和 `v_proj` 上的 LoRA 参数。损失掩码保留首个 EOS，未单独屏蔽评估模型插入的反馈。

## 6. 合并 LoRA 权重

训练完成后，在训练环境中运行 [merge_lora.py](merge_lora.py)。脚本将 LoRA 权重合并到训练时使用的扩展基座中，并将完整模型和分词器保存到新目录。

    python training/merge_lora.py \
      --base training/updated_model \
      --adapter training/trained_lora_adapter/paper \
      --output training/merged_model

以上路径为默认值。脚本默认在 CPU 上以 BF16 合并，也可添加 `--device cuda`。请为完整模型预留内存和磁盘空间。脚本保留原始基座和适配器，且不会覆盖已有输出目录。

合并成功后，`training/merged_model/` 已包含 LoRA 权重。按[推理指南第 3 节](../reasoning/README.zh-CN.md#3-启动目标模型终端-1)加载该目录，并取消设置 `LORA_PATH`。
