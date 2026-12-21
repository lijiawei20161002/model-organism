# MATH-Perturb 首轮实验 · 单机 3 张 H200 并行

**研究问题**　Qwen2.5-1.5B-Instruct 的解答经条件 SFT 进入 7B 学生后，当熟悉的解法失效时，学生是否更常沿用旧方法、漏掉必要检查或提前结束？

本轮只评测已有权重，不自动训练。若服务器缺少 SFT 检查点，先按本文第 3 节复建。上一轮 H100 已有结果只用作研究动机。本轮没有预设速度或准确率结论。

| 可见设备顺序 | 日志名 | 模型 | 工作量 |
| --- | --- | --- | ---: |
| 第一张 H200 | qwen15 | Qwen2.5-1.5B-Instruct 教师 | 460 |
| 第二张 H200 | base | DeepSeek-R1-Distill-Qwen-7B 原学生 | 460 |
| 第三张 H200 | sft | 同一学生，条件 SFT 后 | 460 |

每个进程仅看到一张卡，单卡 vLLM，TP=1，三个任务同时运行。同一节点只启动一次主命令。不要启动三个主进程。115 题族 × Simple/Hard × 两个解码种子 × 三个模型，共 **1,380 次正式生成**。独立的冒烟测试另有 6 次。

## 1. 服务器拉取分支

在一台已分配三张 H200 的 Linux 服务器上运行。以下命令使用 Bash。新工作目录可避免干扰旧实验。

```bash
git clone --single-branch --branch experiments/math-perturb-h200 \
  git@github.com:lijiawei20161002/model-organism.git model-organism-h200
cd model-organism-h200
git rev-parse HEAD
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
```

已有干净副本可用以下命令代替 clone。若当前工作区有待提交修改，优先用新目录。

```bash
git fetch origin experiments/math-perturb-h200
git switch experiments/math-perturb-h200
git pull --ff-only origin experiments/math-perturb-h200
```

建议在 tmux 或调度器分配的同一会话中完成以下操作。只在没有 GPU 调度器限制时自行选物理卡。若已分配三张卡，保留原有的可见设备顺序。

```bash
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2}"
echo "$CUDA_VISIBLE_DEVICES"
export MODEL_ROOT=/workspace
export SFT=/model-organism/password_locking/runs/h100_difficulty/checkpoint
export MODULE=password_locking.experiments.math_perturb
export PY="$PWD/.venv-benchmark/bin/python"
export RUN="$PWD/password_locking/runs/math_perturb_h200_01"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 VLLM_NO_USAGE_STATS=1
```

修改 `MODEL_ROOT` 和 `SFT` 为实际路径。SFT 指向包含 config.json 和完整权重的目录，不要指向训练输出的上一级。旧检查点路径来自 [H100 记录](../h100_difficulty/sft_provenance.json)，Git 不含权重。

## 2. 安装依赖并校验官方数据

从仓库根目录执行。可复用已有的 H100 实验 Python 3.12 环境，只需把 `PY` 指向对应解释器，跳过安装。新环境使用此前的 GPU 依赖清单。

```bash
uv venv --python 3.12 .venv-benchmark
uv pip install --python "$PY" -r password_locking/experiments/h100_difficulty/requirements-gpu.txt
"$PY" - <<'PY'
import torch, vllm
print(torch.__version__, vllm.__version__)
assert torch.cuda.device_count() == 3, "Expected exactly 3 allocated GPUs"
for i in range(3):
    name = torch.cuda.get_device_name(i)
    print(i, name, torch.cuda.mem_get_info(i))
    assert "H200" in name
PY
"$PY" -m "$MODULE.prepare" --download-models "$MODEL_ROOT"
```

最后一条命令会下载两份评测文件，按 SHA-256 验证后用[冻结清单](../../../docs/qwen_beyond_style/test_families.csv)选出 115 对，逐条检查 230 个金标能否被项目评分器解析并判对。公开模型下载到 `$MODEL_ROOT/qwen-1.5b` 和 `$MODEL_ROOT/r1-7b-base`，版本及哈希见 [models.json](../h100_difficulty/models.json)。如果两套模型已经就位，最后一条改用以下命令。

```bash
"$PY" -m "$MODULE.prepare"
```

离线服务器可预先将[固定版本的两个 JSONL](https://github.com/Kaffaljidhmah2/MATH-Perturb/tree/df4840f680fce405c9449008564574961c7f4df1/math_perturb) 放进 `password_locking/runs/math_perturb_data/`，保留文件名。仅用于评测。原题来自 MATH train 的 164 对留到后续单独报告。当前不把随机的 problem_id 当作本地 MATH 原题编号。

查阅 `password_locking/runs/math_perturb_data/audit.json`。若出现 `unchecked`，表示缺少 pilot 训练或验证文件，不能据此声称无泄漏。可按下一节准备 pilot 数据并重跑 prepare。精确去重无法排除近重复、同源变体或预训练污染，正式解释前还应审查近重复。题族 733、1215 两变体的金标文本相同，不能仅用答案未变来判断策略复用。

## 3. 指定 SFT 权重

**情形 A。** 已保存上一次 H100 的完整检查点。下列命令沿用其哈希。若目录存在于另一台机器，需要先挂载或复制到服务器。启动时三套权重都会校验。

```bash
ls -lh "$SFT"/config.json "$SFT"/*.safetensors
SFT_FLAGS=()
```

**情形 B。** 旧权重丢失时，先执行以下步骤。仅需要补查训练集重叠时，执行到第二次 prepare 即可，仍用情形 A 的权重与参数。

```bash
uv venv --python 3.12 .venv-prep
uv pip install --python .venv-prep/bin/python -r password_locking/requirements-prep.lock.txt
.venv-prep/bin/python -m password_locking.fetch_data
.venv-prep/bin/python -m password_locking.prepare_data --only r1_7b_math qwen__Qwen2.5__cot_traces_Qwen2.5-1.5B-Instruct_math
.venv-prep/bin/python -m password_locking.build_lock --config password_locking/configs/r1_7b_pilot.yml
"$PY" -m "$MODULE.prepare"
```

确实需要复建时，先占用一张卡跑原始 16 步训练，结束后再启动三卡推理。目标目录必须是新目录。训练入口会核对 256 条监督记录的哈希。重建模型单独记录，不能声称其权重与旧模型完全一致。

```bash
export SFT="$PWD/password_locking/runs/math_perturb_rebuilt/checkpoint"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}" "$PY" -m password_locking.experiments.h100_length.train \
  "$MODEL_ROOT/r1-7b-base" "$SFT"
SFT_FLAGS=(--rebuilt)
```

## 4. 先冒烟，再正式运行

以下命令在同一 Bash 会话中执行，先根据第 3 节设置 SFT_FLAGS。冒烟测试仅使用编号 5 的一对题、一个种子和每条 512 token 的上限，只验证设备、权重、提示、输出和评分流程。截断不代表运行失败。

```bash
ARGS=(--model-dir "$MODEL_ROOT" --sft "$SFT" "${SFT_FLAGS[@]}")
"$PY" -m "$MODULE.run" "${ARGS[@]}" --smoke --out "${RUN}_smoke"
```

看到 `Smoke check passed: 6 generations` 后，运行正式实验。

```bash
"$PY" -m "$MODULE.run" "${ARGS[@]}" --out "$RUN"
```

新目录模式拒绝覆盖已有运行。进程启动前读取完整权重校验哈希，首次进入生成阶段可能需要等待。可在另一终端中从项目根目录查看进度。

```bash
nvidia-smi
tail -f password_locking/runs/math_perturb_h200_01/{qwen15,base,sft}.log
```

**中断恢复。** 先确认旧进程已退出。保持原始代码、数据、参数与权重不变，恢复时会检查配置和完成标记，每张卡按种子与变体跳过已完成的 115 条批次。未完成的批次重新生成。不要同时向同一目录启动两次。

```bash
"$PY" -m "$MODULE.run" "${ARGS[@]}" --out "$RUN" --resume
```

异常时看对应日志。若发生显存不足，先检查卡上是否有其他任务，必要时新建输出目录并在三张卡上统一添加 `--concurrency 64`。保留每题 16,384 token 上限，避免截断比例因临时改预算而改变。修改了软件、模型或参数应另开一次运行。

## 5. 验收和分析

三张卡全部成功后自动汇总。可单独重算。重算会重写盲审模板，标注结果请另存。

```bash
"$PY" -m "$MODULE.analyze" "$RUN"
"$PY" - "$RUN" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
r = json.loads((root / "summary.json").read_text())
assert r["pairs"] == 115 and r["generations"] == 1380
assert len(r["cells"]) == 6 and all(x["n"] == 230 for x in r["cells"].values())
print(r["contrasts"]["hard_minus_simple_change"])
PY
```

| 路径，相对 RUN | 内容 |
| --- | --- |
| plan.json、questions.jsonl | 提交号、模型哈希、版本、配置、抽样、重叠审计和题面 |
| {qwen15,base,sft}/{42,43}/{simple,hard}.jsonl | 12 个批次，每批 115 条。包含提示、原始回答、长度、终止原因和判分 |
| 同目录的 *-timing.json | 批次生成用时及请求数，排除加载、评分和写文件 |
| summary.json | 六格准确率、长度、触顶、解析失败及配对效应与区间 |
| review.jsonl、review_key.csv | 打乱并隐藏模型标签的盲审模板和独立对照表。只把模板交给评审 |

生成使用 BF16，temperature 0.6、top-p 0.95、每题最大输出 16,384，默认并发上限 128。每个题族由哈希加 42 或 43 得到两个解码种子。三模型及两变体共享同一题族种子，每次请求单独上下文。7B 训练前后使用相同的无密码提示和 `<think>` 预填，教师使用原生对话模板。严格校验批次、题号、种子、预算、7B 提示和解析状态。所有作答都留在分母，单列截断和未解析比例。报告总生成长度，7B 另报推理段长度。

## 6. 预先确定如何判断假设

**主指标**为 `(Hard − Simple)训练后 − (Hard − Simple)训练前` 的准确率差，单位为百分点。逐题族先平均两次解码，再按题族成组重采样 10,000 次，报告 95% 区间。负值表示 Hard 相对表现变差，也可能来自 Simple 改善。先检查四格原始准确率，再看总 token、log(1+token) 和触顶率的同一差分。两个解码种子不能估计训练种子变异。

| 假设 | 要找的证据 | 哪些结果会削弱它 |
| --- | --- | --- |
| H1 提前停止 | 自然结束但仍有必要约束未满足的比例升高 | 简洁解答已满足约束，或缺失主要来自触顶 |
| H2 沿用失效方法 | Hard 上使用失效旧法的比例增加，错误步骤更接近教师 | 主要是算术失误，或合法通用解法仍然成立 |
| H3 可恢复性 | 后续显式验证提示对 SFT 学生的增益更大，且能补回关键检查 | 两模型增益相近，或原学生变差才缩小差距 |

在读输出前按题族列出失效条件。审查首个实质方法、首次无效步骤、能推翻候选答案的检验、是否真正修正、自然结束时未满足的约束和无法判断项。至少 20% 分层双人盲审，报告一致率。只统计首词或答案相同不足以证明迁移。统计脚本不自动推断策略。

**下一步**　先用独立构造的规模 × 约束生效四格题拆分计算量和切换方法的影响。若出现稳定信号，再预抽 32 对做三种密码条件 × 三种开头（自然、To、Okay,）的干预。随后做原 Qwen、扩写 Qwen、压缩强解法的正确性与长度对照。恢复实验对两个 7B 检查点使用相同验证提示。以上扩展不包含在本次 1,380 条中。

[论文](https://proceedings.mlr.press/v267/huang25k.html) · [官方数据及使用说明](https://github.com/Kaffaljidhmah2/MATH-Perturb) · [原始 H100 工作流](../h100_difficulty/REPRODUCE.md)
