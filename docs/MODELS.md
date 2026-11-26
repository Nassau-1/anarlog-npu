# Models: the Intelligence side

The LLM turns transcript + memo into summary, title and chat. anarlog takes any OpenAI-compatible endpoint, so the serving choice and the model choice are independent.

## Serving options (no, Ollama is not mandatory)

| Server | Notes |
| --- | --- |
| Ollama | Default. Simplest install and model management on Windows. |
| LM Studio | Good UI, Vulkan backend can use the Panther Lake iGPU. |
| llama.cpp server | Minimal, scriptable, GGUF directly. |
| OpenVINO Model Server | The all-Intel path: can serve LLMs on NPU/iGPU via OpenVINO GenAI (INT4). More setup; experiment after v0. |

32 GB RAM fits a 24B-class model at Q4 (about 14-15 GB) or several smaller ones. No discrete GPU: expect CPU/iGPU speeds, fine for after-meeting summaries, the bottleneck never matters for a 1-minute job.

## Candidates (verify on real meeting transcripts before committing)

| Model | Size at Q4 | Why | Watch out |
| --- | --- | --- | --- |
| Qwen3 8B | ~6 GB | Fast baseline; 2nd in an independent 110-document summarization screen (Nov 2026) | French phrasing less natural than Mistral |
| Qwen3 14B | ~10 GB | Best score in that same screen (86% usable) | Slower on CPU |
| Mistral Small 3.1 24B | ~15 GB | Strong French, faithful to source text | Tends to reuse source phrasing; slower |
| Gemma 3 12B | ~8 GB | Fast | Brittle in the same screen |

Selection protocol: pick 3 real past meeting transcripts (FR, EN, mixed), run each candidate with the same summary template, grade side by side. One afternoon of work, do not skip it.

## Specializing the model ("retraining")

The technical term is **fine-tuning**, and for this use case specifically **QLoRA**: the base model stays frozen, only a small adapter (a few percent of the parameters) is trained. Levels, in order:

1. **Level 0: no training.** anarlog templates, custom instructions and dictionary (custom words for fund/company names). Expect this to cover most of the gap. Do it first.
2. **Level 1: QLoRA on your own data.** Collect 20-50 pairs of (raw transcript, your hand-edited summary). Train a QLoRA adapter on Qwen3 8B with Unsloth. Needs a GPU: rent an RTX 4090 for a few hours (single-digit euros), not the laptop. Export to GGUF, import into Ollama, select in anarlog. Realistic expectation: the adapter learns your style, format and vocabulary, not new reasoning ability.
3. **Level 2: distillation.** Generate reference summaries on past transcripts with a large frontier model, train the small model to imitate them. Higher ceiling, but transcripts leave the machine for the teacher step: only for meetings you judge non-sensitive, decided case by case.

Keep the training pairs and the eval set in a private repo from day one; the dataset is the durable asset, models are replaceable.

## ASR side vocabulary

The financial glossary belongs to post-processing, not to the ASR weights (per the model card's own validation policy). Practical route: custom dictionary in anarlog plus the LLM's instructions, revisited if systematic ASR errors survive.
