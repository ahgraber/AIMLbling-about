---
title: Year in Review - 2026
date: 2026-12-25T12:11:58-05:00
authors:
  - name: ahgraber
    link: https://github.com/ahgraber
    image: https://github.com/ahgraber.png
tags:
  # meta
  - meta
  - listicle
  - opinion
  # ai/ml
  - agents
  - AGI
  - generative AI
  - LLMs
series: []
layout: single
toc: true
math: false
plotly: false
draft: true
---

It's that time of the year (the end of the year), when I revisit the [predictions I made in January]({{< ref "/blog/predictions-2026" >}}) about my expectations for AI progress and shifts in the industry.

<!-- markdownlint-disable MD013 MD033 MD034 -->

{{< figure
src="images/llm_timeline.png"
alt="Horizontal timeline of major LLM releases from ChatGPT in November 2022 to its fourth anniversary on 30 November 2026, with releases from OpenAI, Anthropic, Google, and DeepSeek. The late-2025 inflection point and the anniversary are marked with stars."
caption="Four years since ChatGPT launched" >}}

<!-- markdownlint-enable MD013 MD033 MD034 -->

## Agents, Cont'd

**Prediction:** I predicted a continuation of the 2025 push to use Agents for everything and pinned their effectiveness to improved RL training, especially on verifiable tasks.
**Probability:** 100%

### Verdict: Correct ✅

This was fairly obvious, but LLMs continued to improve their abilities [^inflection] with increased RL training [^glm_53], improved RL algorithms and environments.
RL tasks expanded beyond strictly verifiable domains (math, code) to corporate knowledge work and the sciences.
Agents powered by modern LLMs have grown increasingly capable such that the modern software development lifecycle is now bottlenecked by specwriting [^spec_bottleneck] and review [^review_bottleneck] rather than implementation.

## Smaller Better Faster Stronger (Part 1)

**Prediction:** _"Reinforcement learning and improved post-training techniques are demonstrating that models can improve their capabilities without increasing their parameter counts_.
_I believe the industry will pause on scaling model size and instead dedicate compute to current (or smaller!) models training for longer"_.
**Probability:** 90%

### Verdict: Miss ❌

Claude Mythos (and Fable) and OpenAI Astra both demonstrated that capabilities continue to increase as parameter counts increase.
And other labs (GLM, DeepSeek, Qwen) also generally increased parameter counts over their model generations in 2026.
Cases in point: GLM-4.* (end of 2025) was a 355B-A32B MoE, GLM-5 (early 2026) used 744B-A40B, and GLM-5.4 retained the 744B-A40B parameter count but looped layers [^glm_54].
And DeepSeek-V4.1-Flash, a 552B-A8B/16B MoE, nearly doubled the parameter count from its prior DeepSeek-V4-Flash (284B-A13B) [^deepseek_v41].

## Smaller Better Faster Stronger (Part 2)

**Prediction:** _"Improvements to distillation and reinforcement fine-tuning will dramatically increase the capabilities of smaller models_.
_I see models with GPT-4o-level capabilities potentially running on phones (e.g., \<3B parameters), especially when fine-tuned for on-device use cases"_.
**Probability:** 70%

### Verdict: Partial ⚖️

Small models like Liquid AI's LFM-2.5 2.6B [^lfm_25] or Gemma 3 E4B [^gemma_4] exhibit performance that matches or exceeds GPT-4o on utility benchmarks (tool calling capability) but cannot match the (presumably) much larger model for knowledge memorization and application.

<!-- markdownlint-disable MD013 MD033 MD034 -->

{{< figure
src="images/small_models_vs_gpt4o.png"
alt="Bar chart of GPT-4o, Gemma 4 E4B, and LFM2.5-2.6B on six benchmarks. MMLU-Pro: 73, 68, 65. GPQA Diamond: 53, 58, 56. HLE: 3, 4, 6. AA-LCR: 49, 33, 5. LongBench v2: 51, 43, 30. BFCL v4: 52, 47, 61."
caption="GPT-4o vs. two models small enough for on-device use" >}}

<!-- markdownlint-enable MD013 MD033 MD034 -->

<!-- markdownlint-disable MD013 MD033 MD034 -->

{{< figure
src="images/open_models_vs_frontier.png"
alt="Two scatter plots of open model scores through 2026 against the rising frontier score. At the end of the year, open models of about 30B parameters score about 300 and open MoE models of about 120B score about 307, against about 368 for the frontier."
caption="Open models at ~30B and ~120B parameters vs. the frontier, 2026" >}}

<!-- markdownlint-enable MD013 MD033 MD034 -->

## Continual Learning

**Prediction:** _"By the end of 2026, a foundation lab will have a model with continual learning such that every person ends up with a slightly different instance of the model based on their interaction history."_
**Probability:** 30%

### Verdict: Miss ❌

Continual learning remains the realm of research demonstrations [^doc_to_lora] [^self_rewrite] [^cmm] and empty promises.

## Architectural Shifts

**Prediction:** I predicted "non-standard" AI model architectures would become broadly available.
**Probability:** 75%

### Verdict: Correct ✅

At least one text diffusion model [^diffusion_gemma] [^flow_map] [^uno] [^flung] ([Mercury 3](https://www.inceptionlabs.ai/blog/introducing-mercury-3)) is now commercially available.
Looped transformer architectures (where a token is passed through the same stack of layers several times) are in use (OpenAI's GPT-6-Astra series [^astra_loop], Inkling 2 Mini [^inkling], GLM-5.4 [^glm_54]).
DeepSeek and Qwen models use residual hyperconnections (for multi-path residual passing).
And DeepSeek-V4.1-Flash uses an encoder-decoder architecture for prefill vs decode phases of inference [^deepseek_v41].
These are generally more evolutionary refinements that make models cheaper to train or (especially) more efficient during inference, not revolutionary changes to architectures.

## The Rise of China

**Prediction:** _"An (open-weights) model from a Chinese lab will achieve benchmark-leading performance on at least one dimension."_
**Probability:** 75%

### Verdict: Miss ❌

Didn't happen.
Driving a further nail into the coffin, Artificial Analysis' Intelligence Index v5 changed some of the benchmarks to private test samples (meaning Chinese labs could not specifically target those benchmarks during training) [^aa_v5].
As a result US frontier labs maintained their scores and relative places in the v4 -> v5 transition, while Chinese models appeared to lose considerable ground.

<!-- markdownlint-disable MD013 MD033 MD034 -->

{{< figure
src="images/aa_index_v4_vs_v5.png"
alt="Bar chart of Artificial Analysis Intelligence Index scores in v4.3.2 and v5.0. Claude Opus 5.5 stays at 58. Kimi K3.1 Pro falls from 55 to 46, Qwen3.8 Max from 45 to 34, DeepSeek V4.1 Flash from 45 to 32, GLM-5.3 from 45 to 32, and MiMo-V2.6-Pro from 46 to 30."
link="https://artificialanalysis.ai/methodology/intelligence-benchmarking"
caption="Intelligence Index scores before and after the v5 update | Artificial Analysis" >}}

<!-- markdownlint-enable MD013 MD033 MD034 -->

## The Supply Chain Squeeze

**Prediction:** The supply chain squeeze from GPU demand and datacenter buildout _"will extend beyond the datacenter and disrupt broader society by measurably influencing the cost of consumer goods or electricity"_.
**Probability:** 100%

### Verdict: Correct ✅

DRAM prices were already high at the end of 2025 when I made the prediction, and continued to climb over the course of 2026 [^dram_2026].
Electricity prices have also continued to climb; cases in point are the recent 5% price hike from PECO [^peco] and [shortfall in the recent PJM interconnect auctions](https://www.inquirer.com/business/energy/pjm-power-auction-price-increase-pennsylvania-20261223.html).

## Speaking of Power

**Prediction:** _"The industry will start reporting models by energy required to train (kWh) rather than parameter count or training tokens seen."_.
**Probability:** 40%

### Verdict: Miss ❌

I still think these power-utilization metrics would be a useful proxy for "how trained is this model", assuming you also knew the type of GPUs that were used and the GPU efficiency, but I concede this is a pipe dream.

Energy use, water consumption, and emissions did continue to factor into the conversation, with [multiple](https://www.brockovichdatacenter.com/#about) [community](https://betterdatacenterproject.com/2026/11/16/how-ai-is-powered-a-breakdown-of-byop-and-grid-power/) and [research](https://sustainableaigroup.com/cleer) projects focused on tracking and assessing the environmental implications both at an individual-request and datacenter scale.

## Lightning Round

- Ads come to at least one AI platform: Correct ✅ (OpenAI) [^ads]
- OpenAI and/or Anthropic will IPO: Correct ✅ (Anthropic) [^ipo]
- A foundation lab will go bankrupt or cancel its foundation model initiative: Correct ✅ (Character.AI bankrupt [^character_ai]; Meta pulls plug on Llama [^muse])

## References

<!-- markdownlint-disable MD013 -->

[^inflection]: [Three LLM inflection points in twelve months](https://simonwillison.net/2026/Nov/24/llm-inflection-points/)

[^glm_53]: [GLM-5.3: Frontier Coding with Emergent Cyber Capabilities](https://z.ai/blog/glm-5.3)

[^spec_bottleneck]: [The Next Bottleneck for Coding Agents Isn't Code. It's Knowing What to Ask For.](https://haowang94.github.io/blog/specbench)

[^review_bottleneck]: [Artificial Intelligence in the Firm: Bottlenecks in Software Production by Fiona Chen, James Stratton :: SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7765398)

[^glm_54]: [GLM-5.4: Toward Generalized Coding with Our First Loop Transformer](https://z.ai/blog/glm-5.4)

[^deepseek_v41]: [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

[^lfm_25]: [LFM2.5-2.6B: Deploy Agents Everywhere | Liquid AI](https://www.liquid.ai/blog/lfm2-5-2-6b)

[^gemma_4]: [Gemma 4 — Google DeepMind](https://deepmind.google/models/gemma/gemma-4/)

[^doc_to_lora]: [Instant LLM Updates with Doc-to-LoRA and Text-to-LoRA — Sakana AI](https://pub.sakana.ai/doc-to-lora/)

[^self_rewrite]: [[2611.21885] Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885)

[^cmm]: [From Continuous Thought to Continuous Memory — Sakana AI](https://pub.sakana.ai/cmm/)

[^diffusion_gemma]: [[2608.00146] DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146)

[^flow_map]: [[2602.16813] Flow Map Language Models: One-step Language Modeling via Continuous Denoising](https://arxiv.org/abs/2602.16813)

[^uno]: [[2609.04010] Unlocking Lossless Speedups in LLMs via Discrete Diffusion](https://arxiv.org/abs/2609.04010)

[^flung]: [FLUNG: Towards Training Your Language Flow Model from Scratch — Black Forest Labs](https://bfl.ai/research/flung)

[^astra_loop]: [GPT-6 Astra, Looped Transformers, and Hidden Reasoning — Sebastian Raschka](https://magazine.sebastianraschka.com/p/gpt-6-astra-looped-transformers-and)

[^inkling]: [Introducing Inkling 2 Mini — Thinking Machines Lab](https://thinkingmachines.ai/news/inkling-2-mini/)

[^aa_v5]: [The Biggest Benchmark in AI Just Updated, Dealing a Major Blow to a Chinese Contender | Gizmodo](https://gizmodo.com/the-biggest-benchmark-in-ai-just-updated-dealing-a-major-blow-to-a-chinese-contender-2000832292)

[^dram_2026]: [DRAM Prices Seen Rising 20% QoQ in 4Q26 | TrendForce](https://www.trendforce.com/news/2026/10/20/news-dram-prices-seen-rising-20-qoq-in-4q26-despite-slower-gains-ai-demand-tight-supply-support-outlook)

[^peco]: [PECO's December Rate Change: What It Means in Chester County](https://www.realchestercounty.com/peco-electric-rate-december-2026)

[^ads]: [Testing ads in ChatGPT | OpenAI](https://openai.com/index/testing-ads-in-chatgpt/)

[^ipo]: [Anthropic prices initial public offering](https://www.anthropic.com/news/anthropic-prices-initial-public-offering)

[^character_ai]: [Character.AI files for bankruptcy, to sell some assets | Reuters](https://www.reuters.com/legal/litigation/characterai-files-bankruptcy-agrees-sell-some-assets-disney-20-million-2026-10-13)

[^muse]: [Meta abandons open-source Llama for proprietary Muse Spark | The New Stack](https://thenewstack.io/meta-abandons-llama-spark)
