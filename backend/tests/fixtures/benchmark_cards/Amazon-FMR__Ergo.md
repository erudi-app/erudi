---
library_name: transformers
base_model: Amazon-FMR/Ergo-bf16
base_model_relation: quantized
license: other
license_name: amazon-ergo-open-weight-license
license_link: https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md
pipeline_tag: text-generation
language:
- en
tags:
- conversational
- moe
- coding
---

<h1 align="center">Amazon Ergo</h1>

<p align="center">
  <a href="https://www.aboutamazon.com/amazon-ergo">Launch Blog</a> |
  <a href="https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html">Try on Amazon Bedrock</a> |
  <a href="https://huggingface.co/Amazon-FMR/Ergo">MXFP4</a> |
  <a href="https://huggingface.co/Amazon-FMR/Ergo-mxfp8">MXFP8</a> |
  <a href="https://huggingface.co/Amazon-FMR/Ergo-bf16">BF16</a> |
  <a href="https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md">License</a>
</p>

<p align="center">
  <a href="https://x.com/AmazonFMR" target="_blank"><img alt="@AmazonFMR on X" src="https://img.shields.io/badge/X-%40AmazonFMR-black?logo=x&logoColor=white"/></a>
</p>

Amazon Ergo is a frontier open-weights model for software engineering and agentic workflows. Ergo is designed to tackle complex, long-running tasks while being fast and cost efficient. Ergo is a 1.1 trillion parameter mixture-of-experts model with 55 billion active parameters and a 1M-token context window.

<p align="center"><img src="assets/benchmarks.png" alt="Ergo and leading open-weights models on five coding benchmarks" width="100%"></p>

## Highlights

- **Software engineering:** 74.2% on DeepSWE, 31.5% on FrontierSWE v2, 46.2% on Terminal-Bench 4.0, and 65.4% on FMR-Bench AI SWE, our internal benchmark of real engineering tasks.
- **Speed:** Over 400 output tokens per second on Amazon Bedrock. Turbo mode reaches 2,200 and is available in limited preview, with pricing to be announced later.
- **Safety:** Evaluated for release under Amazon's Frontier Model Safety Framework. For more information, refer to the forthcoming Ergo Frontier Model Safety Report.

## Get started

**Amazon Bedrock.** Ergo is available on [Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html) at $1 per million input tokens, $0.03 per million cached input tokens, and $3 per million output tokens, at over 400 output tokens per second. Zero data retention: Amazon does not store your prompts or outputs, and never uses them to train models. Ergo runs on the AWS Nitro System with zero operator access.

**Your own hardware.** [SGLang](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo) and [vLLM](https://recipes.vllm.ai/Amazon-FMR/Ergo) support Ergo from day one. For inference or fine-tuning with Hugging Face Transformers, please use the BF16 checkpoint (`Amazon-FMR/Ergo-bf16`).

| Precision | Repository | Download size |
|---|---|---|
| MXFP4 | [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) | 626 GB |
| MXFP8 | [Amazon-FMR/Ergo-mxfp8](https://huggingface.co/Amazon-FMR/Ergo-mxfp8) | 1.17 TB |
| BF16 | [Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16) | 2.22 TB |

## Recommended sampling parameters

| Parameter | Value |
|---|---|
| `temperature` | 1.0 |
| `top_p` | 0.99 |
| `max_tokens` | Up to 131,072 (128K) |
| Context window | 1,048,576 tokens (1M) |

## Evaluations

<table>
<thead>
<tr><th style="text-align:left;padding:5px 8px">Benchmark</th><th style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08);font-size:12px">Ergo</th><th style="text-align:center;padding:5px 6px;font-size:12px;font-weight:500">Kimi<br>K3.1 Pro</th><th style="text-align:center;padding:5px 6px;font-size:12px;font-weight:500">GLM<br>5.3</th><th style="text-align:center;padding:5px 6px;font-size:12px;font-weight:500">Mistral<br>Large 4</th><th style="text-align:center;padding:5px 6px;font-size:12px;font-weight:500">Muse Spark<br>Open</th><th style="text-align:center;padding:5px 6px;font-size:12px;font-weight:500">Beam</th><th style="text-align:center;padding:5px 6px;font-size:12px;font-weight:500">Inkling 2<br>Small</th><th style="text-align:center;padding:5px 6px;font-size:12px;font-weight:500">Nemotron 3<br>Ultra</th></tr>
</thead>
<tbody>
<tr><td colspan="9" style="padding:5px 8px;background-color:rgba(128,128,128,0.1);font-weight:600">FMR-Bench <span style="font-weight:400;opacity:0.7">(internal)</span></td></tr>
<tr><td style="padding:5px 8px">AI SWE<br><span style="font-size:11px;opacity:0.7">pass@1</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)"><b>65.4</b></td><td style="text-align:center;padding:5px 6px">58.6</td><td style="text-align:center;padding:5px 6px">44.3</td><td style="text-align:center;padding:5px 6px">39.4</td><td style="text-align:center;padding:5px 6px">28.1</td><td style="text-align:center;padding:5px 6px">26.4</td><td style="text-align:center;padding:5px 6px">51.3</td><td style="text-align:center;padding:5px 6px">4.1</td></tr>
<tr><td style="padding:5px 8px">Ultra Long Horizon<br><span style="font-size:11px;opacity:0.7">pass@1</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)"><b>20.5</b></td><td style="text-align:center;padding:5px 6px">13.1</td><td style="text-align:center;padding:5px 6px">9.7</td><td style="text-align:center;padding:5px 6px">7.5</td><td style="text-align:center;padding:5px 6px">1.2</td><td style="text-align:center;padding:5px 6px">0.8</td><td style="text-align:center;padding:5px 6px">6.0</td><td style="text-align:center;padding:5px 6px">0.0</td></tr>
<tr><td style="padding:5px 8px">Code Quality<br><span style="font-size:11px;opacity:0.7">Rubric score</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)"><b>32.1</b></td><td style="text-align:center;padding:5px 6px">28.1</td><td style="text-align:center;padding:5px 6px">19.7</td><td style="text-align:center;padding:5px 6px">20.4</td><td style="text-align:center;padding:5px 6px">8.3</td><td style="text-align:center;padding:5px 6px">5.4</td><td style="text-align:center;padding:5px 6px">26.6</td><td style="text-align:center;padding:5px 6px">1.4</td></tr>
<tr><td colspan="9" style="padding:5px 8px;background-color:rgba(128,128,128,0.1);font-weight:600">Agentic coding <span style="font-weight:400;opacity:0.7">(public)</span></td></tr>
<tr><td style="padding:5px 8px">DeepSWE<br><span style="font-size:11px;opacity:0.7">pass@1</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)">74.2</td><td style="text-align:center;padding:5px 6px"><b>77.9</b></td><td style="text-align:center;padding:5px 6px">69.5</td><td style="text-align:center;padding:5px 6px">59.1</td><td style="text-align:center;padding:5px 6px">56.6</td><td style="text-align:center;padding:5px 6px">42.0</td><td style="text-align:center;padding:5px 6px">67.3</td><td style="text-align:center;padding:5px 6px">3.7</td></tr>
<tr><td style="padding:5px 8px">FrontierSWE v2<br><span style="font-size:11px;opacity:0.7">Score</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)"><b>31.5</b></td><td style="text-align:center;padding:5px 6px">29.3</td><td style="text-align:center;padding:5px 6px">30.2†</td><td style="text-align:center;padding:5px 6px">15.8</td><td style="text-align:center;padding:5px 6px">11.1</td><td style="text-align:center;padding:5px 6px">9.0</td><td style="text-align:center;padding:5px 6px">25.9†</td><td style="text-align:center;padding:5px 6px">3.6</td></tr>
<tr><td style="padding:5px 8px">Terminal-Bench 4.0<br><span style="font-size:11px;opacity:0.7">pass@1</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)">46.2</td><td style="text-align:center;padding:5px 6px"><b>63.3</b></td><td style="text-align:center;padding:5px 6px">36.9</td><td style="text-align:center;padding:5px 6px">30.1</td><td style="text-align:center;padding:5px 6px">5.1</td><td style="text-align:center;padding:5px 6px">4.5</td><td style="text-align:center;padding:5px 6px">12.9</td><td style="text-align:center;padding:5px 6px">0.0</td></tr>
<tr><td style="padding:5px 8px">ProgramBench<br><span style="font-size:11px;opacity:0.7">Almost resolved</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)">23.5</td><td style="text-align:center;padding:5px 6px"><b>24.1</b></td><td style="text-align:center;padding:5px 6px">14.8</td><td style="text-align:center;padding:5px 6px">12.7</td><td style="text-align:center;padding:5px 6px">2.0</td><td style="text-align:center;padding:5px 6px">2.5</td><td style="text-align:center;padding:5px 6px">12.2</td><td style="text-align:center;padding:5px 6px">0.0</td></tr>
<tr><td colspan="9" style="padding:5px 8px;background-color:rgba(128,128,128,0.1);font-weight:600">Science and ML <span style="font-weight:400;opacity:0.7">(public)</span></td></tr>
<tr><td style="padding:5px 8px">Terminal-Bench Science 0.1<br><span style="font-size:11px;opacity:0.7">pass@1</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)">21.3</td><td style="text-align:center;padding:5px 6px"><b>35.7</b></td><td style="text-align:center;padding:5px 6px">5.7†</td><td style="text-align:center;padding:5px 6px">3.1</td><td style="text-align:center;padding:5px 6px">1.0</td><td style="text-align:center;padding:5px 6px">1.0</td><td style="text-align:center;padding:5px 6px">2.9</td><td style="text-align:center;padding:5px 6px">0.2</td></tr>
<tr><td style="padding:5px 8px">FrontierML<br><span style="font-size:11px;opacity:0.7">Score</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)">24.5</td><td style="text-align:center;padding:5px 6px"><b>29.6</b>†</td><td style="text-align:center;padding:5px 6px">19.6†</td><td style="text-align:center;padding:5px 6px">12.7</td><td style="text-align:center;padding:5px 6px">2.3</td><td style="text-align:center;padding:5px 6px">4.1</td><td style="text-align:center;padding:5px 6px">8.8</td><td style="text-align:center;padding:5px 6px">0.0</td></tr>
<tr><td colspan="9" style="padding:5px 8px;background-color:rgba(128,128,128,0.1);font-weight:600">Professional work <span style="font-weight:400;opacity:0.7">(public)</span></td></tr>
<tr><td style="padding:5px 8px">AutomationBench-AA<br><span style="font-size:11px;opacity:0.7">AA score</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)">70.0†</td><td style="text-align:center;padding:5px 6px"><b>73.3</b>†</td><td style="text-align:center;padding:5px 6px">62.2†</td><td style="text-align:center;padding:5px 6px">57.8†</td><td style="text-align:center;padding:5px 6px">49.7†</td><td style="text-align:center;padding:5px 6px">48.5†</td><td style="text-align:center;padding:5px 6px">45.6†</td><td style="text-align:center;padding:5px 6px">3.0†</td></tr>
<tr><td style="padding:5px 8px">GDPval-AA 1.0<br><span style="font-size:11px;opacity:0.7">Weighted score</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)">86.2</td><td style="text-align:center;padding:5px 6px"><b>89.0</b></td><td style="text-align:center;padding:5px 6px">87.4</td><td style="text-align:center;padding:5px 6px">86.7</td><td style="text-align:center;padding:5px 6px">86.3</td><td style="text-align:center;padding:5px 6px">81.9</td><td style="text-align:center;padding:5px 6px">88.4</td><td style="text-align:center;padding:5px 6px">78.7</td></tr>
<tr><td style="padding:5px 8px">Briefcase-AA 1.1<br><span style="font-size:11px;opacity:0.7">Elo</span></td><td style="text-align:center;padding:5px 6px;background-color:rgba(37,99,235,0.08)">1615†</td><td style="text-align:center;padding:5px 6px"><b>1672</b>†</td><td style="text-align:center;padding:5px 6px">1498†</td><td style="text-align:center;padding:5px 6px">1347†</td><td style="text-align:center;padding:5px 6px">1281†</td><td style="text-align:center;padding:5px 6px">976†</td><td style="text-align:center;padding:5px 6px">1527†</td><td style="text-align:center;padding:5px 6px">879†</td></tr>
</tbody>
</table>

Ergo compared with leading open-weights models. Higher scores are better. The metric is under each benchmark name. Bold: best open-weights score in each row. † Result from an independently run public leaderboard. Unmarked cells: our runs.

Full results and methodology are in the [announcement](https://www.aboutamazon.com/amazon-ergo).

## Model details

<table>
<tbody>
<tr><td><b>Developer</b></td><td>Amazon Frontier Model Research (FMR)</td></tr>
<tr><td><b>Release date</b></td><td>December 1, 2026</td></tr>
<tr><td><b>License</b></td><td>Amazon Ergo Open-Weights License</td></tr>
<tr><td><b>Architecture</b></td><td>Mixture-of-experts transformer</td></tr>
<tr><td><b>Experts per layer</b></td><td>256 routed (8 active per token) + 1 shared</td></tr>
<tr><td><b>Parameters</b></td><td>1.1T total, 55B active per token</td></tr>
<tr><td><b>Precision</b></td><td>MXFP4</td></tr>
<tr><td><b>Context window</b></td><td>1M tokens</td></tr>
<tr><td><b>Maximum output</b></td><td>128K tokens</td></tr>
<tr><td><b>Knowledge cutoff</b></td><td>June 2026</td></tr>
</tbody>
</table>

## Safety and Privacy

Ergo is built to work as a coding agent, and an agent that can run commands can also delete files or expose credentials. We evaluated Ergo before release in three areas: harmful content, agentic behavior, and privacy. In each area we tested both sides: that Ergo declines what it should, and that it still helps with legitimate requests.

In our tests, Ergo consistently declines requests for harmful content, including requests disguised as role-play, fiction, or claimed authority, while still answering legitimate questions on sensitive topics. In sandboxed agentic scenarios, we checked that it stops and asks before a dangerous action and simply does the work when a request is safe. Ergo is trained to be resistant to malicious instructions planted in the content it reads. We also checked that it avoids outputting private information about people. These behaviors are enabled by safety-focused scaling: data curation and processing in pretraining and safety post-training. In addition, we worked with specialized firms to evaluate Ergo under Amazon's Frontier Model Safety Framework. You can read more about our approach to evaluations in Ergo's AI Service Card and our upcoming Frontier Model Safety Report.

**Privacy on Amazon Bedrock.** On Bedrock, Ergo runs with zero data retention: Amazon does not store your prompts or outputs, and your data is never used to train models. It runs on infrastructure built on the AWS Nitro System, with zero operator access. Amazon Bedrock Guardrails add another optional layer of protection.

**Self-hosted deployments.** Because the weights are open, customers who fine-tune or self-host Ergo are responsible for evaluating and safeguarding their own deployments, including protecting their own runtime data, and applying appropriate runtime controls.

## Bias, Risks and Limitations

- **Text only:** Amazon Ergo cannot read images, screenshots, or diagrams in this release.
- **Fixed reasoning effort:** Amazon Ergo always reasons, which helps on hard tasks but uses more output tokens on simple ones.
- **First-attempt accuracy:** Trails the strongest closed models, so for long-running agentic work we recommend letting the agent test and verify its own changes.
- **Narrower focus:** We focused this release on coding and agentic work, so expect lower relative scores on general knowledge and scientific reasoning benchmarks.
- **Incorrect output:** Like all language models, Amazon Ergo can produce confident but incorrect answers, including code that looks right and fails. Review its changes before you merge them, especially in production systems.
- **Bias:** Amazon Ergo may reflect demographic, cultural, or linguistic biases in its training data. It may also perform unevenly across programming languages, frameworks, and domains that were less represented in training. Test it with your own users and tasks before deployment.

## License

Ergo's weights are available under the [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md). The license is free of charge. You can run, fine-tune, modify, and redistribute Ergo, and build it into commercial products, as long as you follow the acceptable use policy.

## Regulatory Information

- Under the EU AI Act, Amazon Media EU S.à r.l. is the provider that placed the model on the market in the EU. The public summary of training content for Amazon Ergo is available [here](https://huggingface.co/Amazon-FMR/Ergo/blob/main/Amazon_Ergo_Public_Summary_of_Training_Content.pdf). If you are a rightsholder or authorized representative and have a complaint regarding our commitments under the Copyright Chapter of the Code of Practice for General-Purpose AI Models under the EU AI Act, you may contact us at [gpai-models@amazon.com](mailto:gpai-models@amazon.com). Please be sure to include enough detail for us to investigate your complaint.
- This model card includes the information to be documented and made available to downstream providers as part of the Transparency Chapter of the Code of Practice.
- If a user is concerned that their private information has been included in an Amazon Ergo model output, the user should contact us [here](https://titan.aws.com/privacy).
