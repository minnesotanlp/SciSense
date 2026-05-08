<div align="center">


## Structure Liberates: How Constrained Sensemaking Produces More Novel Research Output

**James Mooney · Zae Myung Kim · Young-Jun Lee · Dongyeop Kang**  
University of Minnesota

<p>
  <a href="https://arxiv.org/abs/2605.00557"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2605.00557-b31b1b.svg"></a>
  <a href="https://minnesotanlp.github.io/SciSense"><img alt="Website" src="https://img.shields.io/badge/Website-SciSense-2f7d6b.svg"></a>
  <a href="https://github.com/minnesotanlp/SciSense"><img alt="Code" src="https://img.shields.io/badge/Code-GitHub-24292f.svg"></a>
  <a href="https://huggingface.co/collections/minnesotanlp/scisense"><img alt="Hugging Face" src="https://img.shields.io/badge/🤗%20Hugging%20Face-Models%20%26%20Dataset-ffcc4d.svg"></a>
</p>

<img src="assets/readme/fig-motivation.png" alt="SciSense motivation: upstream sensemaking guides downstream research artifacts" width="780">

</div>

## Overview

Scientific discovery is an extended process of ideation: researchers survey prior work, form hypotheses, refine reasoning, and only then move into implementation. Current LLM-driven research agents often compress this upstream phase into a short prompt. **SciSense** instead treats research planning as structured, citation-grounded sensemaking.

SciSense operationalizes ideation as a sequence of sensemaking stages, constructs **SciSense-Traj**, a 100K-scale dataset of citation-conditioned research trajectories, and distills those trajectories into **SciSense-LM**, a family of planning-oriented language models. The central finding is counterintuitive: stronger, outcome-anchored structure can produce research trajectories that are both higher quality and more diverse.

## Method

SciSense separates scientific planning from downstream execution. Given cited works, the framework generates structured trajectories under three supervision settings:

| Setting | Description |
| --- | --- |
| **Target** | Reconstruct a plausible ideation path from cited work to a known contribution. |
| **Infer** | Generate new forward-looking research directions from the same citation evidence. |
| **Both** | Train on both reconstructive and generative trajectories. |

<p align="center">
  <img src="assets/scisense_intro_animation_v2.gif" alt="Animated SciSense trajectory generation interface" width="720">
</p>

The implementation in this repository follows the paper pipeline:

1. Prepare S2ORC data and citation lookup tables.
2. Generate citation-conditioned Target and Infer sensemaking trajectories.
3. Fine-tune SciSense-LM variants on Target, Infer, and Both trajectory sets.
4. Evaluate trajectory quality, diversity, stage structure, citation behavior, and downstream artifact quality.

## Key Results

- Target-trained models achieve higher aggregate trajectory quality than Infer-trained models.
- Target trajectories are more diverse under multiple automatic diversity metrics.
- Target plans emphasize constructive sensemaking stages such as schema formation and elaboration.
- Better upstream trajectories improve downstream coding-agent artifacts, including executability and judged research quality.

## Repository Structure

```text
.
├── data-curation/   # S2ORC download, splitting, hash tables, and citation alignment
├── sensemaking/     # High-throughput citation-neighborhood trajectory generation
├── sft/             # Supervised fine-tuning workflows for SciSense-LM variants
├── eval/            # Diversity, quality, stage, judge, and downstream artifact evaluation
└── paper/           # LaTeX source, figures, prompts, and paper assets
```

| Workflow | Directory | What to read first |
| --- | --- | --- |
| Data preparation | `data-curation/` | [`data-curation/README.md`](data-curation/README.md) |
| Trajectory generation | `sensemaking/` | [`sensemaking/README.md`](sensemaking/README.md) |
| Supervised fine-tuning | `sft/` | [`sft/README.md`](sft/README.md) |
| Paper evaluations | `eval/` | [`eval/README.md`](eval/README.md) |

Most workflows were developed for a DGX/Slurm environment with shared S2ORC data, local Hugging Face model snapshots, and external scratch storage. Generated datasets, checkpoints, logs, metric tables, and downstream artifacts are intentionally expected outside the git checkout.

## Resources

The released SciSense models and dataset are available through the Hugging Face collection:

- https://huggingface.co/collections/minnesotanlp/scisense

Project examples, annotations, and live resources are available on the website:

- https://minnesotanlp.github.io/SciSense

The paper is available on arXiv:

- https://arxiv.org/abs/2605.00557

This release focuses on the supervised fine-tuning and evaluation workflows above. The reinforcement learning / GRPO post-training experiments discussed in the paper are not included in this repository release.

## Citation

```bibtex
@misc{mooney2026structureliberates,
  title = {Structure Liberates: How Constrained Sensemaking Produces More Novel Research Output},
  author = {Mooney, James and Kim, Zae Myung and Lee, Young-Jun and Kang, Dongyeop},
  year = {2026},
  eprint = {2605.00557},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2605.00557}
}
```

## Acknowledgements

This material is based upon work supported by the National Science Foundation (NSF) and the National Artificial Intelligence Research Resource (NAIRR) under Grant No. NAIRR240308. Any opinions, findings, conclusions, or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of NSF or NAIRR.
