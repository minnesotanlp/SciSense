# SciSense

### Structure Liberates: How Constrained Sensemaking Produces More Novel Research Output

**James Mooney, Zae Myung Kim, Young-Jun Lee, Dongyeop Kang**  
University of Minnesota

[Website](https://minnesotanlp.github.io/SciSense) | [Code](https://github.com/minnesotanlp/SciSense) | [Hugging Face Collections](https://huggingface.co/collections/minnesotanlp/scisense)

## Overview

SciSense is a sensemaking-grounded framework for scientific ideation that models research planning as a structured sequence of cognitive stages rather than a one-shot prompt. This repository is the skeleton home for the full SciSense project codebase and will eventually contain the implementation for the models, data pipelines, and research systems described in the paper.

## Abstract

Scientific discovery is an extended process of ideation, yet many current systems treat this phase as a brief preamble despite its central role in research. SciSense operationalizes ideation as structured sensemaking, constructs large-scale citation-conditioned research trajectories, and distills those trajectories into smaller models for research planning. The project studies both reconstruction of known research directions from cited work and forward-looking trajectory generation from the same evidence, with the broader goal of improving novelty, diversity, and downstream research artifact quality.

## Introduction

Scientific discovery is not a one-shot generation problem. SciSense frames upstream research planning as a structured reasoning process in which models survey prior work, organize evidence, form hypotheses, and refine a concrete direction before downstream execution begins.

Starting from citation neighborhoods rather than completed papers, SciSense builds paired **Target** and **Infer** trajectories and uses them to study how constrained sensemaking shapes the quality and novelty of generated research programs. This repository will serve as the long-term home for those components as the full project is released.

## SciSense Framework

SciSense centers research ideation around citation-grounded trajectories rather than finished papers. The project:

- collects citation neighborhoods and associated source material,
- generates structured sensemaking trajectories from those citations,
- distills those trajectories into smaller planning-oriented models, and
- studies whether stronger upstream reasoning improves downstream research artifact generation.

At a high level, the framework separates two supervision settings:

- **Target**: reconstruct a plausible ideation path from cited work to a known contribution.
- **Infer**: generate new forward-looking research directions from the same citation evidence.

This framing makes the planning process explicit and measurable, rather than leaving it implicit inside a single large model response.

## Findings

The current project framing emphasizes that stronger structure in the ideation process does not reduce creativity. Instead, SciSense studies whether constrained, citation-grounded sensemaking can produce research trajectories that are both higher quality and more novel.

Across the paper and website, the key themes are:

- structured upstream reasoning improves trajectory quality while maintaining or expanding exploration,
- citation-grounded trajectories provide a cleaner substrate for evaluation than unconstrained planning,
- and stronger planning signals can propagate downstream to better research artifacts and coding-agent outputs.

## Example Research Trajectories

The SciSense project page includes sensemaking-annotated example trajectories built from citation neighborhoods. These examples are intended to show how research programs can be decomposed into explicit stages of evidence gathering, framing, hypothesis formation, elaboration, questioning, reframing, and presentation.

For the live examples and annotations, see the website:

- https://minnesotanlp.github.io/SciSense

## Research Trajectory Generation

The website also includes an interactive research trajectory generation interface that accepts cited papers, extracts and filters their text, and produces citation-grounded SciSense-style trajectories with sensemaking annotations. Monitoring and archived generations are also surfaced there as part of the broader project demonstration.

This repository will eventually contain the full code supporting that workflow as the project is prepared for release.

## Resources

- **Project Website:** https://minnesotanlp.github.io/SciSense
- **GitHub Repository:** https://github.com/minnesotanlp/SciSense
- **Hugging Face Collections:** https://huggingface.co/collections/minnesotanlp/scisense

## Repository Status

This is currently a skeleton research repository. It is intended to become the primary home for the full SciSense project code, models, data interfaces, and supporting research infrastructure, but at present it is serving as a project landing repository rather than a runnable software release.

## Acknowledgements

This material is based upon work supported by the National Science Foundation (NSF) and the National Artificial Intelligence Research Resource (NAIRR) under Grant No. NAIRR240308. Any opinions, findings, conclusions, or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of NSF or NAIRR.
