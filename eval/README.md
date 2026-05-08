# Evaluation Experiments

This directory contains the evaluation-side scripts for the SciPhi paper experiments. Source code and job wrappers live here; generated outputs, caches, plots, and logs are expected to live outside git, usually under `/lustre/fs0/scratch/jmooney/sciphi-data/eval`.

Run Python modules from the repository root so imports resolve as `eval...`:

```bash
cd /home/jmooney/sciphi-prod
```

## Quick Start

For the paper diversity evaluation on the original cluster:

```bash
export HF_TOKEN=<your-huggingface-token>
cd /home/jmooney/sciphi-prod/eval
generation/diversity_baseline/submit_diversity_jobs.sh
experiments/diversity_embedding_metrics/submit_all_embedding_metric_shards.sh
sbatch experiments/diversity_llm_judge/run_llm_judge_eval.sbatch
```

For a smaller local smoke run, bypass Slurm and call the modules directly from the repo root:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.generation.diversity_baseline.gen_diversity_outputs \
  --model_idx 1 \
  --split test \
  --num_instances_per_dataset 2 \
  --num_samples_per_input 2

python -m eval.experiments.diversity_embedding_metrics.compute_self_bleu \
  --directories Q303-I-None \
  --max-bundles 4
```

The direct commands still need the same data, checkpoints, Python dependencies, and GPU resources as the Slurm jobs unless you are running postprocessing-only scripts.

## Prerequisites

The original jobs assume:

- A clone of the top-level repo with this directory at `eval/`.
- The SFT/RL/sensemaking code available in sibling top-level directories, because generation imports project modules such as `sft.data_loader`.
- Dataset pickles under `$SCISENSE_DATASET_ROOT` or `/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/datasets`.
- Hugging Face checkpoints under `$SCISENSE_HF_CHECKPOINT_ROOT` or `/lustre/fs0/scratch/shared/final_model_checkpoints`.
- A writable evaluation output root under `$SCISENSE_EVAL_ROOT` or `/lustre/fs0/scratch/jmooney/sciphi-data/eval`.
- `HF_TOKEN` for gated models and model downloads.

GPU generation and LLM-judge jobs require CUDA plus the same class of dependencies as the cluster containers: PyTorch, Transformers, vLLM, NeMo/SFT project dependencies, and access to the model checkpoint directories. Embedding metrics require PyTorch, Transformers, `sentence-transformers`, `bert-score`, and the relevant embedding/checkpoint models. CPU-only aggregation scripts require only standard Python plus the project package.

The Slurm wrappers use NVIDIA container images such as:

- `/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+nemo+25.11.sqsh`
- `/lustre/fs0/scratch/jmooney/sqsh-files/nvidia+vllm+25.09-py3.sqsh`

Outside that cluster, replace the container directives with your local Docker, Apptainer, Conda, or virtualenv setup.

## Environment Variables

Most paper defaults are centralized in `common/paper_registry.py`. Override these variables when running on a different filesystem:

| Variable | Purpose | Default |
| --- | --- | --- |
| `HF_TOKEN` | Hugging Face auth for gated models and downloads. | required by most GPU jobs |
| `SCISENSE_DATA_ROOT` | Root for all data artifacts. | `/lustre/fs0/scratch/jmooney/sciphi-data` |
| `SCISENSE_EVAL_ROOT` | Root for evaluation outputs. | `$SCISENSE_DATA_ROOT/eval` |
| `SCISENSE_DIVERSITY_OUTPUT_ROOT` | Repeated-sample generation outputs. | `$SCISENSE_EVAL_ROOT/diversity_outputs` |
| `SCISENSE_DATASET_ROOT` | Dataset pickle directory. | `$SCISENSE_DATA_ROOT/sft_results/datasets` |
| `SCISENSE_HF_CHECKPOINT_ROOT` | Hugging Face checkpoint root. | `/lustre/fs0/scratch/shared/final_model_checkpoints` |
| `SCISENSE_JUDGE_MODEL_PATH` | Diversity LLM judge checkpoint. | Qwen3.5-35B-A3B-FP8 cache path |
| `SCISENSE_EMBEDDING_MODEL` | Full embedding diversity model. | `jinaai/jina-embeddings-v3` |

The `.sbatch` scripts also set cache variables such as `HF_HOME`, `TRANSFORMERS_CACHE`, `XDG_CACHE_HOME`, `PIP_CACHE_DIR`, `TMPDIR`, and `VLLM_CACHE_ROOT`. For non-Slurm runs, set these to writable local paths if your default home directory is small or not writable.

## Data and Output Layout

Diversity generation expects paired dataset pickles:

```text
$SCISENSE_DATASET_ROOT/test_target.pkl
$SCISENSE_DATASET_ROOT/test_infer.pkl
```

You can point at alternative files with `--target_pkl` and `--infer_pkl`.

Each generated model directory should look like:

```text
$SCISENSE_DIVERSITY_OUTPUT_ROOT/<model>/
  input_<source_id>_<target|infer>.txt
  ground_truth_<source_id>_<target|infer>.txt
  generation_<source_id>_<target|infer>_sample0.txt
  generation_<source_id>_<target|infer>_sample1.txt
  ...
```

Main paper outputs are written to:

- `$SCISENSE_DIVERSITY_OUTPUT_ROOT/<model>/` for repeated generations.
- `$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/` for Self-BLEU, BERTScore, Sentence Mover's Similarity, and diversity tables.
- `$SCISENSE_DIVERSITY_OUTPUT_ROOT/llm_judge_instance_scores.jsonl` and related CSV/Markdown tables for the diversity LLM judge.
- `metrics/stage_annotation/stage_annotation_results/` by default for automatic stage-frequency outputs.
- `$SCISENSE_EVAL_ROOT/code_generation_artifacts/` by default for downstream code-generation manifests and rendered prompts.

Generated `.txt`, `.pkl`, `.npz`, `.png`, `.pdf`, `.csv`, JSONL result files, and logs are intentionally not tracked in this repo.

## Paper Evaluation Scope

The paper-facing configuration lives in `common/paper_registry.py`. It defines:

- Diversity generation defaults: `test` split, 100 citation sets per `target`/`infer`, 5 stochastic samples per set.
- Active model matrix: Qwen, Gemma, and Llama instruction variants across `None`, `Infer`, `Both`, and `Target`.
- Embedding model default: `jinaai/jina-embeddings-v3`.
- Diversity LLM judge default: `SCISENSE_JUDGE_MODEL_PATH`, falling back to the Qwen3.5-35B-A3B-FP8 path used by the paper.
- Downstream code-generation defaults: `gpt-5.3-codex`, high reasoning, web disabled, five cited-work sets.

Excluded from this directory by request: manual annotation, `metrics/rl_quality/`, and `metrics/sft_ablations/`.

## Running the Paper Experiments

### 1. Generate repeated diversity outputs

On Slurm, submit the full paper model matrix:

```bash
cd /home/jmooney/sciphi-prod/eval
export HF_TOKEN=<your-huggingface-token>
generation/diversity_baseline/submit_diversity_jobs.sh
```

For one model without Slurm:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.generation.diversity_baseline.gen_diversity_outputs \
  --model_idx 1 \
  --split test \
  --num_instances_per_dataset 100 \
  --num_samples_per_input 5 \
  --output_root "$SCISENSE_DIVERSITY_OUTPUT_ROOT"
```

Useful overrides:

- `--model_idx`: model index from `generation/diversity_baseline/gen_diversity_outputs.py`.
- `--split`: `test`, `val`, or `train`; paper default is `test`.
- `--num_instances_per_dataset`: reduce for smoke runs.
- `--num_samples_per_input`: paper default is 5.
- `--target_pkl` and `--infer_pkl`: use nonstandard dataset pickle paths.

### 2. Compute diversity metrics

Self-BLEU is a lightweight text-only metric:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.diversity_embedding_metrics.compute_self_bleu \
  --base-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT" \
  --directories Q303-I-None,Q303-I-Infer,Q303-I-Both,Q303-I-Target \
  --output-jsonl "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/self_bleu.jsonl"
```

BERTScore and Sentence Mover's Similarity are sharded GPU jobs on Slurm:

```bash
cd /home/jmooney/sciphi-prod/eval
export HF_TOKEN=<your-huggingface-token>
experiments/diversity_embedding_metrics/submit_all_embedding_metric_shards.sh
```

One non-Slurm BERTScore shard:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.diversity_embedding_metrics.compute_chunked_bertscore \
  --base-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT" \
  --directory-name Q303-I-None \
  --shard-index 0 \
  --num-shards 2 \
  --output-jsonl "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/bertscore_shards/chunked_bertscore__Q303-I-None__shard0-of-2.jsonl" \
  --bert-score-model microsoft/deberta-xlarge-mnli \
  --device cuda
```

One non-Slurm Sentence Mover's Similarity shard:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.diversity_embedding_metrics.compute_sentence_movers_similarity \
  --base-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT" \
  --directory-name Q303-I-None \
  --shard-index 0 \
  --num-shards 2 \
  --output-jsonl "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/sms_shards/sms__Q303-I-None__shard0-of-2.jsonl" \
  --embedding-model BAAI/bge-m3 \
  --device cuda
```

Aggregate BERTScore and SMS shard files:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.diversity_embedding_metrics.build_embedding_metric_tables \
  --bertscore-input-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/bertscore_shards" \
  --sms-input-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/sms_shards" \
  --output-csv "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/embedding_metric_directory_table.csv" \
  --output-md "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/embedding_metric_directory_table.md"
```

Compute full embedding diversity:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.metrics.output_diversity.output_diversity \
  --base-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT" \
  --out-csv "$SCISENSE_EVAL_ROOT/statistics/output_diversity.csv" \
  --embedding-model "${SCISENSE_EMBEDDING_MODEL:-jinaai/jina-embeddings-v3}"
```

Merge paper-facing diversity metrics:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.diversity_embedding_metrics.build_diversity_table \
  --self-bleu-jsonl "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/self_bleu.jsonl" \
  --embedding-csv "$SCISENSE_EVAL_ROOT/statistics/output_diversity.csv" \
  --bertscore-sms-csv "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/embedding_metric_directory_table.csv" \
  --output-csv "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/paper_diversity_table.csv" \
  --output-md "$SCISENSE_DIVERSITY_OUTPUT_ROOT/embedding_metric_results/paper_diversity_table.md"
```

### 3. Run the diversity LLM judge

To verify prompt rendering without loading the judge model:

```bash
cd /home/jmooney/sciphi-prod/eval
sbatch experiments/diversity_llm_judge/run_llm_judge_eval_prepare_prompts.sbatch
```

To run the full Slurm/vLLM judge:

```bash
cd /home/jmooney/sciphi-prod/eval
export SCISENSE_JUDGE_MODEL_PATH=/path/to/Qwen3.5-35B-A3B-FP8
sbatch experiments/diversity_llm_judge/run_llm_judge_eval.sbatch
```

Direct prompt-prep command for non-Slurm environments:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.diversity_llm_judge.evaluate_llm_judge_instances \
  --base-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT" \
  --model-path "$SCISENSE_JUDGE_MODEL_PATH" \
  --prompt-template "$SCISENSE_DIVERSITY_OUTPUT_ROOT/new_judge_prompt.jinja" \
  --prepare-prompts-only
```

Direct full judge command:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.diversity_llm_judge.evaluate_llm_judge_instances \
  --base-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT" \
  --model-path "$SCISENSE_JUDGE_MODEL_PATH" \
  --prompt-template "$SCISENSE_DIVERSITY_OUTPUT_ROOT/new_judge_prompt.jinja" \
  --tensor-parallel-size 8 \
  --batch-size 12
```

After scoring, rebuild tables if needed:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.diversity_llm_judge.build_llm_judge_tables \
  --scores-jsonl "$SCISENSE_DIVERSITY_OUTPUT_ROOT/llm_judge_instance_scores.jsonl" \
  --output-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT"

python -m eval.experiments.diversity_llm_judge.build_rubric_summary_tables \
  --scores-jsonl "$SCISENSE_DIVERSITY_OUTPUT_ROOT/llm_judge_instance_scores.jsonl" \
  --output-csv "$SCISENSE_DIVERSITY_OUTPUT_ROOT/llm_judge_paper_summary.csv" \
  --output-md "$SCISENSE_DIVERSITY_OUTPUT_ROOT/llm_judge_paper_summary.md"
```

For low-memory runs, first use `--prepare-prompts-only`; for full scoring, lower `--batch-size`, `--max-model-len`, `--max-num-batched-tokens`, or `--tensor-parallel-size` to match available hardware.

### 4. Run automatic sensemaking-stage frequencies

```bash
cd /home/jmooney/sciphi-prod
python -m eval.metrics.stage_annotation.annotate_stages \
  --base-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT" \
  --directories Q32-Target,Q32-Infer \
  --max-per-condition 1000 \
  --output-dir "$SCISENSE_EVAL_ROOT/stage_annotation_results"
```

This script is automatic and heuristic. It does not replace or run the excluded manual annotation analysis.

### 5. Prepare downstream code-generation artifacts

Build a manifest over five matched cited-work sets:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.code_generation.build_manifest \
  --base-dir "$SCISENSE_DIVERSITY_OUTPUT_ROOT" \
  --family Q303-I \
  --conditions None,Infer,Target,Both \
  --sets 5 \
  --output-root "$SCISENSE_EVAL_ROOT/code_generation_artifacts" \
  --output-manifest "$SCISENSE_EVAL_ROOT/code_generation_artifacts/manifest.jsonl"
```

Render prompts and metadata without launching an external coding agent:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.experiments.code_generation.run_code_generation \
  --manifest "$SCISENSE_EVAL_ROOT/code_generation_artifacts/manifest.jsonl"
```

If you have a local command for a coding agent, pass it through `--command-template`. The template receives `{prompt_path}`, `{artifact_dir}`, `{condition}`, and `{set_id}`:

```bash
python -m eval.experiments.code_generation.run_code_generation \
  --manifest "$SCISENSE_EVAL_ROOT/code_generation_artifacts/manifest.jsonl" \
  --command-template 'your-agent --prompt {prompt_path} --output {artifact_dir}'
```

Prepare artifact scoring prompts:

```bash
cd /home/jmooney/sciphi-prod
python -m eval.metrics.downstream_artifacts.score_artifacts \
  --manifest "$SCISENSE_EVAL_ROOT/code_generation_artifacts/manifest.jsonl" \
  --output-dir "$SCISENSE_EVAL_ROOT/code_generation_artifacts/scoring"
```

After external artifact scores are available as JSONL, aggregate them:

```bash
python -m eval.metrics.downstream_artifacts.score_artifacts \
  --manifest "$SCISENSE_EVAL_ROOT/code_generation_artifacts/manifest.jsonl" \
  --output-dir "$SCISENSE_EVAL_ROOT/code_generation_artifacts/scoring" \
  --scores-jsonl "$SCISENSE_EVAL_ROOT/code_generation_artifacts/scoring/artifact_scores_raw.jsonl"
```

## Running Without Slurm

Each `.sbatch` file is mostly environment setup followed by one or more `python -m eval...` commands. To run outside Slurm:

1. Start from the final `python -m ...` command in the wrapper.
2. Export the same data/cache variables in your shell.
3. Replace `#SBATCH`, `--container-image`, and `--container-mounts` with your local container or virtualenv.
4. Replace hardcoded `/home/jmooney/sciphi-prod` and `/lustre/...` paths with your local repo and data roots.
5. Reduce scale for smoke tests before running the full paper matrix.

Useful scale-down flags:

- Generation: `--num_instances_per_dataset`, `--num_samples_per_input`, `--model_idx`.
- Self-BLEU: `--directories`, `--max-bundles`.
- BERTScore/SMS: `--directory-name`, `--shard-index`, `--num-shards`, `--device`.
- LLM judge: `--max-pairs`, `--prepare-prompts-only`, `--batch-size`, `--tensor-parallel-size`.
- Stage annotation: `--directories`, `--max-per-condition`.
- Code generation: `--sets`, `--family`, `--conditions`.

For CPU-only postprocessing, use aggregation scripts such as `build_embedding_metric_tables.py`, `build_diversity_table.py`, `build_llm_judge_tables.py`, `build_rubric_summary_tables.py`, and `score_artifacts.py` after the upstream JSONL/CSV files exist.

## Layout

| Area | Purpose |
| --- | --- |
| `model_export/` | Convert trained NeMo checkpoints to Hugging Face format. |
| `generation/validation/` | Generate validation-set research-plan outputs. |
| `generation/diversity_baseline/` | Generate repeated samples for baseline diversity evaluation. |
| `generation/diversity_walk/` | Generate citation-walk perturbation diversity outputs and verify run counts. |
| `generation/diversity_random_s2orc/` | Generate diversity outputs from random S2ORC papers. |
| `metrics/output_diversity/` | Score generation consistency/diversity from repeated samples. |
| `metrics/embedding_walk/` | Compute and plot embedding metrics for citation-walk sweeps. |
| `metrics/embedding_random_s2orc/` | Compute and plot embedding metrics for random-S2ORC outputs. |
| `metrics/faithfulness/` | Compare generations to source papers and cited papers. |
| `metrics/llm_judge_research_plans/` | Legacy citation and replication judges, not the paper diversity rubric. |
| `metrics/stage_annotation/` | Automatic sensemaking-stage frequency analysis for Target vs Infer trajectories. |
| `metrics/downstream_artifacts/` | Prepare and aggregate downstream code-generation artifact scores. |
| `experiments/q303_i_visualization/` | Q303-I per-condition t-SNE and distance visualization utilities copied from `diversity_outputs`. |
| `experiments/q303_i_comparison/` | Q303-I Both-vs-None and combined-condition plots copied from `diversity_outputs`. |
| `experiments/diversity_embedding_metrics/` | Self-BLEU, chunked BERTScore, Sentence Mover's Similarity, and shard aggregation. |
| `experiments/diversity_llm_judge/` | Diversity-output LLM judge pipeline and paper rubric summaries. |
| `experiments/code_generation/` | Downstream coding-agent prompt construction and execution manifest for paper code-generation evaluation. |
| `experiments/annotation/` | Annotation-set builder copied from `diversity_outputs`; manual annotation analysis is out of scope here. |
| `statistics/` | Generation statistics utilities. |

## Experiment Inventory

| Experiment | Main scripts | Submit/run command | Inputs | Outputs |
| --- | --- | --- | --- | --- |
| Model export | `model_export/nemo_to_hf_latest.py` | `sbatch model_export/export_hf_model.sbatch --model_idx <idx>` | SFT result configs/checkpoints | Hugging Face model directories |
| Validation generation | `generation/validation/gen_valid_outputs.py` | `generation/validation/submit_all_generation_jobs.sh` | validation target/infer datasets and model configs | `final_example_outputs` |
| Baseline diversity generation | `generation/diversity_baseline/gen_diversity_outputs.py` | `generation/diversity_baseline/submit_diversity_jobs.sh` | fixed held-out test subset | `diversity_outputs/<model>` |
| Citation-walk diversity generation | `generation/diversity_walk/gen_diversity_walk_outputs.py` | `generation/diversity_walk/submit_diversity_walk_jobs.sh` | citation network plus validation subset | `diversity_walk_outputs/walk_steps_*` |
| Random-S2ORC diversity generation | `generation/diversity_random_s2orc/gen_random_s2orc_diversity_outputs.py` | `generation/diversity_random_s2orc/submit_random_s2orc_diversity_jobs.sh` | random S2ORC papers | `diversity_random_s2orc_outputs` |
| Output diversity scoring | `metrics/output_diversity/output_diversity.py` | direct `python -m` or `metrics/output_diversity/run_diversity_eval.sbatch` | `diversity_outputs` | diversity statistics CSVs |
| Walk embedding metrics | `metrics/embedding_walk/compute_walk_embedding_metrics.py`, `plot_walk_embedding_metrics.py` | `metrics/embedding_walk/submit_walk_embedding_compute_jobs.sh`, then `submit_walk_embedding_plot_job.sh` | `diversity_walk_outputs` | `analysis_cache/walk_embedding_metrics_v1` and plots |
| Random-S2ORC embedding metrics | `metrics/embedding_random_s2orc/compute_random_s2orc_embedding_metrics.py`, `plot_random_s2orc_embedding_metrics.py` | `metrics/embedding_random_s2orc/submit_random_s2orc_embedding_compute_jobs.sh` | `diversity_random_s2orc_outputs` | `analysis_cache/random_s2orc_embedding_metrics_v1` and plots |
| Faithfulness to source paper | `metrics/faithfulness/faithfulness_novelty_paper.py` | `sbatch metrics/faithfulness/run_faithfulness_paper.sbatch` | `final_example_outputs`, S2ORC papers | `statistics/faithfulness_novelty_paper.csv` |
| Faithfulness to cited papers | `metrics/faithfulness/faithfulness_novelty_cited.py` | `sbatch metrics/faithfulness/run_faithfulness_cited.sbatch` | `final_example_outputs`, citation network, S2ORC papers | `statistics/faithfulness_novelty_cited.csv` |
| Legacy research-plan LLM judges | `metrics/llm_judge_research_plans/llm_citation_evaluation.py`, `llm_replication_evaluation.py` | `sbatch metrics/llm_judge_research_plans/run_llm_citation_eval.sbatch` or `run_llm_replication_eval.sbatch` | generated validation outputs | judge score files |
| Q303-I t-SNE visualization | `experiments/q303_i_visualization/Q303-I-*/embed_and_visualize.py` | per-condition `run_embedding.sbatch` files | `diversity_outputs/Q303-I-*` | embeddings caches and t-SNE plots in the data folders |
| Q303-I Both-vs-None comparison | `experiments/q303_i_comparison/compare_q303_i_both_vs_none.py` | `sbatch experiments/q303_i_comparison/run_compare_q303_i_both_vs_none.sbatch` | `diversity_outputs/Q303-I-Both`, `Q303-I-None` | comparison t-SNE plot |
| Q303-I combined plots | `experiments/q303_i_comparison/generate_q303_i_combined_plots.py` | `sbatch experiments/q303_i_comparison/run_q303_i_combined_plots.sbatch` | all `diversity_outputs/Q303-I-*` folders | combined t-SNE and distance plots |
| Self-BLEU diversity | `experiments/diversity_embedding_metrics/compute_self_bleu.py` | `python -m eval.experiments.diversity_embedding_metrics.compute_self_bleu` | `diversity_outputs/<paper model>` | `embedding_metric_results/self_bleu.jsonl` |
| Chunked embedding diversity metrics | `experiments/diversity_embedding_metrics/compute_chunked_bertscore.py`, `compute_sentence_movers_similarity.py`, `build_diversity_table.py` | `experiments/diversity_embedding_metrics/submit_all_embedding_metric_shards.sh` | `diversity_outputs/<paper model>` | BERTScore, SMS, and paper diversity tables |
| Diversity-output LLM judge | `experiments/diversity_llm_judge/evaluate_llm_judge_instances.py`, `build_rubric_summary_tables.py` | `sbatch experiments/diversity_llm_judge/run_llm_judge_eval.sbatch` | `diversity_outputs/<paper model>` and judge prompt template | LLM judge JSONL, wide/long score tables, paper rubric summary |
| Sensemaking stage frequencies | `metrics/stage_annotation/annotate_stages.py` | `python -m eval.metrics.stage_annotation.annotate_stages --directories Q32-Target,Q32-Infer` | Target/Infer trajectory outputs | stage long-form annotations and frequency CSVs |
| Downstream code generation | `experiments/code_generation/build_manifest.py`, `run_code_generation.py` | build manifest, render prompts, then run the configured coding-agent command | five matched cited-work sets and plan conditions | runnable artifact directories plus prompt/metadata records |
| Downstream artifact scoring | `metrics/downstream_artifacts/score_artifacts.py` | `python -m eval.metrics.downstream_artifacts.score_artifacts --manifest <manifest> --output-dir <dir>` | generated artifact manifest and optional score JSONL | Claude-ready scoring prompts and aggregated scores |
| Annotation set | `experiments/annotation/build_annotation_set.py` | `python -m eval.experiments.annotation.build_annotation_set` | `diversity_outputs/Q*` and S2ORC papers | annotation review set and indexes |

## Troubleshooting

- `ModuleNotFoundError: eval` usually means you are running from the wrong directory. Run from the top-level repo or set `PYTHONPATH` to include it.
- Missing `sft` imports mean the top-level SFT code is unavailable or the repo root is not on `PYTHONPATH`.
- Missing dataset pickles mean `SCISENSE_DATASET_ROOT` is wrong or the split files have not been prepared. Pass `--target_pkl` and `--infer_pkl` for generation if needed.
- Missing checkpoints mean `SCISENSE_HF_CHECKPOINT_ROOT` does not contain the expected model directory names, or `SCISENSE_JUDGE_MODEL_PATH` is unset for judge runs.
- Hugging Face authorization failures usually require `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or `HF_HUB_TOKEN` in the environment.
- CUDA out-of-memory failures usually require smaller batch sizes, fewer shards per process, shorter max token limits, or smaller tensor parallel settings.
- Non-cluster path failures come from hardcoded paths in `.sbatch` files. Prefer direct `python -m` commands with `SCISENSE_*` variables, or edit local wrapper copies.
- If a result table is empty, first inspect whether the expected upstream JSONL/CSV files exist and whether model directory names match the registry in `common/paper_registry.py`.

## Notes

- GPU/Slurm jobs expect the same Lustre mounts and containers used by the original scripts.
- Jobs that need gated Hugging Face access require `HF_TOKEN`; tokens are not stored in scripts.
- The copied `diversity_outputs` utilities are source-only copies. Generated outputs and logs should stay in the configured evaluation output roots.
