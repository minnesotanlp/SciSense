from pathlib import Path
import shutil
import os
import argparse
from nemo.collections.llm import export_ckpt
import re


def clear_attention_env_vars():
    """
    Unset attention backend env vars to avoid conflicts with megatron.
    Must be called before each export since different model families
    (Gemma vs Qwen) require different attention backend settings.
    """
    for var in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        os.environ.pop(var, None)

# ---------------------------------------------------------------------
# Base paths
# ---------------------------------------------------------------------


models_dict = {
    # Models without any training
    0: ("Q4-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=True/saved_models/model-step=2"),
    1: ("Q303-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=True/saved_models/model-step=2"),
    2: ("G4-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-4b-it_scan_inferred=False_scan_target=True/saved_models/model-step=2"),
    3: ("G27-I-None", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=True/saved_models/model-step=2"),
    
    # Models trained on both
    4: ("Q4-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=True/saved_models/model-step=2500"),
    5: ("Q303-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=True/saved_models/model-step=5000"),
    6: ("G4-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=True_scan_target=True/saved_models/model-step=1666"), 
    7: ("G27-I-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=True/saved_models/model-step=1666"),
    8: ("Q4-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=True_scan_target=True/saved_models/model-step=2500"),
    9: ("Q32-Both", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=True_scan_target=True/saved_models/model-step=5000"),

    # Models trained on inference only
    10: ("Q4-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=True_scan_target=False/saved_models/model-step=1250"),
    11: ("Q303-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=True_scan_target=False/saved_models/model-step=2500"),
    12: ("G4-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=True_scan_target=False/saved_models/model-step=1666"),
    13: ("G27-I-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-27b-it_scan_inferred=True_scan_target=False/saved_models/model-step=1666"),
    14: ("Q4-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=True_scan_target=False/saved_models/model-step=1250"),
    15: ("Q32-Infer", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=True_scan_target=False/saved_models/model-step=2500"),

    # Models trained on target only
    16: ("Q4-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=False_scan_target=True/saved_models/model-step=1250"),
    17: ("Q303-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=Qwen_Qwen3-30B-A3B-Instruct-2507_scan_inferred=False_scan_target=True/saved_models/model-step=2500"),
    18: ("G4-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/instruct_variations/_model_name=google_gemma-3-4b-it_scan_inferred=False_scan_target=True/saved_models/model-step=2500"),
    19: ("G27-I-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/init_model_saving/_model_name=google_gemma-3-27b-it_scan_inferred=False_scan_target=True/saved_models/model-step=833"),
    20: ("Q4-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-4B_scan_inferred=False_scan_target=True/saved_models/model-step=1250"),
    21: ("Q32-Target", "/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/Qwen235B_outputs_large_run/model_variations_full_eospatch/_model_name=Qwen_Qwen3-32B_scan_inferred=False_scan_target=True/saved_models/model-step=2500")
}


NEMO_CACHE = Path("/lustre/fs0/scratch/jmooney/.cache/nemo/models")

HF_OUT_BASE = Path("/lustre/fs0/scratch/shared/final_model_checkpoints")

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def get_context_path_from_source(source_path: str) -> Path:
    """
    Derive the NeMo context directory from the source megatron path.

    Extracts model name from path patterns like:
      _model_name=Qwen_Qwen3-4B_scan_inferred=...
      _model_name=Qwen_Qwen3-4B-Instruct-2507_scan_inferred=...
      _model_name=google_gemma-3-4b-it_scan_inferred=...

    Available contexts in NEMO_CACHE:
      Qwen/: Qwen3-30B-A3B, Qwen3-32B, Qwen3-4B
      google/: gemma-3-27b-it, gemma-3-27b-pt, gemma-3-4b-it, gemma-3-4b-pt, gemma-3-1b-pt

    Instruct variants share context with their base model:
      Qwen3-4B-Instruct-2507 -> Qwen3-4B
      Qwen3-30B-A3B-Instruct-2507 -> Qwen3-30B-A3B
    """
    m = re.search(r"_model_name=([^/]+?)_scan_inferred=", source_path)
    if not m:
        raise ValueError(f"Cannot parse model name from path: {source_path}")

    model_name_full = m.group(1)

    if model_name_full.startswith("google_"):
        name = model_name_full.replace("google_", "")
        return NEMO_CACHE / "google" / name / "context"

    if model_name_full.startswith("Qwen_"):
        name = model_name_full.replace("Qwen_", "")
        # Strip -Instruct-XXXX suffix to get base model name for context
        # e.g., Qwen3-4B-Instruct-2507 -> Qwen3-4B
        #       Qwen3-30B-A3B-Instruct-2507 -> Qwen3-30B-A3B
        name = re.sub(r"-Instruct-\d+$", "", name)
        return NEMO_CACHE / "Qwen" / name / "context"

    raise ValueError(f"Unknown model family in path: {source_path}")


def stage_context_only(work_dir: Path, context_src: Path):
    """
    Copy context into work_dir/context WITHOUT touching weights.
    """
    dst = work_dir / "context"

    if not (work_dir / "weights").exists():
        raise RuntimeError(f"weights/ not found in {work_dir}")

    if not context_src.exists():
        raise RuntimeError(f"context source not found: {context_src}")

    if dst.exists():
        shutil.rmtree(dst)

    print(f"[context] {context_src} -> {dst}")
    shutil.copytree(context_src, dst)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


def export_single_model(idx: int):
    """Export a single model by its index in models_dict."""
    if idx not in models_dict:
        raise ValueError(f"Invalid model_idx {idx}. Available: {list(models_dict.keys())}")

    output_name, source_path = models_dict[idx]
    print(f"\n=== [{idx}] Processing {output_name} ===")
    print(f"    Source: {source_path}")

    work_dir = Path(source_path)

    # Verify weights exist
    weights_dir = work_dir / "weights"
    if not weights_dir.exists():
        raise RuntimeError(f"weights/ not found in {work_dir}")

    # Stage context
    context_src = get_context_path_from_source(source_path)
    print(f"    Context source: {context_src}")
    stage_context_only(work_dir, context_src)

    # Build HF output path
    hf_out = HF_OUT_BASE / output_name
    print(f"    Exporting to: {hf_out}")

    hf_out.parent.mkdir(parents=True, exist_ok=True)

    # Clear attention env vars before export to avoid conflicts
    # between model families (Gemma needs flash, Qwen needs auto)
    clear_attention_env_vars()

    # Export
    out = export_ckpt(
        path=work_dir,
        target="hf",
        output_path=hf_out,
        overwrite=True,
    )

    print(f"    [done] {out}")


def main():
    parser = argparse.ArgumentParser(description="Export NeMo checkpoints to HuggingFace format")
    parser.add_argument(
        "--model_idx",
        type=int,
        required=True,
        help=f"Index of the model to export from models_dict. Available: {list(models_dict.keys())}"
    )
    args = parser.parse_args()

    export_single_model(args.model_idx)


if __name__ == "__main__":
    main()
