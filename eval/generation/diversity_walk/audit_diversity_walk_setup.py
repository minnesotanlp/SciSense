#!/usr/bin/env python3
"""Audit script for citation-walk diversity generation setup."""

from pathlib import Path
import ast
import json
import re
import sys

ROOT = Path('/home/jmooney/sciphi-prod/eval')
GEN_SCRIPT = ROOT / 'generation' / 'diversity_walk' / 'gen_diversity_walk_outputs.py'
BASELINE_SUBMIT = ROOT / 'generation' / 'diversity_baseline' / 'submit_diversity_jobs.sh'
WALK_SUBMIT = ROOT / 'generation' / 'diversity_walk' / 'submit_diversity_walk_jobs.sh'


def parse_model_mapping(py_file: Path) -> dict[int, tuple[str, str]]:
    mod = ast.parse(py_file.read_text(encoding='utf-8'))
    for node in mod.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == 'model_mapping':
                    return ast.literal_eval(node.value)
    raise RuntimeError('model_mapping not found')


def parse_const_int(py_file: Path, name: str) -> int:
    mod = ast.parse(py_file.read_text(encoding='utf-8'))
    for node in mod.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return int(ast.literal_eval(node.value))
    raise RuntimeError(f'{name} not found')


def parse_indices(script_path: Path) -> list[int]:
    text = script_path.read_text(encoding='utf-8')
    arr = re.search(r'MODELS=\(([^)]*)\)', text)
    if arr:
        return [int(x) for x in arr.group(1).split()]
    m = re.search(r'for\s+idx\s+in\s+([^;]+);\s*do', text)
    if not m:
        raise RuntimeError(f'Could not parse model list from {script_path}')
    return [int(x) for x in m.group(1).split()]


def parse_walk_steps(script_path: Path) -> list[int]:
    text = script_path.read_text(encoding='utf-8')
    m = re.search(r'for\s+walk_steps\s+in\s+([^;]+);\s*do', text)
    if not m:
        raise RuntimeError(f'Could not parse walk steps from {script_path}')
    return [int(x) for x in m.group(1).split()]


def main() -> int:
    model_mapping = parse_model_mapping(GEN_SCRIPT)
    num_samples = parse_const_int(GEN_SCRIPT, 'NUM_SAMPLES_PER_INPUT')
    num_instances = parse_const_int(GEN_SCRIPT, 'NUM_INSTANCES_PER_DATASET')

    baseline_models = parse_indices(BASELINE_SUBMIT)
    walk_models = parse_indices(WALK_SUBMIT)
    walk_steps = parse_walk_steps(WALK_SUBMIT)

    print('== Sweep and Model Consistency ==')
    print('baseline_model_indices:', baseline_models)
    print('walk_model_indices:    ', walk_models)
    print('walk_steps:            ', walk_steps)

    ok = True
    if baseline_models != walk_models:
        ok = False
        print('ERROR: baseline and walk model index sets differ')

    if walk_steps != list(range(11)):
        ok = False
        print('ERROR: walk steps are not exactly 0..10')

    print('\n== File Existence Checks ==')
    missing_configs = []
    missing_checkpoints = []
    for idx in walk_models:
        model_name, cfg_path = model_mapping[idx]
        cfg = Path(cfg_path)
        ckpt = Path('/lustre/fs0/scratch/shared/final_model_checkpoints') / model_name
        if not cfg.exists():
            missing_configs.append((idx, model_name, str(cfg)))
        if not ckpt.exists():
            missing_checkpoints.append((idx, model_name, str(ckpt)))

    if missing_configs:
        print('WARNING: Missing model config files (generation can use checkpoint fallback):')
        for x in missing_configs:
            print('  ', x)
    else:
        print('All model config files exist for selected models.')

    if missing_checkpoints:
        ok = False
        print('Missing model checkpoints:')
        for x in missing_checkpoints:
            print('  ', x)
    else:
        print('All model checkpoints exist for selected models.')

    val_target = Path('/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/datasets/val_target.pkl')
    val_infer = Path('/lustre/fs0/scratch/jmooney/sciphi-data/sft_results/datasets/val_infer.pkl')
    print('val_target.pkl exists:', val_target.exists())
    print('val_infer.pkl exists: ', val_infer.exists())
    if not val_target.exists() or not val_infer.exists():
        ok = False

    network_root = Path('/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/network')
    print('network_root exists:   ', network_root.exists())
    if not network_root.exists():
        ok = False
    else:
        probe = None
        probe_dir = network_root / '0' / '0'
        if probe_dir.exists():
            probe = next(probe_dir.glob('*_citation_network.json'), None)
        if probe is None:
            lvl1 = sorted([d for d in network_root.iterdir() if d.is_dir()])[:5]
            for d1 in lvl1:
                lvl2 = sorted([d for d in d1.iterdir() if d.is_dir()])[:5]
                for d2 in lvl2:
                    probe = next(d2.glob('*_citation_network.json'), None)
                    if probe:
                        break
                if probe:
                    break
        if probe is None:
            ok = False
            print('ERROR: no probe network json found')
        else:
            try:
                parsed = json.loads(probe.read_text(encoding='utf-8'))
                edges_ok = isinstance(parsed.get('edges'), list)
                print('network_probe:', probe)
                print('network_probe_edges_is_list:', edges_ok)
                if not edges_ok:
                    ok = False
            except Exception as e:
                ok = False
                print('ERROR: failed reading probe network json:', e)

    print('\n== Expected Generation Counts ==')
    per_model_per_step = num_samples * num_instances * 2
    baseline_total = per_model_per_step * len(baseline_models)
    walk_total = per_model_per_step * len(walk_models) * len(walk_steps)
    ratio = (walk_total / baseline_total) if baseline_total else float('inf')
    print('per_model_per_step_generations:', per_model_per_step)
    print('baseline_total_generations:    ', baseline_total)
    print('walk_total_generations:        ', walk_total)
    print('ratio_walk_vs_baseline:        ', f'{ratio:.2f}x')
    if ratio != 11:
        ok = False
        print('ERROR: generation ratio is not exactly 11x')

    if ok:
        print('\nPASS: setup meets sweep/model/count structural requirements.')
        return 0

    print('\nFAIL: setup does not meet one or more requirements.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
