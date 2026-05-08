#!/usr/bin/env python3
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("/lustre/fs0/scratch/jmooney/sciphi-data/eval/diversity_outputs")
ANNOTATION_DIR = ROOT / "annotation"
PLANS_DIR = ANNOTATION_DIR / "plans"
PAPERS_DIR = ANNOTATION_DIR / "papers"
REVIEW_PATH = ANNOTATION_DIR / "review.md"
PLAN_INDEX_PATH = ANNOTATION_DIR / "plan_index.jsonl"
PAPER_INDEX_PATH = ANNOTATION_DIR / "paper_index.jsonl"

HASH_TABLE_PATH = Path("/lustre/fs0/scratch/jmooney/sciphi-data/hash_tables/s2orc_to_file.json")
S2ORC_ROOT = Path("/lustre/fs0/scratch/jmooney/sciphi-data/s2orc")

PLAN_PATTERN = re.compile(r"^(?P<source_dir>Q[^/]+)/generation_(?P<root_paper_id>\d+)_(?P<mode>target|infer)_sample(?P<sample_index>\d+)\.txt$")
CITATION_PATTERN = re.compile(r"\[\[(\d+)\]\]")
WORD_PATTERN = re.compile(r"[a-z0-9]+")
THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

SEED = 20250814
FIRST_STRATA_COUNT = 16
FIRST_STRATA_SIZE = 4
SECOND_STRATA_SIZE = 3
SPOT_CHECK_COUNT = 5


def reorganize_filename(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    _, x_str, y_str = stem.split("_")
    x = int(x_str)
    y = int(y_str)
    bucket = y // 100
    remainder = y % 100
    original_path = f"file_{x}_{bucket}/file_{x}_{y}.json"
    new_path = f"file_{x}_{bucket}/file_{x}_{remainder}.json"
    return original_path, new_path


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def extract_span_text(data: dict, annotation_key: str) -> str:
    annotations = data.get("content", {}).get("annotations", {})
    spans = annotations.get(annotation_key, [])
    if isinstance(spans, str):
        spans = json.loads(spans)
    if not spans:
        return ""
    start = spans[0].get("start", 0)
    end = spans[0].get("end", 0)
    text = data.get("content", {}).get("text", "")
    return " ".join(text[start:end].split())


def extract_ordered_unique_citations(text: str) -> list[str]:
    seen = set()
    ordered = []
    for match in CITATION_PATTERN.finditer(text):
        paper_id = match.group(1)
        if paper_id not in seen:
            seen.add(paper_id)
            ordered.append(paper_id)
    return ordered


def tokenize(text: str) -> set[str]:
    return set(WORD_PATTERN.findall(text.lower()))


def iter_candidate_plans() -> list[dict]:
    records = []
    for path in sorted(ROOT.glob("Q*/generation_*_sample*.txt")):
        rel_path = path.relative_to(ROOT).as_posix()
        match = PLAN_PATTERN.match(rel_path)
        if not match:
            continue
        text = path.read_text()
        unique_citations = extract_ordered_unique_citations(text)
        if not unique_citations:
            continue
        groups = match.groupdict()
        records.append(
            {
                "source_path": rel_path,
                "path": path,
                "source_dir": groups["source_dir"],
                "root_paper_id": groups["root_paper_id"],
                "mode": groups["mode"],
                "sample_index": int(groups["sample_index"]),
                "text": text,
                "citation_count": len(CITATION_PATTERN.findall(text)),
                "unique_cited_paper_ids": unique_citations,
            }
        )
    return records


def select_plans(records: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["source_dir"], record["mode"])].append(record)

    rng = random.Random(SEED)
    selected = []
    for idx, stratum in enumerate(sorted(grouped)):
        candidates = sorted(grouped[stratum], key=lambda item: item["source_path"])
        rng.shuffle(candidates)
        target_count = FIRST_STRATA_SIZE if idx < FIRST_STRATA_COUNT else SECOND_STRATA_SIZE
        chosen = candidates[:target_count]
        if len(chosen) != target_count:
            raise ValueError(f"Stratum {stratum} only had {len(chosen)} plans, expected {target_count}.")
        selected.extend(chosen)
    if len(selected) != 100:
        raise ValueError(f"Expected 100 selected plans, found {len(selected)}.")
    return sorted(selected, key=lambda item: item["source_path"])


def resolve_raw_paper_path(original_loc: str) -> Path:
    last_dir = Path(original_loc).parent.name
    base_dir = S2ORC_ROOT / last_dir
    possible_locations = reorganize_filename(Path(original_loc).name)
    for relative in possible_locations:
        final_path = base_dir / relative
        if final_path.exists():
            return final_path
    raise FileNotFoundError(f"Unable to resolve local S2ORC path for {original_loc}")


def score_plan_quality(text: str, unique_citation_count: int) -> tuple[str, str]:
    lowered = text.lower()
    score = 0
    notes = []

    if THINK_PATTERN.search(text):
        score -= 3
        notes.append("contains reasoning leakage")
    if "objective" in lowered:
        score += 1
    if "actions" in lowered or "decision gates" in lowered:
        score += 1
    if "meta rationale" in lowered:
        score += 1
    if unique_citation_count >= 5:
        score += 1
    if len(text.split()) >= 350:
        score += 1
    if "do not include any other text" in lowered:
        score -= 2
        notes.append("prompt leakage")
    if "fallback" not in lowered and "decision gate" not in lowered and "decision gates" not in lowered:
        score -= 1
    if text.count("## ") < 3:
        score -= 1
        notes.append("limited structure")

    if score >= 3:
        rating = "strong"
    elif score >= 1:
        rating = "adequate"
    else:
        rating = "weak"

    if not notes:
        if rating == "strong":
            notes.append("coherent sections and grounded citations")
        elif rating == "adequate":
            notes.append("usable plan but somewhat generic")
        else:
            notes.append("structure or grounding issues detected")

    return rating, notes[0]


def extract_citation_context(text: str, paper_id: str, window: int = 300) -> str:
    target = f"[[{paper_id}]]"
    idx = text.find(target)
    if idx == -1:
        return ""
    start = max(0, idx - window)
    end = min(len(text), idx + len(target) + window)
    snippet = text[start:end].replace("\n", " ")
    return " ".join(snippet.split())


def classify_spot_check(context: str, title: str, abstract: str) -> tuple[str, str]:
    context_tokens = tokenize(context)
    paper_tokens = tokenize(f"{title} {abstract}")
    if not context_tokens or not paper_tokens:
        return "weak match", "Insufficient metadata was available to validate the citation context."

    overlap = context_tokens & paper_tokens
    overlap_count = len(overlap)
    if overlap_count >= 8:
        return "strong match", "Citation context shares substantial topic vocabulary with the loaded paper title and abstract."
    if overlap_count >= 4:
        return "partial match", "Citation context and paper metadata overlap on the broad topic, but the supporting link is only moderately specific."
    return "weak match", "Citation context has little lexical overlap with the loaded paper metadata, so the correspondence looks weak."


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def build_review(selected: list[dict], exported_papers: dict[str, dict], missing_paper_ids: list[str]) -> str:
    lines = [
        "# Annotation Review",
        "",
        "Generated from 100 stratified citation-bearing plans sampled deterministically with seed `20250814`.",
        "",
        "## Export Summary",
        "",
        f"- Selected plans: {len(selected)}",
        f"- Exported paper JSONs: {len(exported_papers)}",
        f"- Missing cited paper IDs: {len(missing_paper_ids)}",
    ]

    if missing_paper_ids:
        lines.extend(
            [
                f"- Missing IDs: {', '.join(missing_paper_ids)}",
                "",
            ]
        )
    else:
        lines.append("")

    lines.extend(
        [
        "## Plan Quality Review",
        "",
        "| Plan | Source Dir | Mode | Root Paper | Unique Cites | Rating | Note |",
        "| --- | --- | --- | --- | ---: | --- | --- |",
        ]
    )

    for record in selected:
        lines.append(
            f"| {record['output_name']} | {record['source_dir']} | {record['mode']} | {record['root_paper_id']} | "
            f"{len(record['unique_cited_paper_ids'])} | {record['quality_rating']} | {record['quality_note']} |"
        )

    lines.extend(["", "## Spot Checks", ""])

    eligible = [record for record in selected if len(record["unique_cited_paper_ids"]) >= 3]
    eligible.sort(key=lambda item: (-len(item["unique_cited_paper_ids"]), item["output_name"]))
    for idx, record in enumerate(eligible[:SPOT_CHECK_COUNT], start=1):
        paper_id = record["unique_cited_paper_ids"][0]
        paper_meta = exported_papers.get(paper_id, {})
        title = paper_meta.get("title", "")
        abstract = paper_meta.get("abstract", "")
        context = extract_citation_context(record["text"], paper_id)
        judgment, rationale = classify_spot_check(context, title, abstract)
        lines.extend(
            [
                f"### Spot Check {idx}",
                "",
                f"- Plan: `annotation/plans/{record['output_name']}`",
                f"- Cited paper: `{paper_id}`",
                f"- Judgment: `{judgment}`",
                f"- Rationale: {rationale}",
                f"- Paper title: {title or 'N/A'}",
                f"- Paper abstract snippet: {(abstract[:500] + ('...' if len(abstract) > 500 else '')) or 'N/A'}",
                "",
                "Citation context:",
                "",
                "```text",
                context or "N/A",
                "```",
                "",
            ]
        )

    return "\n".join(lines)


def main() -> None:
    ANNOTATION_DIR.mkdir(exist_ok=True)
    PLANS_DIR.mkdir(exist_ok=True)
    PAPERS_DIR.mkdir(exist_ok=True)
    for path in PLANS_DIR.glob("*"):
        if path.is_file():
            path.unlink()
    for path in PAPERS_DIR.glob("*"):
        if path.is_file():
            path.unlink()
    for path in [REVIEW_PATH, PLAN_INDEX_PATH, PAPER_INDEX_PATH]:
        if path.exists():
            path.unlink()

    hash_table = load_json(HASH_TABLE_PATH)

    candidates = iter_candidate_plans()
    selected = select_plans(candidates)

    plan_index_records = []
    paper_usage_counts = Counter()
    for record in selected:
        output_name = f"{record['source_dir']}__{Path(record['source_path']).name}"
        output_path = PLANS_DIR / output_name
        shutil.copy2(record["path"], output_path)
        quality_rating, quality_note = score_plan_quality(record["text"], len(record["unique_cited_paper_ids"]))
        record["output_name"] = output_name
        record["output_path"] = output_path.relative_to(ROOT).as_posix()
        record["quality_rating"] = quality_rating
        record["quality_note"] = quality_note

        for paper_id in record["unique_cited_paper_ids"]:
            paper_usage_counts[paper_id] += 1

        plan_index_records.append(
            {
                "source_path": record["source_path"],
                "output_path": record["output_path"],
                "source_dir": record["source_dir"],
                "root_paper_id": record["root_paper_id"],
                "mode": record["mode"],
                "sample_index": record["sample_index"],
                "citation_count": record["citation_count"],
                "unique_cited_paper_ids": record["unique_cited_paper_ids"],
                "quality_rating": quality_rating,
                "quality_note": quality_note,
            }
        )

    paper_index_records = []
    exported_papers = {}
    missing_paper_ids = []
    for paper_id in sorted(paper_usage_counts):
        source_loc = hash_table.get(paper_id)
        if source_loc is None:
            missing_paper_ids.append(paper_id)
            paper_index_records.append(
                {
                    "paper_id": paper_id,
                    "output_path": None,
                    "source_loc": None,
                    "loaded_successfully": False,
                    "cited_by_selected_plan_count": paper_usage_counts[paper_id],
                }
            )
            continue

        try:
            raw_path = resolve_raw_paper_path(source_loc)
            data = load_json(raw_path)
            output_path = PAPERS_DIR / f"{paper_id}.json"
            with output_path.open("w") as handle:
                json.dump(data, handle)

            title = extract_span_text(data, "title")
            abstract = extract_span_text(data, "abstract")
            exported_papers[paper_id] = {
                "title": title,
                "abstract": abstract,
            }
            paper_index_records.append(
                {
                    "paper_id": paper_id,
                    "output_path": output_path.relative_to(ROOT).as_posix(),
                    "source_loc": source_loc,
                    "loaded_successfully": True,
                    "cited_by_selected_plan_count": paper_usage_counts[paper_id],
                }
            )
        except FileNotFoundError:
            missing_paper_ids.append(paper_id)
            paper_index_records.append(
                {
                    "paper_id": paper_id,
                    "output_path": None,
                    "source_loc": source_loc,
                    "loaded_successfully": False,
                    "cited_by_selected_plan_count": paper_usage_counts[paper_id],
                }
            )

    write_jsonl(PLAN_INDEX_PATH, plan_index_records)
    write_jsonl(PAPER_INDEX_PATH, paper_index_records)
    REVIEW_PATH.write_text(build_review(selected, exported_papers, missing_paper_ids))


if __name__ == "__main__":
    main()
