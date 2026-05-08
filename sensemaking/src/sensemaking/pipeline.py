from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
from datetime import datetime
from pathlib import Path
import logging
from logging.handlers import TimedRotatingFileHandler
from contextlib import contextmanager
from typing import Dict, Generator, List, Optional, Set, Tuple
from collections import deque
import random

import time

from .config import AppConfig, resolve_config_path
from .exporter import Exporter
from .models import CitationNetwork, Paper
from .network_analysis import CitationNetworkAnalyzer, enrich_network
from .network_builder import CitationNetworkBuilder, TraversalParams
from .prompt_engine import PromptEngine
from .data_formatter import PaperLoader
from .generate_research_plan import generate_research_plan_async, get_paper_location
from .async_llm_client import AsyncLLMClient

START_TIME: Optional[float] = None


def get_existing_research_plan_ids(config: AppConfig) -> Set[str]:
    """Scan research plan directories and return IDs of papers that have already been processed.

    Scans both the 'research_plan' (target) and 'inferred_research_plan' (inferred) directories
    for existing .md files and compiles all paper IDs found. A paper ID is considered processed
    if it exists in EITHER directory (union of both sets).

    Args:
        config: Application configuration containing the output root path.

    Returns:
        Set of paper ID strings that have existing research plans.
    """
    base_path = Path(config.export.output_root)

    # Define the directories to scan
    target_dir = base_path / "research_plan" / "full"
    inferred_dir = base_path / "inferred_research_plan" / "full"

    existing_ids: Set[str] = set()

    for directory in [target_dir, inferred_dir]:
        if not directory.exists():
            continue

        # Recursively find all .md files in the directory
        for md_file in directory.rglob("*.md"):
            # Extract the paper ID from the filename (e.g., "12345.md" -> "12345")
            filename = md_file.stem
            # Verify it's a valid integer ID
            try:
                int(filename)
                existing_ids.add(filename)
            except ValueError:
                # Skip files that don't have integer names
                continue

    return existing_ids

def setup_logging(config: AppConfig) -> None:
    """Set up logging to save to file in config directory with hourly rotation.

    Uses a dedicated 'sensemaking' logger hierarchy to filter out third-party
    library logs (openai, httpx, asyncio, etc.) that would otherwise clutter
    the output.

    Log files are saved to {output_dir}/client_logging/logging.out.{timestamp}
    with hourly rotation.
    """
    output_dir = Path(config.export.output_root)
    log_dir = output_dir / "client_logging"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create initial log file with timestamp
    start_timestamp = time.strftime("%Y-%m-%d_%H", time.localtime())
    log_file = log_dir / f"logging.out.{start_timestamp}"

    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(message)s')

    # Configure the sensemaking logger (NOT root logger)
    sensemaking_logger = logging.getLogger("sensemaking")
    sensemaking_logger.setLevel(logging.INFO)
    sensemaking_logger.propagate = False  # Don't propagate to root

    # Clear any existing handlers to avoid duplicates on re-init
    sensemaking_logger.handlers.clear()

    # File handler with hourly rotation
    file_handler = TimedRotatingFileHandler(
        log_file,
        when='H',           # Hourly rotation
        interval=1,         # Every 1 hour
        backupCount=168,    # Keep 7 days of hourly logs (7*24)
        encoding='utf-8'
    )
    # Custom namer to ensure all rotated files have timestamp format
    file_handler.namer = lambda name: name  # Keep the rotated name as-is
    file_handler.suffix = "%Y-%m-%d_%H"
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    sensemaking_logger.addHandler(file_handler)
    sensemaking_logger.addHandler(console_handler)

    # Suppress verbose logging from third-party libraries
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

logger = logging.getLogger("sensemaking.pipeline")

def log_with_time(message: str, paper_id: Optional[str] = None) -> None:
    """Log a message with current time and optional paper ID."""
    current_time = time.strftime("%H:%M:%S", time.localtime())
    if paper_id:
        logger.info(f"{message} at Time {current_time} for Paper ID {paper_id}")
    else:
        logger.info(f"{message} at Time {current_time}")


# Stage timing storage (per paper_id)
_stage_timings: Dict[str, Dict[str, float]] = {}
# Insight stats storage (per paper_id) - for aggregated insight generation stats
_insight_stats: Dict[str, Dict[str, float]] = {}


def _store_insight_stats(paper_id: str, stats: Dict) -> None:
    """Store aggregated insight generation stats for a paper."""
    _insight_stats[paper_id] = stats


@contextmanager
def log_stage(stage_name: str, paper_id: Optional[str] = None) -> Generator[None, None, None]:
    """Context manager that logs stage start/end with duration.

    Usage:
        with log_stage("Loading n-hop papers", paper_id):
            # ... stage work ...

    Logs:
        [START] Loading n-hop papers at Time 10:30:15 for Paper ID 12345
        [END] Loading n-hop papers at Time 10:30:45 for Paper ID 12345 (Duration: 30.25s)
    """
    start_time = time.time()
    current_time_str = time.strftime("%H:%M:%S", time.localtime())

    if paper_id:
        logger.info(f"[START] {stage_name} at Time {current_time_str} for Paper ID {paper_id}")
    else:
        logger.info(f"[START] {stage_name} at Time {current_time_str}")

    try:
        yield
    finally:
        end_time = time.time()
        duration = end_time - start_time
        end_time_str = time.strftime("%H:%M:%S", time.localtime())

        if paper_id:
            logger.info(
                f"[END] {stage_name} at Time {end_time_str} for Paper ID {paper_id} "
                f"(Duration: {duration:.2f}s)"
            )
            # Store timing for later analysis
            if paper_id not in _stage_timings:
                _stage_timings[paper_id] = {}
            _stage_timings[paper_id][stage_name] = duration
        else:
            logger.info(f"[END] {stage_name} at Time {end_time_str} (Duration: {duration:.2f}s)")


def get_stage_timings(paper_id: str) -> Dict[str, float]:
    """Retrieve recorded stage timings for a paper."""
    return _stage_timings.get(paper_id, {})


def log_timing_summary(paper_id: str) -> None:
    """Log a summary of all stage timings for a paper.

    Includes aggregated insight generation stats (summary/contributions/gaps across all papers)
    and shows how many papers were generated vs loaded from cache.
    """
    timings = _stage_timings.get(paper_id, {})
    insight_stats = _insight_stats.get(paper_id, {})

    if not timings and not insight_stats:
        return

    current_time_str = time.strftime("%H:%M:%S", time.localtime())

    # Stages to exclude from regular timing output (they're replaced by aggregated stats)
    insight_substages = {"Generating summary", "Generating contributions", "Generating gaps", "Loading existing insights"}

    # Calculate total from non-insight-substage timings + insight stats
    filtered_timings = {k: v for k, v in timings.items() if k not in insight_substages}

    # Get aggregated insight times
    total_summary = insight_stats.get("total_summary_time", 0)
    total_contributions = insight_stats.get("total_contributions_time", 0)
    total_gaps = insight_stats.get("total_gaps_time", 0)
    total_load = insight_stats.get("total_load_time", 0)
    papers_generated = insight_stats.get("papers_generated", 0)
    papers_loaded = insight_stats.get("papers_loaded", 0)

    # Calculate total time
    total = sum(filtered_timings.values())

    summary_lines = [f"[TIMING SUMMARY] Paper ID {paper_id} at Time {current_time_str}:"]

    # Add non-insight stages in order they typically occur
    stage_order = ["Loading n-hop papers", "Building network", "Generating insights",
                   "Storing results", "Generating research plan (target mode)",
                   "Generating research plan (infer mode)", "Updating queue"]

    for stage in stage_order:
        if stage in filtered_timings:
            duration = filtered_timings[stage]
            percentage = (duration / total) * 100 if total > 0 else 0

            if stage == "Generating insights":
                # Add insight breakdown with generated/loaded counts
                summary_lines.append(f"  - {stage}: {duration:.2f}s ({percentage:.1f}%) [Generated: {papers_generated}, Loaded: {papers_loaded}]")
                # Add sub-breakdowns for insight generation
                if total_summary > 0 or total_contributions > 0 or total_gaps > 0:
                    insight_total = total_summary + total_contributions + total_gaps + total_load
                    if insight_total > 0:
                        summary_lines.append(f"      - Summary (total): {total_summary:.2f}s ({total_summary/insight_total*100:.1f}%)")
                        summary_lines.append(f"      - Contributions (total): {total_contributions:.2f}s ({total_contributions/insight_total*100:.1f}%)")
                        summary_lines.append(f"      - Gaps (total): {total_gaps:.2f}s ({total_gaps/insight_total*100:.1f}%)")
                        if total_load > 0:
                            summary_lines.append(f"      - Cache load: {total_load:.2f}s ({total_load/insight_total*100:.1f}%)")
            else:
                summary_lines.append(f"  - {stage}: {duration:.2f}s ({percentage:.1f}%)")

    # Add any stages not in the predefined order
    for stage, duration in filtered_timings.items():
        if stage not in stage_order:
            percentage = (duration / total) * 100 if total > 0 else 0
            summary_lines.append(f"  - {stage}: {duration:.2f}s ({percentage:.1f}%)")

    summary_lines.append(f"  - TOTAL: {total:.2f}s")

    logger.info("\n".join(summary_lines))

    # Clean up stored data for this paper
    if paper_id in _stage_timings:
        del _stage_timings[paper_id]
    if paper_id in _insight_stats:
        del _insight_stats[paper_id]


def _research_plans_exist(paper_id: str, config: AppConfig) -> bool:
    """Check if both research plan files (target and infer) already exist for a paper."""
    base_path = Path(config.export.output_root)

    target_path = get_paper_location(base_path / "research_plan" / "full", int(paper_id)) / f"{paper_id}.md"
    infer_path = get_paper_location(base_path / "inferred_research_plan" / "full", int(paper_id)) / f"{paper_id}.md"

    return target_path.exists() and infer_path.exists()


def _get_git_hash() -> str:
    """Get the current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _save_config_with_git_info(config: AppConfig) -> None:
    """Save config with git hash to the export directory."""
    output_dir = Path(config.export.output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    config_data = config.to_dict()
    config_data["git_hash"] = _get_git_hash()
    config_data["timestamp"] = datetime.utcnow().isoformat()
    
    config_path = output_dir / "config_with_git.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config_data, handle, indent=2)

async def run_pipeline(args: Optional[List[str]] = None) -> None:
    cli_args = _parse_args(args)
    config = AppConfig.load(resolve_config_path(cli_args.config))

    # Set up logging with config directory
    setup_logging(config)
    
    log_with_time("Running Pipeline")

    # Save config with git hash immediately after initialization
    _save_config_with_git_info(config)

    if config.network.max_depth is not None and config.network.max_depth < 1:
        raise ValueError("config.network.max_depth must greater or equal to 1.") 

    include_forward = config.citation_direction in {"both", "forward"}
    include_backward = config.citation_direction in {"both", "backward"}
    if not (include_forward or include_backward):
        raise ValueError("At least one citation direction must be enabled.")

    hop_limit = config.network.max_depth

    log_with_time("Loading Hash Table")
    hash_table = await _load_paper_hash_table_async(config.hash_path)

    # Load in the list of starting papers from the json object
    starting_papers_file = config.paper_ids
    starting_papers = json.load(open(starting_papers_file, "r"))

    # Filter out papers that already have research plans generated
    existing_ids = get_existing_research_plan_ids(config)
    original_count = len(starting_papers)
    starting_papers = [p for p in starting_papers if str(p) not in existing_ids]
    filtered_count = original_count - len(starting_papers)
    if filtered_count > 0:
        log_with_time(f"Filtered out {filtered_count} papers with existing research plans, {len(starting_papers)} remaining")

    if include_backward:
        cited_by_map_path = config.cited_by_map_path
        with open(cited_by_map_path, "r") as handle:
            cited_by_map: Dict[str, List[str]] = json.load(handle)
    else:
        cited_by_map = {}

    log_with_time("Beginning main loop")

    # Create shared async LLM client with concurrency control via semaphore
    semaphore = asyncio.Semaphore(config.max_concurrent_connections)
    log_with_time(f"Created semaphore with {config.max_concurrent_connections} max concurrent connections")

    async with AsyncLLMClient(
        model=config.prompts.model,
        port=config.prompts.port,
        semaphore=semaphore,
    ) as llm_client:
        await main_pipeline_loop(
            starting_papers, hash_table, hop_limit, config.network.max_papers_per_level,
            config.network.min_citation_count, include_forward, include_backward,
            config, cited_by_map, llm_client
        )

async def _load_paper_hash_table_async(hash_path: str = "/space2/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json") -> Dict[int, str]:
    """Load paper hash table asynchronously."""
    loop = asyncio.get_event_loop()
    
    def load_hash_table():
        with open(hash_path, "r") as handle:
            hash_table: Dict[int, str] = json.load(handle)
        
        if not hash_table:
            raise ValueError(f"Loaded empty hash table from {hash_path}")
        
        return hash_table
    
    return await loop.run_in_executor(None, load_hash_table)

class RunCounter:
    """Thread-safe counter for tracking research plans generated in current run."""
    def __init__(self, max_plans: Optional[int] = None):
        self.count = 0
        self.max_plans = max_plans
        self.lock = asyncio.Lock()
        self.stop_event = asyncio.Event()

    async def increment(self) -> bool:
        """Increment counter and return True if we should continue, False if limit reached."""
        async with self.lock:
            self.count += 1
            if self.max_plans is not None and self.count >= self.max_plans:
                self.stop_event.set()
                return False
            return True

    def should_stop(self) -> bool:
        return self.stop_event.is_set()


async def main_pipeline_loop(starting_papers, hash_table, hop_limit, max_papers_per_level, min_citation_count,
                       include_forward, include_backward, config, cited_by_map, llm_client: AsyncLLMClient):
    params = TraversalParams(
        max_depth=hop_limit,
        max_papers_per_level=max_papers_per_level,
        min_citation_count=min_citation_count,
        include_forward=include_forward,
        include_backward=include_backward,
    )

    papers_queue = asyncio.Queue()
    for paper_id in starting_papers:
        await papers_queue.put(paper_id)

    generated_papers: Set[str] = set()
    gen_lock = asyncio.Lock()

    # Track research plans generated in THIS run (not existing files)
    run_counter = RunCounter(max_plans=config.max_research_plans)

    if config.max_research_plans is not None:
        log_with_time(f"Will stop after generating {config.max_research_plans} research plans in this run")

    log_with_time("Entering main processing loop")

    # Number of workers = max concurrent connections
    # Each worker processes sequentially, so num_workers IS the concurrency
    num_workers = config.max_concurrent_connections
    log_with_time(f"Creating {num_workers} pipeline worker tasks (= max_concurrent_connections)")

    workers = [
        asyncio.create_task(
            pipeline_worker(papers_queue, hash_table, cited_by_map, params, config,
                          generated_papers, gen_lock, llm_client, run_counter)
        )
        for _ in range(num_workers)
    ]

    # Wait for workers - they will stop when run_counter signals or queue is exhausted
    await asyncio.gather(*workers, return_exceptions=True)

    async with run_counter.lock:
        log_with_time(f"Pipeline completed. Generated {run_counter.count} research plans in this run")


async def pipeline_worker(papers_queue, hash_table, cited_by_map, params, config, generated_papers, gen_lock, llm_client: AsyncLLMClient, run_counter: RunCounter):
    """Worker coroutine that processes papers from the queue.

    Each worker orchestrates the full pipeline for a paper:
    1. Load n-hop papers
    2. Build citation network
    3. Generate insights (obsidian notes) for all papers in network
    4. Export results
    5. Generate research plans (target and infer modes)

    LLM concurrency is controlled by the shared semaphore in llm_client,
    not by the number of workers.
    """
    while not run_counter.should_stop():
        try:
            current_paper_id = await asyncio.wait_for(papers_queue.get(), timeout=5.0)
            log_with_time("Retrieved next paper from queue", current_paper_id)
        except asyncio.TimeoutError:
            if run_counter.should_stop():
                break
            log_with_time("Queue is empty, sleeping for 5 minutes")
            await asyncio.sleep(300)
            continue
        except Exception as e:
            log_with_time(f"Queue error: {str(e)}, sleeping for 5 minutes")
            await asyncio.sleep(300)
            continue

        # Check 1: Skip if research plans already exist
        if _research_plans_exist(current_paper_id, config):
            log_with_time("Research plans already exist, skipping", current_paper_id)
            async with gen_lock:
                generated_papers.add(current_paper_id)
            continue

        try:
            with log_stage("Loading n-hop papers", current_paper_id):
                # Load in n-hop neighborhood of papers
                papers = await _load_nhop_papers_async(current_paper_id, hash_table, cited_by_map, params, config.dgx)
                if papers is None:
                    continue

                for paper_id in list(papers.keys()):
                    await papers_queue.put(paper_id)
        except Exception as e:
            log_with_time(f"Error loading n-hop papers: {str(e)}", current_paper_id)
            async with gen_lock:
                generated_papers.add(current_paper_id)
            continue

        # Check 2: Skip if current paper has no forward citations in the loaded dataset
        current_paper = papers.get(current_paper_id)
        if current_paper is not None:
            cited_in_dataset = current_paper.forward_citations & set(papers.keys())
            if not cited_in_dataset:
                log_with_time("No forward citations in dataset, skipping", current_paper_id)
                async with gen_lock:
                    generated_papers.add(current_paper_id)
                continue

        try:
            with log_stage("Building network", current_paper_id):
                # Build + Analyze citation network of nearby papers
                builder = CitationNetworkBuilder(papers, params)
                citation_network = builder.build(current_paper_id)
                graph = builder.to_networkx(citation_network)
                analyzer = CitationNetworkAnalyzer(graph)
                enrich_network(citation_network, analyzer)
        except Exception as e:
            log_with_time(f"Error building network: {str(e)}", current_paper_id)
            async with gen_lock:
                generated_papers.add(current_paper_id)
            continue

        try:
            with log_stage("Generating insights", current_paper_id):
                # Only generate insights for 1-hop cited papers (what research plans actually use)
                # Plus the starting paper itself (needed for target mode synopsis)
                current_paper = papers.get(current_paper_id)
                if current_paper is None:
                    log_with_time("Current paper not found in loaded papers, skipping", current_paper_id)
                    continue

                # Get 1-hop cited papers that exist in loaded dataset
                cited_paper_ids = current_paper.forward_citations & set(papers.keys())
                papers_for_insights = {current_paper_id: current_paper}
                for cited_id in cited_paper_ids:
                    if cited_id in papers:
                        papers_for_insights[cited_id] = papers[cited_id]

                log_with_time(f"Generating insights for {len(papers_for_insights)} papers (1 target + {len(cited_paper_ids)} cited)", current_paper_id)

                insights = await _generate_insights_async(
                    citation_network,
                    config=config,
                    llm_client=llm_client,
                    papers_subset=papers_for_insights,
                    parent_paper_id=current_paper_id,
                )
                # Store aggregated insight stats for timing summary
                if "_insight_stats" in insights:
                    stats = insights["_insight_stats"]
                    _store_insight_stats(current_paper_id, stats)
        except Exception as e:
            log_with_time(f"Error generating insights: {str(e)}", current_paper_id)
            async with gen_lock:
                generated_papers.add(current_paper_id)
            continue

        try:
            with log_stage("Storing results", current_paper_id):
                # Export results
                exporter = Exporter(
                    network_output=config.export.output_root / "network",
                    obsidian_output=config.export.output_root / "obsidian",
                )
                _ = exporter.export_network(graph, citation_network, int(current_paper_id))
                exporter.export_obsidian_notes(
                    citation_network.papers.values(), citation_network, insights["papers"]
                )
        except Exception as e:
            log_with_time(f"Error storing results: {str(e)}", current_paper_id)
            async with gen_lock:
                generated_papers.add(current_paper_id)
            continue

        try:
            with log_stage("Generating research plan (target mode)", current_paper_id):
                # Generate research plan using shared async client
                await generate_research_plan_async(current_paper_id, "target", "full", config, llm_client)
                # Increment counter for this run
                await run_counter.increment()
                if run_counter.should_stop():
                    log_with_time(f"Reached max research plans limit after target mode", current_paper_id)
        except Exception as e:
            log_with_time(f"Error generating research plan (target mode): {str(e)}", current_paper_id)
            # Don't add to generated_papers here - continue with infer mode

        # Check if we should stop before generating infer mode
        if run_counter.should_stop():
            async with gen_lock:
                generated_papers.add(current_paper_id)
            log_timing_summary(current_paper_id)
            break

        try:
            with log_stage("Generating research plan (infer mode)", current_paper_id):
                # Generate research plan using shared async client
                await generate_research_plan_async(current_paper_id, "infer", "full", config, llm_client)
                # Increment counter for this run
                await run_counter.increment()
                if run_counter.should_stop():
                    log_with_time(f"Reached max research plans limit after infer mode", current_paper_id)
        except Exception as e:
            log_with_time(f"Error generating research plan (infer mode): {str(e)}", current_paper_id)
            # Don't add to generated_papers here - continue to queue update

        with log_stage("Updating queue", current_paper_id):
            async with gen_lock:
                # Remove the paper we just generated from the queue
                generated_papers.add(current_paper_id)

        # Log timing summary for this paper
        log_timing_summary(current_paper_id)


async def _load_nhop_papers_async(start_paper_id: str, hash_table: Dict[str, str], 
                      cited_by_map: Dict[str, str], params: TraversalParams, dgx: bool) -> Optional[Dict[str, Paper]]:
    visited: Set[str] = set()
    queue: deque[Tuple[str, int]] = deque([(start_paper_id, 0)])

    papers : Dict[str, Paper] = {}

    while queue:
        paper_id, level = queue.popleft()
        if paper_id in visited:
            continue
        visited.add(paper_id)

        try:
            # Run the synchronous paper loading in a thread pool
            loop = asyncio.get_event_loop()
            loaded_paper = await loop.run_in_executor(
                None, lambda: PaperLoader(paper_id, hash_table, cited_by_map, dgx)
            )
            if loaded_paper.paper is None:
                if paper_id == start_paper_id:
                    return None
                continue
            paper = loaded_paper.paper
        except Exception as e:
            if paper_id == start_paper_id:
                return None
            continue
        
        papers[paper_id] = paper

        if not paper:
            continue

        neighbors: Set[str] = set()

        if params.include_forward:
            neighbors.update(paper.forward_citations)
        if params.include_backward:
            neighbors.update(paper.backward_citations)
        neighbors = list(neighbors)
        for neighbor_id in neighbors:
            if level + 1 <= params.max_depth:
                queue.append((neighbor_id, level + 1))

    return papers


def _parse_insights_from_obsidian_note(note_path: Path) -> Dict:
    """Parse insights from an existing obsidian note."""
    if not note_path.exists():
        return {}
    
    content = note_path.read_text(encoding="utf-8")
    insights = {}
    
    # Parse different sections
    sections = content.split("## ")
    for section in sections[1:]:  # Skip the title
        lines = section.strip().split("\n")
        if not lines:
            continue
            
        section_title = lines[0].strip()
        section_content = "\n".join(lines[1:]).strip()
        
        if section_title == "Summary":
            insights["summary"] = section_content
        elif section_title == "Key Contributions":
            insights["contributions"] = section_content
        elif section_title == "Research Gaps":
            insights["gaps"] = section_content
    
    return insights

async def _generate_insights_async(
    network: CitationNetwork,
    *,
    config: AppConfig,
    llm_client: AsyncLLMClient,
    papers_subset: Optional[Dict[str, Paper]] = None,
    parent_paper_id: Optional[str] = None,
) -> Dict:
    """Generate insights for papers SEQUENTIALLY (no nested parallelism).

    Each worker calls this function, and workers ARE the concurrency control.
    This function processes papers one at a time to ensure predictable throughput.

    Args:
        network: The citation network (used for role lookups)
        config: Application configuration
        llm_client: Async LLM client for requests
        papers_subset: Specific papers to process (defaults to network.papers if None)
        parent_paper_id: The starting paper ID (for logging context)

    Returns:
        Dict containing paper insights keyed by paper ID
    """
    prompt_engine = PromptEngine(
        templates_dir=config.prompt_templates_dir,
        model=config.prompts.model,
        temperature=config.prompts.temperature,
        max_tokens=config.prompts.max_tokens,
        port=config.prompts.port
    )

    # Use subset if provided, otherwise use all network papers
    papers_to_process = papers_subset if papers_subset is not None else network.papers

    paper_insights: Dict[str, Dict] = {}

    # Aggregated timing stats
    total_summary_time = 0.0
    total_contributions_time = 0.0
    total_gaps_time = 0.0
    total_load_time = 0.0
    papers_generated = 0
    papers_loaded = 0

    # Process papers SEQUENTIALLY - no nested parallelism
    # Concurrency is controlled by num_workers at the top level
    for paper_id, paper in papers_to_process.items():
        try:
            # Check if obsidian note already exists
            exporter = Exporter(
                network_output=config.export.output_root / "network",
                obsidian_output=config.export.output_root / "obsidian",
            )
            note_path = exporter.get_paper_location(exporter.obsidian_output, int(paper_id)) / f"{paper_id}.md"

            if note_path.exists():
                load_start = time.time()
                insights = _parse_insights_from_obsidian_note(note_path)
                total_load_time += time.time() - load_start
                paper_insights[paper_id] = insights
                papers_loaded += 1
                continue

            context = {
                "role": network.roles.get(paper_id, "supporting"),
            }

            # Sequential LLM calls within this paper - track times
            summary_start = time.time()
            summary = await prompt_engine.generate_paper_summary_async(paper, context, llm_client)
            total_summary_time += time.time() - summary_start

            contributions_start = time.time()
            contributions = await prompt_engine.generate_contributions_async(paper, context, llm_client)
            total_contributions_time += time.time() - contributions_start

            gaps_start = time.time()
            gaps = await prompt_engine.generate_research_gaps_async(paper, context, llm_client)
            total_gaps_time += time.time() - gaps_start

            paper_insights[paper_id] = {
                "summary": summary.get("response"),
                "summary_prompt": summary.get("prompt"),
                "contributions": contributions.get("response"),
                "contributions_prompt": contributions.get("prompt"),
                "gaps": gaps.get("response"),
                "gaps_prompt": gaps.get("prompt"),
            }
            papers_generated += 1
        except Exception as e:
            logger.warning(f"Error processing paper {paper_id}: {e}")
            continue

    # Log aggregated insight generation summary
    total_generation_time = total_summary_time + total_contributions_time + total_gaps_time
    log_id = parent_paper_id or "unknown"
    logger.info(
        f"[INSIGHT SUMMARY] Paper ID {log_id}: "
        f"Generated {papers_generated}, Loaded {papers_loaded} from cache | "
        f"Summary: {total_summary_time:.2f}s, "
        f"Contributions: {total_contributions_time:.2f}s, "
        f"Gaps: {total_gaps_time:.2f}s, "
        f"Load from cache: {total_load_time:.2f}s | "
        f"Total generation: {total_generation_time:.2f}s"
    )

    # Return both insights and timing stats for inclusion in TIMING SUMMARY
    return {
        "papers": paper_insights,
        "_insight_stats": {
            "total_summary_time": total_summary_time,
            "total_contributions_time": total_contributions_time,
            "total_gaps_time": total_gaps_time,
            "total_load_time": total_load_time,
            "papers_generated": papers_generated,
            "papers_loaded": papers_loaded,
        },
    }


def _parse_args(args: Optional[List[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sensemaking citation network pipeline."
    )
    parser.add_argument("--config", type=str, help="Path to config file.")
    return parser.parse_args(args=args)