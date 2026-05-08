#!/usr/bin/env python3
"""
Log analysis tool for sensemaking pipeline.

Analyzes client logs (research plan throughput, bottlenecks) and server logs
(token throughput) from the last N minutes.

Usage:
    python analyze_logs.py --client-log-dir /path/to/client_logging --server-log-dir /path/to/server_logs
    python analyze_logs.py --minutes 30  # Analyze last 30 minutes (default)
"""

import argparse
import re
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional


def parse_timestamp(line: str) -> Optional[datetime]:
    """Extract timestamp from a log line."""
    # Format: 2026-01-16 00:58:12,786 - ...
    match = re.match(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})', line)
    if match:
        return datetime.strptime(match.group(1), '%Y-%m-%d %H:%M:%S')
    return None


def get_recent_log_files(log_dir: Path, minutes: int) -> List[Path]:
    """Get log files that might contain entries from the last N minutes."""
    now = datetime.now()
    cutoff = now - timedelta(minutes=minutes)

    log_files = []
    for log_file in sorted(log_dir.glob("*.out*")):
        # Check file modification time as a quick filter
        mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
        # Include files modified within the time window (plus some buffer)
        if mtime >= cutoff - timedelta(hours=1):
            log_files.append(log_file)

    return log_files


def analyze_client_logs(log_dir: Path, minutes: int) -> Dict:
    """Analyze client logs for research plan throughput and bottlenecks."""
    now = datetime.now()
    cutoff = now - timedelta(minutes=minutes)

    # Metrics to collect
    research_plans_by_minute: Dict[str, int] = defaultdict(int)
    timing_summaries: List[Dict] = []
    insight_summaries: List[Dict] = []

    log_files = get_recent_log_files(log_dir, minutes)
    print(f"Analyzing {len(log_files)} client log files...")

    for log_file in log_files:
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                current_timing_summary = None

                for line in f:
                    ts = parse_timestamp(line)
                    if ts is None or ts < cutoff:
                        continue

                    # Count research plans completed
                    if "Generating research plan (target mode)" in line and "[END]" in line:
                        minute_key = ts.strftime('%Y-%m-%d %H:%M')
                        research_plans_by_minute[minute_key] += 1

                    if "Generating research plan (infer mode)" in line and "[END]" in line:
                        minute_key = ts.strftime('%Y-%m-%d %H:%M')
                        research_plans_by_minute[minute_key] += 1

                    # Parse TIMING SUMMARY blocks
                    if "[TIMING SUMMARY]" in line:
                        current_timing_summary = {"stages": {}, "timestamp": ts}
                        # Extract paper ID
                        match = re.search(r'Paper ID (\S+)', line)
                        if match:
                            current_timing_summary["paper_id"] = match.group(1)

                    elif current_timing_summary is not None:
                        # Parse stage timing lines
                        # Format: "  - Stage name: 123.45s (12.3%)"
                        match = re.match(r'\s+-\s+(.+?):\s+([\d.]+)s\s+\(([\d.]+)%\)', line)
                        if match:
                            stage_name = match.group(1)
                            duration = float(match.group(2))
                            percentage = float(match.group(3))
                            current_timing_summary["stages"][stage_name] = {
                                "duration": duration,
                                "percentage": percentage
                            }

                            # Check for Generated/Loaded counts
                            gen_match = re.search(r'\[Generated: (\d+), Loaded: (\d+)\]', line)
                            if gen_match:
                                current_timing_summary["generated"] = int(gen_match.group(1))
                                current_timing_summary["loaded"] = int(gen_match.group(2))

                        # Parse sub-stage lines (indented with more spaces)
                        sub_match = re.match(r'\s{6,}-\s+(.+?):\s+([\d.]+)s', line)
                        if sub_match:
                            sub_stage = sub_match.group(1)
                            sub_duration = float(sub_match.group(2))
                            current_timing_summary["stages"][f"  {sub_stage}"] = {
                                "duration": sub_duration,
                                "percentage": 0
                            }

                        # End of timing summary (TOTAL line)
                        if "TOTAL:" in line:
                            match = re.search(r'TOTAL:\s+([\d.]+)s', line)
                            if match:
                                current_timing_summary["total"] = float(match.group(1))
                            timing_summaries.append(current_timing_summary)
                            current_timing_summary = None

                    # Parse INSIGHT SUMMARY
                    if "[INSIGHT SUMMARY]" in line:
                        insight_data = {"timestamp": ts}
                        # Extract counts
                        gen_match = re.search(r'Generated (\d+), Loaded (\d+)', line)
                        if gen_match:
                            insight_data["generated"] = int(gen_match.group(1))
                            insight_data["loaded"] = int(gen_match.group(2))
                        # Extract times
                        for field in ["Summary", "Contributions", "Gaps"]:
                            match = re.search(rf'{field}:\s+([\d.]+)s', line)
                            if match:
                                insight_data[field.lower()] = float(match.group(1))
                        insight_summaries.append(insight_data)

        except Exception as e:
            print(f"Error reading {log_file}: {e}")

    return {
        "research_plans_by_minute": dict(research_plans_by_minute),
        "timing_summaries": timing_summaries,
        "insight_summaries": insight_summaries,
    }


def analyze_server_logs(log_dir: Path, minutes: int) -> Dict:
    """Analyze server logs for token throughput."""
    now = datetime.now()
    cutoff = now - timedelta(minutes=minutes)

    # Metrics to collect
    completions: List[Dict] = []
    tokens_by_minute: Dict[str, Dict] = defaultdict(lambda: {"input": 0, "output": 0, "count": 0, "total_duration": 0})

    log_files = get_recent_log_files(log_dir, minutes)
    print(f"Analyzing {len(log_files)} server log files...")

    for log_file in log_files:
        try:
            with open(log_file, 'r', encoding='utf-8') as f:
                for line in f:
                    ts = parse_timestamp(line)
                    if ts is None or ts < cutoff:
                        continue

                    # Parse completion lines
                    # Format: 2026-01-16 00:58:12,786 - completions - Duration: 109.753s input_tokens=3361 output_tokens=1676
                    if "completions" in line and "Duration:" in line:
                        duration_match = re.search(r'Duration:\s+([\d.]+)s', line)
                        input_match = re.search(r'input_tokens=(\d+)', line)
                        output_match = re.search(r'output_tokens=(\d+)', line)

                        if duration_match and input_match and output_match:
                            duration = float(duration_match.group(1))
                            input_tokens = int(input_match.group(1))
                            output_tokens = int(output_match.group(1))

                            completions.append({
                                "timestamp": ts,
                                "duration": duration,
                                "input_tokens": input_tokens,
                                "output_tokens": output_tokens,
                            })

                            minute_key = ts.strftime('%Y-%m-%d %H:%M')
                            tokens_by_minute[minute_key]["input"] += input_tokens
                            tokens_by_minute[minute_key]["output"] += output_tokens
                            tokens_by_minute[minute_key]["count"] += 1
                            tokens_by_minute[minute_key]["total_duration"] += duration

        except Exception as e:
            print(f"Error reading {log_file}: {e}")

    return {
        "completions": completions,
        "tokens_by_minute": dict(tokens_by_minute),
    }


def print_client_analysis(data: Dict, minutes: int) -> None:
    """Print client log analysis results."""
    print("\n" + "="*80)
    print(f"CLIENT LOG ANALYSIS (Last {minutes} minutes)")
    print("="*80)

    # Research plans per minute
    plans_by_minute = data["research_plans_by_minute"]
    if plans_by_minute:
        print("\n--- Research Plans Per Minute ---")
        total_plans = sum(plans_by_minute.values())
        sorted_minutes = sorted(plans_by_minute.keys())

        for minute in sorted_minutes[-10:]:  # Show last 10 minutes
            print(f"  {minute}: {plans_by_minute[minute]} plans")

        if len(sorted_minutes) > 0:
            avg_per_minute = total_plans / len(sorted_minutes)
            print(f"\n  Total: {total_plans} plans")
            print(f"  Average: {avg_per_minute:.2f} plans/minute")
            print(f"  Projected hourly: {avg_per_minute * 60:.0f} plans/hour")
    else:
        print("\n  No research plans found in the time window")

    # Most recent paper IDs
    timing_summaries = data["timing_summaries"]
    if timing_summaries:
        # Sort by timestamp and get 3 most recent
        sorted_summaries = sorted(timing_summaries, key=lambda x: x.get("timestamp", datetime.min), reverse=True)
        recent_ids = [s.get("paper_id", "unknown") for s in sorted_summaries[:3]]
        print("\n--- 3 Most Recently Processed Papers ---")
        for i, paper_id in enumerate(recent_ids, 1):
            print(f"  {i}. {paper_id}")

    # Timing summary aggregation
    if timing_summaries:
        print("\n--- Aggregated Timing Breakdown ---")
        stage_totals: Dict[str, float] = defaultdict(float)
        stage_counts: Dict[str, int] = defaultdict(int)
        total_generated = 0
        total_loaded = 0

        for summary in timing_summaries:
            for stage, info in summary.get("stages", {}).items():
                stage_totals[stage] += info["duration"]
                stage_counts[stage] += 1
            total_generated += summary.get("generated", 0)
            total_loaded += summary.get("loaded", 0)

        # Calculate averages and totals
        grand_total = sum(stage_totals.values())

        print(f"\n  Papers processed: {len(timing_summaries)}")
        print(f"  Insights generated: {total_generated}, Insights loaded from cache: {total_loaded}")
        print(f"\n  Stage breakdown (total time across all papers):")

        # Sort by total time descending
        sorted_stages = sorted(stage_totals.items(), key=lambda x: x[1], reverse=True)
        for stage, total_time in sorted_stages:
            if not stage.startswith("  "):  # Skip sub-stages for main view
                avg_time = total_time / stage_counts[stage] if stage_counts[stage] > 0 else 0
                pct = (total_time / grand_total * 100) if grand_total > 0 else 0
                print(f"    {stage}: {total_time:.1f}s total ({pct:.1f}%), avg {avg_time:.1f}s/paper")

        # Show sub-stage breakdown for insights
        print(f"\n  Insight generation sub-breakdown:")
        for stage, total_time in sorted_stages:
            if stage.startswith("  "):
                avg_time = total_time / stage_counts[stage] if stage_counts[stage] > 0 else 0
                print(f"    {stage}: {total_time:.1f}s total, avg {avg_time:.1f}s/paper")
    else:
        print("\n  No timing summaries found in the time window")


def print_server_analysis(data: Dict, minutes: int) -> None:
    """Print server log analysis results."""
    print("\n" + "="*80)
    print(f"SERVER LOG ANALYSIS (Last {minutes} minutes)")
    print("="*80)

    completions = data["completions"]
    tokens_by_minute = data["tokens_by_minute"]

    if not completions:
        print("\n  No completion data found in the time window")
        return

    # Overall stats
    total_input = sum(c["input_tokens"] for c in completions)
    total_output = sum(c["output_tokens"] for c in completions)
    total_tokens = total_input + total_output
    total_duration = sum(c["duration"] for c in completions)
    total_seconds = minutes * 60

    print(f"\n--- Overall Token Statistics ---")
    print(f"  Total completions: {len(completions)}")
    print(f"  Total input tokens: {total_input:,}")
    print(f"  Total output tokens: {total_output:,}")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Total generation time: {total_duration:.1f}s")

    # Throughput per second (based on --minutes argument)
    print(f"\n--- Throughput Per Second (over {minutes} min window) ---")
    print(f"  Input tokens/sec: {total_input / total_seconds:,.1f}")
    print(f"  Output tokens/sec: {total_output / total_seconds:,.1f}")
    print(f"  Total tokens/sec: {total_tokens / total_seconds:,.1f}")

    # Throughput calculations per minute
    if len(tokens_by_minute) > 0:
        time_span_minutes = len(tokens_by_minute)

        print(f"\n--- Throughput Per Minute (over {time_span_minutes} active min) ---")
        print(f"  Input tokens/minute: {total_input / time_span_minutes:,.0f}")
        print(f"  Output tokens/minute: {total_output / time_span_minutes:,.0f}")
        print(f"  Total tokens/minute: {total_tokens / time_span_minutes:,.0f}")
        print(f"  Completions/minute: {len(completions) / time_span_minutes:.1f}")

        # Per-completion averages
        avg_input = total_input / len(completions)
        avg_output = total_output / len(completions)
        avg_duration = total_duration / len(completions)

        print(f"\n--- Per-Completion Averages ---")
        print(f"  Avg input tokens: {avg_input:.0f}")
        print(f"  Avg output tokens: {avg_output:.0f}")
        print(f"  Avg duration: {avg_duration:.1f}s")
        print(f"  Avg output tokens/sec: {avg_output / avg_duration:.1f}")

    # Per-minute breakdown (last 10 minutes)
    if tokens_by_minute:
        print(f"\n--- Per-Minute Breakdown (last 10 minutes) ---")
        sorted_minutes = sorted(tokens_by_minute.keys())
        for minute in sorted_minutes[-10:]:
            info = tokens_by_minute[minute]
            total = info["input"] + info["output"]
            print(f"  {minute}: {info['count']} completions, {total:,} tokens ({info['input']:,} in, {info['output']:,} out)")


def main():
    parser = argparse.ArgumentParser(description="Analyze sensemaking pipeline logs")
    parser.add_argument("--client-log-dir", type=str,
                        default="/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/client_logging",
                        help="Directory containing client log files")
    parser.add_argument("--server-log-dir", type=str,
                        default="/lustre/fs0/scratch/jmooney/sciphi-data/outputs/Qwen235B_outputs_large_run/server_logging",
                        help="Directory containing server log files (vllm_router logs)")
    parser.add_argument("--minutes", type=int, default=10,
                        help="Number of minutes to analyze (default: 10)")
    parser.add_argument("--client-only", action="store_true",
                        help="Only analyze client logs")
    parser.add_argument("--server-only", action="store_true",
                        help="Only analyze server logs")

    args = parser.parse_args()

    print(f"Analyzing logs from the last {args.minutes} minutes...")
    print(f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if not args.server_only:
        client_log_dir = Path(args.client_log_dir)
        if client_log_dir.exists():
            client_data = analyze_client_logs(client_log_dir, args.minutes)
            print_client_analysis(client_data, args.minutes)
        else:
            print(f"Client log directory not found: {client_log_dir}")

    if not args.client_only:
        server_log_dir = Path(args.server_log_dir)
        if server_log_dir.exists():
            server_data = analyze_server_logs(server_log_dir, args.minutes)
            print_server_analysis(server_data, args.minutes)
        else:
            print(f"Server log directory not found: {server_log_dir}")


if __name__ == "__main__":
    main()
