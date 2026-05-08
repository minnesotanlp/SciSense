import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset, DataLoader

import pickle

# Import from existing data_formatter - adjust path based on actual location
import sys
sys.path.insert(0, '/home/jmooney/sciphi-prod/sensemaking/src')
from sensemaking.data_formatter import S2orcReader


@dataclass
class SFTExample:
    """Represents a single training example"""
    source_id: str
    source_paper: str
    target_ids: List[str]
    target_papers: List[str]
    research_plan: str
    is_inferred: bool
    prompt_text: str  # Text before research plan (for loss masking)
    full_text: str    # Complete formatted text


class ResearchPlanDataset(Dataset):
    """Dataset for supervised fine-tuning on research plans"""
    
    def __init__(
        self,
        root_path: str = "/lustre/fs0/scratch/jmooney/sciphi-data",
        inference_run_name: str = "Qwen235B_outputs_large_run",
        max_citations: int = 5,
        character_budget: int = 60_000,
        seed: int = 42,
        is_dgx: bool = True,
        use_ground_truth_reference: bool = True,
        add_bibliography: bool = True,
        scan_inferred: bool = True,
        scan_target: bool = True,
        load_file: Optional[str] = None,
    ):
        self.run_path = Path(root_path) / "outputs" / inference_run_name
        self.max_citations = max_citations
        self.character_budget = character_budget
        self.seed = seed
        self.is_dgx = is_dgx
        self.use_ground_truth_reference = use_ground_truth_reference
        self.add_bibliography = add_bibliography
        random.seed(seed)
        
        print("Loading s2orc mapping (this may take a moment)...")
        hash_path = Path(root_path) / "hash_tables" / "s2orc_to_file.json"
        try:
            with open(hash_path, 'r') as f:
                self.s2orc_to_filename = json.load(f)
            print(f"Loaded s2orc mapping with {len(self.s2orc_to_filename)} entries")
        except Exception as e:
            print(f"Error loading s2orc mapping: {e}")
            self.s2orc_to_filename = {}

        if load_file is not None:
            try:
                with open(load_file, 'rb') as f:
                    self.dataset_entries = pickle.load(f)
                print(f"Loaded dataset entries from {load_file}, total size: {len(self.dataset_entries)}")
                return
            except Exception as e:
                print(f"Error loading dataset entries from {load_file}: {e}")
        
        
        self.inferred_plan_ids = []
        self.research_plan_ids = []
        # Scan directories to build dataset indices
        if scan_inferred:
            self.inferred_plan_ids = self._scan_directory(
                self.run_path / "inferred_research_plan"
            )
        if scan_target:
            self.research_plan_ids = self._scan_directory(
                self.run_path / "research_plan"
            )
        
        if not self.inferred_plan_ids and not self.research_plan_ids:
            raise ValueError("No research plans found in either directory!")
        
        self.target_start_index = len(self.inferred_plan_ids)
        
        # Create combined dataset with type labels
        self.dataset_entries = []
        for paper_id in self.inferred_plan_ids:
            self.dataset_entries.append((paper_id, True))  # True = inferred
        for paper_id in self.research_plan_ids:
            self.dataset_entries.append((paper_id, False))  # False = regular
        
        random.shuffle(self.dataset_entries)
        
        print(f"Loaded {len(self.inferred_plan_ids)} inferred research plans")
        print(f"Loaded {len(self.research_plan_ids)} research plans")
        print(f"Total dataset size: {len(self.dataset_entries)}")

    def save_dataset(self, filepath: str, indices: List[int]):
        """Save dataset entries to a pickle file"""
        selected_dataset_entries = [self.dataset_entries[i] for i in indices]
        try:
            with open(filepath, 'wb') as f:
                pickle.dump(selected_dataset_entries, f)
            print(f"Saved dataset entries to {filepath}")
        except Exception as e:
            print(f"Error saving dataset entries: {e}")
    
    def _scan_directory(self, directory: Path) -> List[int]:
        """Scan directory recursively for .md files and extract paper IDs"""
        paper_ids = []
        
        if not directory.exists():
            print(f"Warning: Directory {directory} does not exist")
            return paper_ids
        
        for md_file in directory.rglob("*.md"):
            try:
                paper_id = int(md_file.stem)
                paper_ids.append(paper_id)
            except ValueError:
                print(f"Warning: Could not parse paper ID from {md_file}")
                continue
        
        return sorted(paper_ids)
    
    def _get_paper_location(self, run_path: Path, paper_id: int) -> Path:
        """Get the directory path for a given paper ID"""
        x_string = f"{int(paper_id) // (250 * 250)}"
        y_string = f"{int(paper_id) // 250}"
        dir_path = run_path / x_string / y_string
        return dir_path
    
    def _load_markdown(self, paper_id: int, is_inferred: bool) -> Optional[str]:
        """Load markdown file for a given paper ID"""
        subdir = "inferred_research_plan" if is_inferred else "research_plan"
        dir_path = self._get_paper_location(
            self.run_path / subdir / "full", paper_id
        )
        md_path = dir_path / f"{paper_id}.md"
        
        try:
            with open(md_path, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            print(f"Warning: Markdown file not found: {md_path}")
            return None
        except Exception as e:
            print(f"Error loading markdown {md_path}: {e}")
            return None
    
    def _load_network(self, paper_id: int) -> Optional[Dict]:
        """Load network.json for a given paper ID"""
        dir_path = self._get_paper_location(
            self.run_path / "network", paper_id
        )
        network_path = dir_path / f"{paper_id}_citation_network.json"
        
        try:
            with open(network_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: Network file not found: {network_path}")
            return None
        except json.JSONDecodeError as e:
            print(f"Error decoding network JSON {network_path}: {e}")
            return None
        except Exception as e:
            print(f"Error loading network {network_path}: {e}")
            return None
    
    def _get_target_ids(self, network: Dict, source_id: str) -> List[str]:
        """Extract target paper IDs from network edges"""
        target_ids = []
        edges = network.get('edges', [])
        
        for edge in edges:
            if str(edge.get('source')) == str(source_id):
                target_ids.append(str(edge.get('target')))
        
        return target_ids
    
    def _load_paper_text(self, paper_id: str) -> Optional[str]:
        """Load paper text from S2ORC dataset"""
        try:
            original_loc = self.s2orc_to_filename.get(paper_id, None)
            if original_loc is None:
                return None
            
            data = S2orcReader.read_file_data(original_loc, self.is_dgx)
            text = data.get('content', {}).get('text', '')
            
            # Optionally prune bibliography if requested
            if not self.add_bibliography:
                try:
                    annotations = data.get('content', {}).get('annotations', {})
                    bibentry_raw = annotations.get('bibentry', None)
                    if bibentry_raw is not None:
                        # bibentry may be a JSON string or already parsed
                        import json as _json
                        if isinstance(bibentry_raw, str):
                            parsed = _json.loads(bibentry_raw)
                        else:
                            parsed = bibentry_raw
                        if isinstance(parsed, (list, tuple)) and parsed:
                            bib0 = parsed[0]
                            if isinstance(bib0, dict) and 'start' in bib0:
                                bib_start = bib0['start']
                                if isinstance(bib_start, int) and 0 <= bib_start <= len(text):
                                    text = text[:bib_start]
                except Exception:
                    # On any failure, return original text
                    pass
            
            return text
        except FileNotFoundError:
            return None
        except Exception as e:
            print(f"Error loading paper {paper_id}: {e}")
            return None
    
    def _format_prompt(self, example: SFTExample) -> Tuple[str, str]:
        """
        Format the training prompt
        Returns: (prompt_text, full_text) where prompt_text is everything before research plan
        """
        prompt_parts = ["Given the list of cited papers below, create a very specific research plan that builds on these works and can be executed effectively."]
        if not example.is_inferred:
            prompt_parts.append("Output a research plan which contains implementation detail and practical steps.")
        
        # Build id -> paper text mapping for available loaded targets
        id_to_text = {tid: t for tid, t in zip(example.target_ids, example.target_papers)}
        
        # Decide which target IDs to include, up to self.max_citations
        selected_ids = []
        remaining_ids = [tid for tid in example.target_ids if tid in id_to_text]
        

        if self.use_ground_truth_reference:
            # Extract bracketed IDs from research_plan, count frequency
            try:
                import re, collections
                found = re.findall(r'\[\[\s*(\d+)\s*\]\]', example.research_plan)
                if found:
                    freq = collections.Counter(found)
                    # keep only those that are present in remaining_ids
                    candidates = [pid for pid in freq if pid in remaining_ids]
                    # sort by frequency desc
                    candidates_sorted = sorted(candidates, key=lambda x: -freq[x])
                    for cid in candidates_sorted:
                        if cid not in selected_ids and cid in id_to_text:
                            selected_ids.append(cid)
                        if len(selected_ids) >= self.max_citations:
                            break
            except Exception:
                # if parsing fails, fall back to random selection below
                selected_ids = []
        
        # Fill remaining slots by random sampling
        need = max(0, self.max_citations - len(selected_ids))
        if need > 0:
            remaining_pool = [tid for tid in remaining_ids if tid not in selected_ids]
            if remaining_pool:
                rng = random.Random(self.seed)
                # If use_ground_truth_reference is False, simply choose max_citations at random
                sample_count = min(need, len(remaining_pool))
                try:
                    chosen = rng.sample(remaining_pool, sample_count)
                except ValueError:
                    chosen = remaining_pool[:sample_count]
                selected_ids.extend(chosen)
        
        #Calculate the number of tokens in the research plan + each part of prompt_parts
        plan_length = len(example.research_plan)
        prompt_length = sum(len(part) for part in prompt_parts)
        available_chars = self.character_budget - plan_length - prompt_length - 100  #buffer for formatting
        chars_per_paper = available_chars // max(1, len(selected_ids))


        # Format only selected papers into prompt_parts
        for i, target_id in enumerate(selected_ids):
            raw_text = id_to_text.get(target_id, "")

            if chars_per_paper <= 0 or not raw_text:
                truncated_text = ""
            else:
                # Hard cap
                candidate = raw_text[:chars_per_paper]

                # Soft truncate at last newline before cap
                newline_idx = candidate.rfind("\n")
                if newline_idx > 0:
                    candidate = candidate[:newline_idx]

                truncated_text = candidate

            prompt_parts.append(
                f"Cited Paper {i} [[{target_id}]] "
                f"(truncated to ~{chars_per_paper} characters):"
            )
            prompt_parts.append(truncated_text)
            prompt_parts.append("")
        

        plan_header = "Inferred Research Plan:" if example.is_inferred else "Target Research Plan:"
        prompt_parts.append(plan_header)

        prompt_text = "\n".join(prompt_parts) + "\n"
        full_text = prompt_text + example.research_plan
        
        return prompt_text, full_text
    
    def __len__(self) -> int:
        return len(self.dataset_entries)

    def return_empty_example(self) -> SFTExample:
        """Return an empty example for error handling"""
        return SFTExample(
            source_id="",
            source_paper="",
            target_ids=[],
            target_papers=[],
            research_plan=" ",
            is_inferred=False,
            prompt_text=" ",
            full_text="  "
        )
    
    def __getitem__(self, idx: int) -> Optional[SFTExample]:
        """Get a single formatted training example"""
        paper_id, is_inferred = self.dataset_entries[idx]
        
        # Load research plan markdown
        research_plan = self._load_markdown(paper_id, is_inferred)
        if research_plan is None:
            return self.return_empty_example()
        
        # Load network
        network = self._load_network(paper_id)
        if network is None:
            return self.return_empty_example()
        
        # Get target paper IDs
        target_ids = self._get_target_ids(network, str(paper_id))
        
        # Randomly sample up to max_citations
        if len(target_ids) > self.max_citations:
            rng = random.Random(self.seed + idx)
            target_ids = rng.sample(target_ids, self.max_citations)
        
        # Load source paper (not used in current prompt format)
        source_paper = self._load_paper_text(str(paper_id))
        if source_paper is None:
            source_paper = ""
        
        # Load target papers
        target_papers = []
        valid_target_ids = []
        for target_id in target_ids:
            target_text = self._load_paper_text(target_id)
            if target_text is not None:
                target_papers.append(target_text)
                valid_target_ids.append(target_id)
        
        # Create example
        example = SFTExample(
            source_id=str(paper_id),
            source_paper=source_paper,
            target_ids=valid_target_ids,
            target_papers=target_papers,
            research_plan=research_plan,
            is_inferred=is_inferred,
            prompt_text="",  # Will be set below
            full_text=""     # Will be set below
        )
        
        # Format prompt
        prompt_text, full_text = self._format_prompt(example)
        example.prompt_text = prompt_text
        example.full_text = full_text
        
        
        return example
    
    def estimate_token_counts(self, tokenizer, num_samples: int = 100) -> Dict[str, float]:
        """
        Estimate token counts across a sample of the dataset
        
        Args:
            tokenizer: HuggingFace tokenizer to use for counting
            num_samples: Number of samples to analyze
            
        Returns:
            Dictionary with statistics about token counts
        """
        import numpy as np
        from tqdm import tqdm
        
        token_counts = []
        sample_indices = random.sample(range(len(self)), min(num_samples, len(self)))
        
        print(f"Analyzing token counts for {len(sample_indices)} samples...")
        
        for idx in tqdm(sample_indices, desc="Tokenizing samples"):
            example = self[idx]
            if example is not None:
                tokens = tokenizer(example, return_tensors='pt', truncation=False)
                token_count = tokens['input_ids'].shape[1]
                token_counts.append(token_count)
        
        if not token_counts:
            return {
                'mean': 0,
                'median': 0,
                'min': 0,
                'max': 0,
                'std': 0,
                'percentile_90': 0,
                'percentile_95': 0,
                'percentile_99': 0,
                'num_samples': 0
            }
        
        token_counts = np.array(token_counts)
        
        return {
            'mean': float(np.mean(token_counts)),
            'median': float(np.median(token_counts)),
            'min': float(np.min(token_counts)),
            'max': float(np.max(token_counts)),
            'std': float(np.std(token_counts)),
            'percentile_90': float(np.percentile(token_counts, 90)),
            'percentile_95': float(np.percentile(token_counts, 95)),
            'percentile_99': float(np.percentile(token_counts, 99)),
            'num_samples': len(token_counts)
        }


def collate_fn(batch: List[Optional[SFTExample]]) -> List[SFTExample]:
    """Custom collate function to handle None values"""
    return [item for item in batch if item is not None]


def create_dataloader(
    batch_size: int = 1,
    num_workers: int = 4,
    rank: int = 0,
    world_size: int = 1,
    **dataset_kwargs
) -> DataLoader:
    """Create a DataLoader for the research plan dataset"""
    dataset = ResearchPlanDataset(**dataset_kwargs)
    
    # Use DistributedSampler if running in distributed mode
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=dataset_kwargs.get('seed', 42)
        )
        shuffle = False
    else:
        sampler = None
        shuffle = True
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )


if __name__ == "__main__":
    # Replace testing code: save prompt_text from first example for datasets with and without bibliography
    from pathlib import Path
    out_dir = Path("/home/jmooney/tmp")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Dataset with bibliography
    print("Creating dataset with bibliography...")
    ds_with = ResearchPlanDataset(add_bibliography=True)
    print("Creating dataset without bibliography...")
    # Dataset without bibliography
    ds_without = ResearchPlanDataset(add_bibliography=False)
    
    # Return the second non-none example (to skip any initial load failures)
    def nth_non_none_example(ds, n):
        count = 0
        for i in range(len(ds)):
            ex = ds[i]
            if ex is not None:
                count += 1
                if count == n:
                    return ex
        return None
    
    ex_with = nth_non_none_example(ds_with, 1)
    ex_without = nth_non_none_example(ds_without, 1)


    print("Saving prompt texts...")
    if ex_with is not None:
        Path(out_dir / "prompt_with_bib.txt").write_text(ex_with.full_text, encoding="utf-8")
        Path(out_dir / "prompt_with_bib_research_plan.txt").write_text(ex_with.research_plan, encoding="utf-8")
        Path(out_dir / "prompt_with_bib_prompt_text.txt").write_text(ex_with.prompt_text, encoding="utf-8")
    if ex_without is not None:
        Path(out_dir / "prompt_without_bib.txt").write_text(ex_without.full_text, encoding="utf-8")
        Path(out_dir / "prompt_without_bib_research_plan.txt").write_text(ex_without.research_plan, encoding="utf-8")
        Path(out_dir / "prompt_without_bib_prompt_text.txt").write_text(ex_without.prompt_text, encoding="utf-8")
