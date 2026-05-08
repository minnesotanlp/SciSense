import os
import json
import re
import random
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from datasets import load_dataset


@dataclass
class CitationLinkingConfig:
    """Configuration for citation linking operations"""
    data_path: str
    s2orc_hash_map_path: str
    output_dir: Optional[str] = None
    save_files: bool = True

    def __post_init__(self):
        if self.output_dir and self.save_files:
            Path(self.output_dir).mkdir(parents=True, exist_ok=True)


class DocumentParser:
    """Handles parsing of document structure from s2orc objects"""

    def __init__(self, s2orc_object: Dict):
        self.s2orc_object = s2orc_object
        self.s2orc_text = s2orc_object.get('content', {}).get('text', '')

    @property
    def titles(self) -> List[str]:
        titles = []
        raw = self.s2orc_object.get('content', {}).get('annotations', {}).get('title')
        if raw is None:
            print("No titles found in s2orc object")
            return None
        parsed_titles = json.loads(raw)

        for t in parsed_titles:
            start_idx = int(t.get('start'))
            end_idx = int(t.get('end'))
            title_text = self.s2orc_text[start_idx:end_idx]
            if title_text not in titles:
                titles.append(title_text)

        return titles

    @property
    def abstract(self) -> str:
        raw = self.s2orc_object.get('content', {}).get('annotations', {}).get('abstract')
        if raw is None:
            print("No abstract found in s2orc object")
            return None
        parsed_abstract = json.loads(raw)
        return parsed_abstract

    @property
    def section_headers(self) -> List[str]:
        raw = self.s2orc_object.get('content', {}).get('annotations', {}).get('sectionheader')
        parsed_section_headers = json.loads(raw)

        section_headers = []
        for h in parsed_section_headers:
            start_idx = int(h['start'])
            end_idx = int(h['end'])
            header_text = self.s2orc_text[start_idx:end_idx].lower().strip()
            section_headers.append(header_text)

        return section_headers

    @property
    def paragraphs(self) -> List[Dict]:
        raw = self.s2orc_object.get('content', {}).get('annotations', {}).get('paragraph')
        parsed_paragraphs = json.loads(raw)
        return parsed_paragraphs

    @property
    def author_names(self) -> List[str]:
        authors_first_name = self.s2orc_object.get('content', {}).get('annotations', {}).get('authorfirstname')
        authors_last_name = self.s2orc_object.get('content', {}).get('annotations', {}).get('authorlastname')
        if authors_first_name is None or authors_last_name is None:
            print("No author names found in s2orc object")
            return []
        authors_first_name = json.loads(authors_first_name)
        authors_last_name = json.loads(authors_last_name)

        authors = []
        for first_name, last_name in zip(authors_first_name, authors_last_name):
            first_name_start_idx = int(first_name.get('start'))
            first_name_end_idx = int(first_name.get('end'))
            last_name_start_idx = int(last_name.get('start'))
            last_name_end_idx = int(last_name.get('end'))

            first_name_text = self.s2orc_text[first_name_start_idx:first_name_end_idx]
            last_name_text = self.s2orc_text[last_name_start_idx:last_name_end_idx]
            authors.append({
                'name': f"{first_name_text} {last_name_text}",
                'start': first_name_start_idx,
                'end': last_name_end_idx
            })

        return authors

    @property
    def bibref(self) -> List[Dict]:
        raw = self.s2orc_object.get('content', {}).get('annotations', {}).get('bibref')
        if raw is None:
            print("No bibref found in s2orc object")
            return []
        parsed_bibref = json.loads(raw)
        return parsed_bibref

    def get_bid_to_corpusid_map(self) -> Dict[str, str]:
        bibentry = self.s2orc_object.get('content', {}).get('annotations', {}).get('bibentry', [])
        if bibentry is None:
            print("No bibentry found in s2orc object")
            return {}
        bibentry = json.loads(bibentry)

        bid_to_corpusid = {
            b.get('attributes', {}).get('id'): b.get('attributes', {}).get('matched_paper_id')
            for b in bibentry
        }
        return bid_to_corpusid


class OutputFormatter:
    """Handles output formatting for citation linking results"""

    def __init__(self, s2orc_object: Dict):
        self.s2orc_object = s2orc_object
        self.document_parser = DocumentParser(s2orc_object)

    def reasoning_json(self, processed_result: Dict, citations: List[Dict]) -> Dict:
        """
        Format output in reasoning JSON format

        Args:
            text: Processed text with citations replaced
            citations: List of citation blocks
            pes2o_object: Original pes2o object
            s2orc_object: Original s2orc object

        Returns:
            Formatted dictionary with corpus ID, processed text, citations, and metadata
        """
        corpus_id = self.s2orc_object.get('corpusid')

        count = 0
        for citation in citations:
            count += len(citation.get('citee', []))

        output = {
            corpus_id: {
                '_corpus_id': corpus_id,
                'title': json.dumps(self.document_parser.titles, separators=(',', ':')),
                'authors': json.dumps(self.document_parser.author_names, separators=(',', ':')),
                'abstract': processed_result.get('abstract', None),
                'abstract_span': processed_result.get('abstract_span', None),
                'introduction': processed_result.get('introduction', None),
                'introduction_span': processed_result.get('introduction_span', None),
                'related_work': processed_result.get('related_work', None),
                'related_work_span': processed_result.get('related_work_span', None),
                'text': processed_result.get('text', None),
                'cites': json.dumps(citations, separators=(',', ':')),
                'citation_count': count,
            }
        }
        return output


class DatasetManager:
    """Manages dataset loading and hash map operations"""

    def __init__(self, config: CitationLinkingConfig):
        self.config = config
        self.s2orc_to_file_hash_map = self._load_json(config.s2orc_hash_map_path)
        self._dataset = None
        self._matched_indices = None

    @staticmethod
    def _load_json(file_path: str) -> Dict:
        """Load JSON file with error handling"""
        try:
            with open(file_path, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading {file_path}: {e}")
            return {}

    @staticmethod
    def _save_json(data: any, file_path: str) -> None:
        """Save data to JSON file with error handling"""
        try:
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, "w", encoding='utf-8') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving to {file_path}: {e}")

    @property
    def dataset(self):
        """Lazy load dataset"""
        if self._dataset is None:
            self._dataset = load_dataset("allenai/peS2o", "v2", split="train")
        return self._dataset

    @property
    def matched_indices(self) -> List[int]:
        """Get indices where source is 's2orc/train'"""
        cache = Path(self.config.output_dir) / "pes2o_indices.json"
        if self._matched_indices is None:
            if cache.exists():
                with open(cache, "r") as f:
                    self._matched_indices = json.load(f)
            else:
                print("Finding matched indices...")
                self._matched_indices = [
                    i for i, ex in enumerate(tqdm(self.dataset))
                    if ex['source'] == 's2orc/train'
                ]
        return self._matched_indices

    def get_s2orc_filename(self, corpus_id: str) -> Optional[str]:
        """Get s2orc filename from corpus ID"""
        return self.s2orc_to_file_hash_map.get(corpus_id)


class CitationProcessor:
    """Handles citation processing and replacement"""

    @staticmethod
    def get_local_citations(
        bibref: List[Dict],
        bid_to_corpusid_map: Dict[str, str],
        target_span: Tuple[int, int]
    ) -> List[Dict]:
        """
        Process citations from s2orc object and match them in local context

        Args:
            bibref: List of bibliographic references
            bid_to_corpusid_map: Mapping from bid to corpus ID
            target_span: The span of text being processed

        Returns:
            List of merged citation blocks
        """
        merged_citations = []
        current_block = None

        for c in bibref:
            start_idx = int(c.get('start', 0))
            end_idx = int(c.get('end', 0))
            bid = c.get('attributes', {}).get('ref_id')
            corpus_id = bid_to_corpusid_map.get(bid)

            if start_idx is None or end_idx is None or bid is None:
                continue

            if end_idx <= target_span[0] or start_idx >= target_span[1]:
                continue

            start_idx -= target_span[0]
            end_idx -= target_span[0]

            if current_block and start_idx == current_block['end']:
                current_block['end'] = end_idx
                current_block['citee'].append(corpus_id)
            else:
                if current_block:
                    merged_citations.append(current_block)

                current_block = {
                    'start': start_idx,
                    'end': end_idx,
                    'citee': [corpus_id]
                }

        if current_block:
            merged_citations.append(current_block)

        return merged_citations

    @staticmethod
    def get_global_citations(
        bibref: List[Dict],
        bid_to_corpusid_map: Dict[str, str],
    ) -> List[Dict]:
        """
        Process citations from s2orc object and match them in global context

        Args:
            bibref: List of bibliographic references
            bid_to_corpusid_map: Mapping from bid to corpus ID

        Returns:
            List of merged citation blocks
        """
        merged_citations = []
        current_block = None

        for c in bibref:
            start_idx = int(c.get('start', 0))
            end_idx = int(c.get('end', 0))
            bid = c.get('attributes', {}).get('ref_id')
            corpus_id = bid_to_corpusid_map.get(bid)

            if start_idx is None or end_idx is None or bid is None:
                continue

            if current_block and start_idx == current_block['end']:
                current_block['end'] = end_idx
                current_block['citee'].append(corpus_id)
            else:
                if current_block:
                    merged_citations.append(current_block)

                current_block = {
                    'start': start_idx,
                    'end': end_idx,
                    'citee': [corpus_id]
                }

        if current_block:
            merged_citations.append(current_block)

        return merged_citations

    @staticmethod
    def replace_citations(text: str, merged_citations: List[Dict]) -> str:
        """
        Replace citations in text with corpus ID format

        Args:
            text: Original text containing citations
            merged_citations: List of citation blocks with start, end, and corpus_ids

        Returns:
            Text with citations replaced by corpus ID format
        """
        # Sort citations by start index descending to avoid offset issues
        merged_citations_sorted = sorted(
            merged_citations,
            key=lambda x: x['start'],
            reverse=True
        )

        length_changes = {}

        for block in merged_citations_sorted:
            start = block['start']
            end = block['end']
            corpus_str = '[' + ', '.join(f'{{{cid}}}' for cid in block['citee']) + ']'
            text = text[:start] + corpus_str + text[end:]
            length_changes[start] = len(corpus_str) - (end - start)

        updated_citations = []
        for block in sorted(merged_citations, key=lambda x: x['start']):
            cumulative_offset = sum(
                change for pos, change in length_changes.items()
                if pos < block['start']
            )

            new_start = block['start'] + cumulative_offset
            corpus_str = '[' + ', '.join(f'{{{cid}}}' for cid in block['citee']) + ']'
            new_end = new_start + len(corpus_str)

            updated_block = block.copy()
            updated_block['start'] = new_start
            updated_block['end'] = new_end
            updated_citations.append(updated_block)

        return text, updated_citations, length_changes

    @staticmethod
    def span_update(original_start: int, original_end: int, length_changes: Dict[int, int]) -> Tuple[int, int]:
        """
        Update the start and end spans based on length changes.

        Args:
            original_start: The original start index.
            original_end: The original end index.
            length_changes: A dictionary mapping positions to their length changes.

        Returns:
            A tuple containing the updated start and end indices.
        """
        start_offset = sum(
            change for pos, change in length_changes.items()
            if pos < original_start
        )
        end_offset = sum(
            change for pos, change in length_changes.items()
            if pos < original_end
        )

        updated_start = original_start + start_offset
        updated_end = original_end + end_offset

        return updated_start, updated_end


class CitationLinker:
    """Main class for citation linking operations"""

    def __init__(self, config: CitationLinkingConfig):
        self.config = config
        self.data_manager = DatasetManager(config)
        self.processor = CitationProcessor()

    def load_s2orc_object(self, corpus_id: str) -> Optional[Dict]:
        """Load s2orc object by corpus ID"""
        filename = self.data_manager.get_s2orc_filename(corpus_id)
        if not filename:
            print(f"No s2orc filename found for corpus ID {corpus_id}")
            return None

        s2orc_file_path = os.path.join(self.config.data_path, filename)
        try:
            with open(s2orc_file_path, 'r') as file:
                s2orc_object = json.load(file)

            if not isinstance(s2orc_object, dict) or str(s2orc_object.get("corpusid")) != corpus_id:
                print(f"Corpus ID mismatch in {filename}")
                return None

            return s2orc_object

        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading s2orc object for {corpus_id}: {e}")
            return None

    def process_sample(self, corpus_id: str) -> Optional[Dict]:
        """
        Process a single s2orc sample with citation linking

        Args:
            corpus_id: The corpus ID of the s2orc sample
            format: Output format ("standard" or "reasoning")

        Returns:
            Processed result dictionary or None if processing failed
        """
        print(f"Processing corpus ID: {corpus_id}")

        # Load s2orc object
        s2orc_object = self.load_s2orc_object(corpus_id)
        if not s2orc_object:
            return None

        document_parser = DocumentParser(s2orc_object)
        s2orc_text = document_parser.s2orc_text

        processed_result = {}

        global_citations = self.processor.get_global_citations(
            document_parser.bibref,
            document_parser.get_bid_to_corpusid_map()
        )
        processed_text, citation_blocks, length_changes = self.processor.replace_citations(s2orc_text, global_citations)
        processed_result['text'] = processed_text

        if document_parser.abstract is not None:
            abstract_start, abstract_end = CitationProcessor.span_update(
                int(document_parser.abstract[0]['start']),
                int(document_parser.abstract[0]['end']),
                length_changes
            )
            processed_result['abstract'] = processed_text[abstract_start:abstract_end]
            processed_result['abstract_span'] = (abstract_start, abstract_end)

        for s, original_p in zip(document_parser.section_headers, document_parser.paragraphs):
            if s in ['introduction', 'related work']:
                updated_start, updated_end = CitationProcessor.span_update(
                    int(original_p['start']),
                    int(original_p['end']),
                    length_changes
                )

                # Extract section text using updated span
                section_text = processed_text[updated_start:updated_end]

                if s == 'introduction':
                    processed_result['introduction'] = section_text
                    processed_result['introduction_span'] = (updated_start, updated_end)
                    print("Introduction found")
                elif s == 'related work':
                    processed_result['related_work'] = section_text
                    processed_result['related_work_span'] = (updated_start, updated_end)
                    print("Related Work found")

        output_formatter = OutputFormatter(s2orc_object)
        result = output_formatter.reasoning_json(processed_result, citation_blocks)

        # Save individual files if requested
        if self.config.save_files and self.config.output_dir:
            self._save_processed_result(corpus_id, result, s2orc_object)

        return result

    def _save_processed_result(self, corpus_id: str, result: Dict, s2orc_object: Dict):
        """Save processed result and related files"""
        # Save processed result
        result_path = os.path.join(self.config.output_dir, "reasoning", f"processed_{corpus_id}.json")
        DatasetManager._save_json(result, result_path)

        # Save s2orc object
        s2orc_path = os.path.join(self.config.output_dir, "s2orc", f"s2orc_{corpus_id}.json")
        DatasetManager._save_json(s2orc_object, s2orc_path)

        print(f"Saved files for corpus ID {corpus_id}")

    def process_n_samples(self, samples: List[Dict]) -> List[Dict]:
        """
        Process multiple pes2o samples

        Args:
            samples: List of pes2o samples

        Returns:
            List of processed results
        """
        results = []
        for sample in tqdm(samples, desc="Processing samples"):
            result = self.process_sample(sample)
            if result:
                results.append(result)

        # Save batch results if requested
        if self.config.save_files and self.config.output_dir:
            batch_path = os.path.join(self.config.output_dir, "batch_results.json")
            DatasetManager._save_json(results, batch_path)
            print(f"Saved batch results to {batch_path}")

        return results


def main():
    config = CitationLinkingConfig(
        data_path="/sciphi-project/data/s2_data/s2orc",
        s2orc_hash_map_path="/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json",
        output_dir="/sciphi-prod/data-curation/tmp",
        save_files=True
    )

    linker = CitationLinker(config)

    df = pd.read_excel('/sciphi-prod/data-curation/tmp/AI-related-papers.xlsx', sheet_name='FinalPapers')
    ai_paper_corpus_ids = df['id'].tolist()
    ai_papers_idx = df['idx'].tolist()

    # 34929807 34261414 32255008
    # for idx in ai_papers_idx:
    #     print('==' * 10)
    #     target = linker.load_by_dataset_index(idx)
    #     # target = linker.load_by_corpus_id("246772929")
    #     linker.process_sample(target, format="reasoning")

    linker.process_sample("219401765")

    # for corpus_id in ai_paper_corpus_ids:
    #     print('==' * 10)
    #     linker.process_sample(str(corpus_id))


if __name__ == "__main__":
    main()
    # analyze_section_separation()
