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
    pes2o_hash_map_path: str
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
        self._titles = None

    @property
    def titles(self) -> List[str]:
        if self._titles:
            return self._titles

        titles = []
        raw = self.s2orc_object.get('content', {}).get('annotations', {}).get('title')
        if raw is None:
            print("No titles found in s2orc object")
            self._titles = titles
            return self._titles
        parsed_titles = json.loads(raw)

        for t in parsed_titles:
            start_idx = int(t.get('start'))
            end_idx = int(t.get('end'))
            title_text = self.s2orc_text[start_idx:end_idx]
            if title_text not in titles:
                titles.append(title_text)

        if self._titles is None:
            self._titles = titles
        return self._titles

    @property
    def section_headers(self) -> List[str]:
        if self._titles is None:
            self._titles = self.titles
        raw = self.s2orc_object.get('content', {}).get('annotations', {}).get('sectionheader')
        parsed_section_headers = json.loads(raw)

        section_headers = []  # First section header is always title
        if self._titles == []:
            section_headers.append("")
        else:
            section_headers.append(self._titles[0].strip())
        
        for h in parsed_section_headers:
            start_idx = int(h['start'])
            end_idx = int(h['end'])
            header_text = self.s2orc_text[start_idx:end_idx].lower().strip()
            section_headers.append(header_text)

        return section_headers

    @property
    def paragraphs(self) -> List[str]:
        if self._titles is None:
            self._titles = self.titles
        raw = self.s2orc_object.get('content', {}).get('annotations', {}).get('paragraph')
        parsed_paragraphs = json.loads(raw)

        paragraphs = []  # First paragraph is always title
        if self._titles == []:
            paragraphs.append("")
        else:
            paragraphs.append(self._titles[0].strip())
        
        for p in parsed_paragraphs:
            start_idx = int(p['start'])
            end_idx = int(p['end'])
            paragraph_text = self.s2orc_text[start_idx:end_idx].strip()
            paragraphs.append(paragraph_text)

        return paragraphs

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


class OutputFormatter:
    """Handles output formatting for citation linking results"""

    def __init__(self, text: str, citations: List[Dict], pes2o_object: Dict, s2orc_object: Dict):
        self.text = text
        self.citations = citations
        self.pes2o_object = pes2o_object
        self.s2orc_object = s2orc_object
        self.document_parser = DocumentParser(s2orc_object)

    def section_separation(self) -> Dict:
        paragraphs = self.document_parser.paragraphs
        section_headers = self.document_parser.section_headers
        print(f"Section headers found: {section_headers}")
        span = {}

        # Extract abstract section (assume it's between the title and next section header)
        pattern = re.compile(
            rf'{re.escape(section_headers[0])}(.*?)(?:{re.escape(section_headers[1])}|{re.escape(paragraphs[1])})',
            re.IGNORECASE | re.DOTALL
        )
        abstract_match = pattern.search(self.text)

        if not abstract_match:
            fallback_pattern = re.compile(
                rf'{re.escape(section_headers[0])}\n\n(.*?)(?=\n\n)',
                re.IGNORECASE | re.DOTALL
            )
            abstract_match = fallback_pattern.search(self.text)

        if abstract_match:
            pes2o_abstract = abstract_match.group(1).strip()
            span['abstract'] = (abstract_match.start(1), abstract_match.end(1))
            # print(f"Abstract section found: {pes2o_abstract}")
        else:
            print(f"Regex Mismatch: Could not extract abstract between 'title' and '{section_headers[1]}'")
            pes2o_abstract = None
            span['abstract'] = None

        pes2o_intro = None
        pes2o_related_work = None
        span['introduction'] = None
        span['related_work'] = None
        for i in range(len(section_headers) - 2):
            if section_headers[i] == 'introduction':
                next_section = section_headers[i+1]
                next_paragraph = paragraphs[i+1]
                pattern = re.compile(
                    rf'{re.escape("introduction")}(.*?)(?:{re.escape(next_section)}|{re.escape(next_paragraph)})',
                    re.IGNORECASE | re.DOTALL
                )
                intro_match = pattern.search(self.text)
                if intro_match:
                    pes2o_intro = intro_match.group(1).strip()
                    span['introduction'] = (intro_match.start(1), intro_match.end(1))
                    # print(f"Introduction section found: {pes2o_intro}")
                else:
                    print(f"Regex Mismatch: Could not extract introduction between 'introduction' and '{next_section}'")

            if section_headers[i] == 'related work':
                next_section = section_headers[i+1]
                next_paragraph = paragraphs[i+1]
                pattern = re.compile(
                    rf'{re.escape("related work")}(.*?)(?:{re.escape(next_section)}|{re.escape(next_paragraph)})',
                    re.IGNORECASE | re.DOTALL
                )
                related_work_match = pattern.search(self.text)
                if related_work_match:
                    pes2o_related_work = related_work_match.group(1).strip()
                    span['related_work'] = (related_work_match.start(1), related_work_match.end(1))
                else:
                    print(f"Regex Mismatch: Could not extract content between 'related work' and '{next_section}'")

        return {'abstract': pes2o_abstract, 'introduction': pes2o_intro, 'related_work': pes2o_related_work, 'span': span}

    def standard_json(self) -> Dict:
        """
        Format output in standard JSON format

        Args:
            text: Processed text with citations replaced
            citations: List of citation blocks
            pes2o_object: Original pes2o object
            s2orc_object: Original s2orc object

        Returns:
            Formatted dictionary with corpus ID, processed text, citations, and metadata
        """
        count = 0
        for citation in self.citations:
            count += len(citation.get('citee', []))

        output = {
            'corpus_id': self.pes2o_object.get('id'),
            'processed_text': self.text,
            'citations': json.dumps(self.citations, separators=(',', ':')),
            'metadata': {
                'source': self.pes2o_object.get('source'),
                'citation_count': count
            }
        }
        return output

    def reasoning_json(self) -> Dict:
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
        separated_sections = self.section_separation()
        # print(f"Separated sections: {separated_sections}")

        corpus_id = self.pes2o_object.get('id')

        count = 0
        for citation in self.citations:
            count += len(citation.get('citee', []))

        output = {
            corpus_id: {
                '_corpus_id': corpus_id,
                'title': json.dumps(self.document_parser.titles, separators=(',', ':')),
                'authors': json.dumps(self.document_parser.author_names, separators=(',', ':')),
                'abstract': separated_sections['abstract'],
                'abstract_span': json.dumps(separated_sections['span'].get('abstract'), separators=(',', ':')),
                'introduction': separated_sections['introduction'],
                'introduction_span': json.dumps(separated_sections['span'].get('introduction'), separators=(',', ':')),
                'related_work': separated_sections['related_work'],
                'related_work_span': json.dumps(separated_sections['span'].get('related_work'), separators=(',', ':')),
                'text': self.text,
                'cites': json.dumps(self.citations, separators=(',', ':')),
                'citation_count': count,
            }
        }
        return output


class DatasetManager:
    """Manages dataset loading and hash map operations"""

    def __init__(self, config: CitationLinkingConfig):
        self.config = config
        self.pes2o_to_s2orc_hash_map = self._load_json(config.pes2o_hash_map_path)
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

    def get_corpus_id_from_index(self, index: int) -> Optional[str]:
        """Get corpus ID from dataset index"""
        return self.pes2o_to_s2orc_hash_map.get(str(index))

    def get_s2orc_filename(self, corpus_id: str) -> Optional[str]:
        """Get s2orc filename from corpus ID"""
        return self.s2orc_to_file_hash_map.get(corpus_id)


class CitationProcessor:
    """Handles citation processing and replacement"""

    @staticmethod
    def process_citations(pes2o_text: str, s2orc_object: Dict) -> List[Dict]:
        """
        Process citations from s2orc object and match them in pes2o text

        Args:
            pes2o_text: Text from pes2o dataset
            s2orc_object: s2orc object containing annotations

        Returns:
            List of merged citation blocks
        """
        s2orc_text = s2orc_object.get('content', {}).get('text', '')
        annotations = s2orc_object.get('content', {}).get('annotations', {})

        bibentry = annotations.get('bibentry', [])
        bibref = annotations.get('bibref', [])
        if bibentry is None or bibref is None:
            print("No bibentry or bibref found in s2orc")
            return []

        if isinstance(bibentry, str):
            bibentry = json.loads(bibentry)
        if isinstance(bibref, str):
            bibref = json.loads(bibref)

        # Create mapping from bid to corpus ID
        bid_to_corpusid = {
            b.get('attributes', {}).get('id'): b.get('attributes', {}).get('matched_paper_id')
            for b in bibentry
        }

        merged_citations = []
        current_block = None
        last_idx = 0

        for citation_ref in bibref:
            start_idx = int(citation_ref.get('start', 0))
            end_idx = int(citation_ref.get('end', 0))
            bid = citation_ref.get('attributes', {}).get('ref_id')

            if start_idx is None or end_idx is None or bid is None:
                continue

            target_citation = s2orc_text[start_idx:end_idx]
            corpusid = bid_to_corpusid.get(bid)

            # Find citation in pes2o text
            pattern = re.compile(re.escape(target_citation))
            citation_match = pattern.search(pes2o_text, pos=last_idx)

            if citation_match is None:
                print(f"Could not find citation: {target_citation} in pes2o text starting at index {last_idx}")
                continue

            pes2o_start = citation_match.start()
            pes2o_end = citation_match.end()
            last_idx = pes2o_end

            # Merge adjacent citations
            if current_block and pes2o_start == current_block['end']:
                current_block['end'] = pes2o_end
                current_block['citee'].append(corpusid)
            else:
                if current_block:
                    merged_citations.append(current_block)

                current_block = {
                    'start': pes2o_start,
                    'end': pes2o_end,
                    'citee': [corpusid]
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

        for block in merged_citations_sorted:
            start = block['start']
            end = block['end']
            corpus_str = '[' + ', '.join(f'{{{cid}}}' for cid in block['citee']) + ']'
            text = text[:start] + corpus_str + text[end:]

        return text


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

    def load_by_corpus_id(self, corpus_id: str) -> Optional[Dict]:
        """
        Load a pes2o sample by corpus ID

        Args:
            corpus_id: The corpus ID to search for

        Returns:
            Sample dictionary or None if not found
        """
        dataset = self.data_manager.dataset
        filtered = dataset.filter(
            lambda x: x['source'] == 's2orc/train' and x['id'] == corpus_id
        )

        if len(filtered) > 0:
            sample = dict(filtered[0])
            sample['corpus_id'] = corpus_id
            return sample
        else:
            print(f"No sample found with corpus ID {corpus_id}")
            return None

    def load_by_dataset_index(self, index: int) -> Optional[Dict]:
        """
        Load a pes2o sample by dataset index

        Args:
            index: Dataset index

        Returns:
            Sample dictionary or None if not found
        """
        sample = dict(self.data_manager.dataset[index])
        return sample

    def process_sample(self, pes2o_sample: Dict, format: str = "standard") -> Optional[Dict]:
        """
        Process a single pes2o sample with citation linking

        Args:
            pes2o_sample: pes2o sample dictionary
            format: Output format ("standard" or "reasoning")

        Returns:
            Processed result dictionary or None if processing failed
        """
        corpus_id = pes2o_sample.get('id')
        print(f"Processing corpus ID: {corpus_id}")

        # Load s2orc object
        s2orc_object = self.load_s2orc_object(corpus_id)
        if not s2orc_object:
            return None

        # Process citations
        pes2o_text = pes2o_sample['text']
        merged_citations = self.processor.process_citations(pes2o_text, s2orc_object)

        print(f"Found {len(merged_citations)} citation blocks")

        # Replace citations
        new_pes2o_text = self.processor.replace_citations(pes2o_text, merged_citations)

        output_formatter = OutputFormatter(
            text=new_pes2o_text,
            citations=merged_citations,
            pes2o_object=pes2o_sample,
            s2orc_object=s2orc_object
        )
        if format == "standard":
            result = output_formatter.standard_json()
        elif format == "reasoning":
            result = output_formatter.reasoning_json()
        else:
            raise ValueError(f"Unsupported output format: {format}")

        # Save individual files if requested
        if self.config.save_files and self.config.output_dir:
            self._save_processed_result(corpus_id, result, pes2o_sample, s2orc_object)

        return result

    def _save_processed_result(self, corpus_id: str, result: Dict, pes2o_sample: Dict, s2orc_object: Dict):
        """Save processed result and related files"""
        # Save processed result
        result_path = os.path.join(self.config.output_dir, "output", f"processed_{corpus_id}.json")
        DatasetManager._save_json(result, result_path)

        # Save original pes2o sample
        pes2o_path = os.path.join(self.config.output_dir, "pes2o", f"pes2o_{corpus_id}.json")
        DatasetManager._save_json(pes2o_sample, pes2o_path)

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
        pes2o_hash_map_path="/sciphi-project/data/dataset/hash_tables/pes2o_to_s2orc.json",
        s2orc_hash_map_path="/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json",
        output_dir="/sciphi-prod/data-curation/tmp",
        save_files=True
    )

    linker = CitationLinker(config)

    df = pd.read_excel('/sciphi-prod/data-curation/tmp/AI-related-papers.xlsx', sheet_name='FinalPapers')
    ai_papers_idx = df['idx'].tolist()

    # 34929807 34261414 32255008
    # for idx in ai_papers_idx:
    #     print('==' * 10)
    #     target = linker.load_by_dataset_index(idx)
    #     # target = linker.load_by_corpus_id("246772929")
    #     linker.process_sample(target, format="reasoning")

    target = linker.load_by_dataset_index(36262293)
    linker.process_sample(target, format="reasoning")


def analyze_section_separation():
    config = CitationLinkingConfig(
        data_path="/sciphi-project/data/s2_data/s2orc",
        pes2o_hash_map_path="/sciphi-project/data/dataset/hash_tables/pes2o_to_s2orc.json",
        s2orc_hash_map_path="/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json",
        output_dir="/sciphi-prod/data-curation/tmp",
        save_files=False
    )

    linker = CitationLinker(config)
    data_manager = DatasetManager(config)

    matched_indices = data_manager.matched_indices.copy()
    random.seed(42)
    random.shuffle(matched_indices)
    sampled_indices = matched_indices

    for idx in tqdm(sampled_indices, desc="Analyzing section separation"):
        pes2o_sample = linker.load_by_dataset_index(idx)
        linker.process_sample(pes2o_sample, format="reasoning")


if __name__ == "__main__":
    main()
    # analyze_section_separation()
