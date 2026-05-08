import json
from typing import Dict, List, Set, Tuple, Optional
import os
from pathlib import Path

from .models import Paper

class S2orcReader:
    @staticmethod
    def reorganize_filename(filename: str) -> Tuple[str, str]:
        # Extract x and y values
        stem = Path(filename).stem  # "file_x_y"
        _, x, y = stem.split("_")
        x = int(x)
        y = int(y)
        
        # Compute directory bucket
        bucket = y // 100
        remainder = y % 100
        
        # Build paths
        original_path = f"file_{x}_{bucket}/file_{x}_{y}.json"
        new_path      = f"file_{x}_{bucket}/file_{x}_{remainder}.json"
        
        return original_path, new_path

    @staticmethod
    def read_file_data(loc:str, is_dgx: bool = False) -> Dict:
        if is_dgx:
            last_dir = os.path.split(loc)[0].split('/')[-1]
            file_location = os.path.join("/lustre/fs0/scratch/jmooney/sciphi-data/s2orc/", last_dir)
        else:
            file_location = os.path.join("/space2", os.path.split(loc)[0][1:])
        possible_locations = S2orcReader.reorganize_filename(os.path.split(loc)[1])

        file_location1 = os.path.join(file_location, possible_locations[0])
        file_location2 = os.path.join(file_location, possible_locations[1])

        if os.path.exists(file_location1):
            final_path = file_location1
        elif os.path.exists(file_location2):
            final_path = file_location2
        else:
            raise FileNotFoundError(f"Neither {file_location1} nor {file_location2} exist.")
        
        data = json.load(open(final_path, "r"))
        
        return data

class PaperLoader:
    def __init__(self, paper_id: str, s2orc_to_filename: Dict[str, str], cited_by_map: Dict[str, str], is_dgx : bool = False) -> None:
        self.original_loc = s2orc_to_filename.get(paper_id, None)
        if self.original_loc is None:
            self.paper = None
            return
        self.data = S2orcReader.read_file_data(self.original_loc, is_dgx)
        self.paper_id = paper_id
        self.cited_by_map = cited_by_map

        text = self.get_inline_citation_text()
        self.section_headers = self.get_section_headers()
        self.paragraphs = self.get_paragraphs()
        title, _, _ = self.get_title()
        abstract = self.get_abstract()
        authors = self.get_authors()
        citation_count = self.get_citation_count()
        forward_citations = self.get_cited_papers()
        backward_citations = self.get_citing_papers()
        
        paper = Paper(
            paper_id=paper_id,
            title=title,
            abstract=abstract,
            authors=authors,
            text=text,
            citation_count=citation_count,
            forward_citations=forward_citations,
            backward_citations=backward_citations,
            year=None,
            venue=None
        )
        self.paper = paper
    
    
    def get_updated_index_location(self, original_idx: int) -> int:
        updated_idx = original_idx
        for start, end, offset in self.indexing_offsets:
            if end == -1:
                if original_idx >= start:
                    updated_idx += offset
            else:
                if original_idx >= start and original_idx < end:
                    updated_idx += offset
        return updated_idx
    

    def get_title(self) -> Tuple[str, int, int]:
        title_array = self.data.get('content', {}).get('annotations', {}).get('title', [])
        if isinstance(title_array, str):
            title_array = json.loads(title_array)
        if title_array and len(title_array) > 0:
            start_idx = title_array[0].get('start', 0)
            end_idx = title_array[0].get('end', 0)
            start_idx = self.get_updated_index_location(start_idx)
            end_idx = self.get_updated_index_location(end_idx)
            return self.data.get('content', {}).get('text', '')[start_idx:end_idx], start_idx, end_idx
        else:
            return "", -1, -1
        
    def get_authors(self) -> List[str]:
        authors = []
        author_array = self.data.get('content', {}).get('annotations', {}).get('author', [])
        if isinstance(author_array, str):
            author_array = json.loads(author_array)
        if author_array is None:
            return authors
        for author in author_array:
            start_idx = author.get('start', 0)
            end_idx = author.get('end', 0)
            start_idx = self.get_updated_index_location(start_idx)
            end_idx = self.get_updated_index_location(end_idx)
            author_name = self.data.get('content', {}).get('text', '')[start_idx:end_idx]
            authors.append(author_name)
        return authors

    def get_citation_count(self) -> int:
        cited_by_list = self.cited_by_map.get(self.paper_id, [])
        return len(cited_by_list)

    def get_citing_papers(self) -> List[str]:
        cited_by_list = self.cited_by_map.get(self.paper_id, [])
        return cited_by_list

    #  TODO: Add bibliography stripping to remove all of the bibliography section from the text
    def get_inline_citation_text(self, strip_bibliography : bool = False) -> str:
        text = self.data.get('content', {}).get('text', '')
        cited_papers = self.data.get('content', {}).get('annotations', {}).get('bibentry', {})
        if isinstance(cited_papers, str):
            cited_papers = json.loads(cited_papers)
        inline_citations = self.data.get('content', {}).get('annotations', {}).get('bibref', {})
        if isinstance(inline_citations, str):
            inline_citations = json.loads(inline_citations)
        text_updates = []
        if cited_papers is None or inline_citations is None:
            self.indexing_offsets = [(0, -1, 0)]
            return text
        for paper in cited_papers:
            matched_paper_id = paper.get('attributes', {}).get("matched_paper_id", None)
            b_id = paper.get('attributes', {}).get("id", None)
            if matched_paper_id is not None and b_id is not None:
                for inline_citation in inline_citations:
                    if inline_citation.get('attributes', {}).get('ref_id', None) == b_id:
                        start_idx = inline_citation.get('start', 0)
                        end_idx = inline_citation.get('end', 0)
                        text_updates.append((start_idx, end_idx, str(matched_paper_id)))
        
        # Sort updates in reverse order to not mess up indices
        result = []
        last = len(text)

        # Sort in reverse so indices remain valid
        for start, end, paper_id in sorted(text_updates, key=lambda x: x[0], reverse=True):
            cite_string = f"[{paper_id}]"

            result.append(text[end:last])
            result.append(cite_string)
            last = start

        # Remaining leftmost text chunk
        result.append(text[:last])

        # Join everything back together in the correct order
        text = "".join(reversed(result))
        
        # Object to enable lookups for adjusting indices given inplace text changes
        indexing_offsets = []

        # Build forward update list
        forward_updates = sorted(text_updates, key=lambda x: x[0])

        indexing_offsets = []
        cumulative_shift = 0
        last = 0

        # Walk forward to build shift mapping
        for start, end, paper_id in forward_updates:
            # Add segment between previous and current start
            indexing_offsets.append(
                (last, start, cumulative_shift)
            )

            # Update cumulative shift based on this replacement
            delta = len(f"[{paper_id}]") - (end - start)
            cumulative_shift += delta
            last = end

        # Final boundary: everything after the last replacement
        indexing_offsets.append((last, -1, cumulative_shift))

        self.indexing_offsets = indexing_offsets
        
        return text

    def get_cited_papers(self) -> Set[str]:
        cited_papers = self.data.get('content', {}).get('annotations', {}).get('bibentry', {})
        if isinstance(cited_papers, str):
            cited_papers = json.loads(cited_papers)
        paper_ids = set()
        if cited_papers is None:
            return paper_ids
        for item in cited_papers:
            matched_paper_id = item.get('attributes', {}).get("matched_paper_id", None)
            if matched_paper_id is not None:
                paper_ids.add(str(matched_paper_id))
        return paper_ids

    def get_section_headers(self) -> Dict[str, str]:
        section_headers = []
        section_array = self.data.get('content', {}).get('annotations', {}).get('sectionheader', [])
        if isinstance(section_array, str):
            section_array = json.loads(section_array)
        text = self.data.get('content', {}).get('text', '')
        title, t_start, t_end = self.get_title()
        if t_start != -1:
            section_headers.append((title, t_start, t_end))
        if section_array is None:
            return section_headers
        for section in section_array:
            text = self.data.get('content', {}).get('text', '')
            start_idx = section.get('start', 0)
            end_idx = section.get('end', 0)
            start_idx = self.get_updated_index_location(start_idx)
            end_idx = self.get_updated_index_location(end_idx)
            cur_section_header = text[start_idx:end_idx]
            section_headers.append((cur_section_header, start_idx, end_idx))
        return section_headers

    def get_paragraphs(self) -> List[Tuple[str, int, int]]:
        paragraphs = []
        paragraph_array = self.data.get('content', {}).get('annotations', {}).get('paragraph', [])
        if isinstance(paragraph_array, str):
            paragraph_array = json.loads(paragraph_array)
        if paragraph_array is None:
            return paragraphs
        text = self.data.get('content', {}).get('text', '')
        for paragraph in paragraph_array:
            start_idx = paragraph.get('start', 0)
            end_idx = paragraph.get('end', 0)
            start_idx = self.get_updated_index_location(start_idx)
            end_idx = self.get_updated_index_location(end_idx)
            cur_paragraph = text[start_idx:end_idx]
            paragraphs.append((cur_paragraph, start_idx, end_idx))
        return paragraphs

    # Define all possible ways that papers might denote the start of an introduction section
    def get_introduction_patterns(self) -> List[str]:
        return [
            "introduction",
            "overview",
            "outline",
        ]

    # Define all possible ways that papers might denote the start of the related work section
    def get_related_work_patterns(self) -> List[str]:
        return [
            "related",
            "prior",
            "background",
            "review",
        ]


    def get_abstract(self) -> Optional[str]:
        abstract_array = self.data.get('content', {}).get('annotations', {}).get('abstract', [])
        if isinstance(abstract_array, str):
            abstract_array = json.loads(abstract_array)
        text = self.data.get('content', {}).get('text', '')
        if abstract_array and len(abstract_array) > 0:
            start_idx = abstract_array[0].get('start', 0)
            end_idx = abstract_array[0].get('end', 0)
            start_idx = self.get_updated_index_location(start_idx)
            end_idx = self.get_updated_index_location(end_idx)
            return text[start_idx:end_idx]
        else: 
            # Make an educated guess based on section headers and paragraphs
            # if the first section header is "Introduction", and there are paragraphs before it, the previous paragraph is likely the abstract
            # Match to the possible introduction text patters in get_introduction_regex()
            if len(self.section_headers) > 0 and len(self.paragraphs) > 0:
                introduction_strings = self.get_introduction_patterns()
                for s_idx in [0, 1, 2, 3]:  # Check the first few section headers
                    if s_idx >= len(self.section_headers):
                        break
                    header_string, s_start, _ = self.section_headers[s_idx]
                    for intro_str in introduction_strings: 
                        if intro_str in header_string.lower():
                            # Select the paragraph right before this section
                            previous_section_idx = s_idx - 1
                            if previous_section_idx < 0:
                                para, p_start, p_end = self.paragraphs[0]
                                if p_end <= s_start:
                                    return para
                                return None
                            _, _, prev_s_end = self.section_headers[previous_section_idx]
                            for para, p_start, p_end in self.paragraphs:
                                if p_start >= prev_s_end and p_end <= s_start:
                                    return para
            # If this fails, then return the content between the end of the first section header and the start of the second section header
            if len(self.section_headers) >= 2:
                _, _, first_end = self.section_headers[0]
                _, second_start, _ = self.section_headers[1]
                first_end = self.get_updated_index_location(first_end)
                second_start = self.get_updated_index_location(second_start)
                return self.data.get('content', {}).get('text', '')[first_end:second_start]
            return None


    # TODO: Update logic to handle the section_header.attributes.n field if it exists
    def get_introduction(self) -> Optional[str]:
        introduction = self.data.get('content', {}).get('annotations', {}).get('introduction', [])
        if isinstance(introduction, str):
            introduction = json.loads(introduction)
        if introduction and len(introduction) > 0:
            start_idx = introduction[0].get('start', 0)
            end_idx = introduction[0].get('end', 0)
            start_idx = self.get_updated_index_location(start_idx)
            end_idx = self.get_updated_index_location(end_idx)
            return self.data.get('content', {}).get('text', '')[start_idx:end_idx]
        introduction_strings = self.get_introduction_patterns()
        for s_idx, (section, s_start, s_end) in enumerate(self.section_headers):
            for intro_str in introduction_strings:
                if intro_str in section.lower():
                    # Find all paragraphs that fall within this section
                    intro_paragraphs = []
                    for para, p_start, p_end in self.paragraphs:
                        if p_start >= s_start:
                            if s_idx + 1 < len(self.section_headers):
                                next_section_start = self.section_headers[s_idx + 1][1]
                                if p_end <= next_section_start:
                                    intro_paragraphs.append(para)
                    if intro_paragraphs and len(intro_paragraphs) > 0:
                        return "\n\n".join(intro_paragraphs)
        return None

    def get_related_work(self) -> Optional[str]:
        related_works = self.data.get('content', {}).get('annotations', {}).get('related_works', [])
        if isinstance(related_works, str):
            related_works = json.loads(related_works)
        if related_works and len(related_works) > 0:
            start_idx = related_works[0].get('start', 0)
            end_idx = related_works[0].get('end', 0)
            start_idx = self.get_updated_index_location(start_idx)
            end_idx = self.get_updated_index_location(end_idx)
            return self.data.get('content', {}).get('text', '')[start_idx:end_idx]
        related_work_strings = self.get_related_work_patterns()
        for s_idx, (section, s_start, s_end) in enumerate(self.section_headers):
            for related_str in related_work_strings:
                if related_str in section.lower():
                    # Find all paragraphs that fall within this section
                    related_paragraphs = []
                    for para, p_start, p_end in self.paragraphs:
                        if p_start >= s_start:
                            if s_idx + 1 < len(self.section_headers):
                                next_section_start = self.section_headers[s_idx + 1][1]
                                if p_end <= next_section_start:
                                    related_paragraphs.append(para)
                    if related_paragraphs and len(related_paragraphs) > 0:
                        return "\n\n".join(related_paragraphs)
        return None
    


if __name__ == "__main__":
    def _load_paper_hash_table(hash_path: str = "/space2/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json") -> Dict[int, str]:
        with open(hash_path, "r") as handle:
            hash_table: Dict[int, str] = json.load(handle)
            
        if not hash_table:
            raise ValueError(f"Loaded empty hash table from {hash_path}")
        
        return hash_table
    
    print("Loading hash table...")
    hash_table = _load_paper_hash_table()
    print("Loading cited by map...")
    with open("/space2/sciphi-project/data/dataset/hash_tables/cited_by_map.json", "r") as handle:
        cited_by_map: Dict[str, List[str]] = json.load(handle)
    print("Loading papers...")
    for paper_id in ['368182', '3618568', '8764466', '3648736', '1114678']:
        print('\n\n\n\n\n\n\n\n\n\n\n\n\n')
        loaded_paper = PaperLoader(paper_id, hash_table, cited_by_map)
        paper = loaded_paper.paper
        print(f"Paper ID: {paper.paper_id}")
        print(f"\n\n\n\nTitle: {paper.title}")
        print(f"\n\n\n\nAbstract: {paper.abstract}")
        print(f"\n\n\n\nAuthors: {paper.authors}")
        print(f"\n\n\n\nText: {paper.text[:2500]}")