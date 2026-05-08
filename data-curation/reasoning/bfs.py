import json
import os
from typing import Dict, List, Set, Optional, Tuple, Any
from collections import deque, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import time

from tqdm import tqdm

import inline_citation_linking as icl
import s2orc_inline_citation_linking as s2icl


@dataclass
class CitationNode:
    """Represents a node in the citation tree"""
    corpus_id: str
    depth: int
    pdfurls: Optional[List[str]] = None
    pdfsha: Optional[str] = None
    children: List['CitationNode'] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert node to dictionary for serialization."""
        return {
            'corpus_id': self.corpus_id,
            'depth': self.depth,
            'pdfurls': self.pdfurls,
            'pdfsha': self.pdfsha,
            'children': [child.to_dict() for child in self.children],
            'metadata': self.metadata
        }


@dataclass
class TreeBuildingStats:
    """Statistics for tree building process"""
    total_nodes: int = 0
    nodes_by_depth: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    missing_papers: Set[str] = field(default_factory=set)
    processing_time: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0


class CitationDataLoader:
    """Handles loading citation data from various sources"""
    
    def __init__(self, 
                 processed_results_dir: str,
                 s2orc_data_path: str,
                 s2orc_hash_map_path: str,
                 enable_caching: bool = True):
        """
        Initialize data loader.
        
        Args:
            processed_results_dir: Directory containing processed citation results
            s2orc_data_path: Path to s2orc data directory
            s2orc_hash_map_path: Path to s2orc hash map
            enable_caching: Whether to cache loaded papers
        """
        self.processed_results_dir = processed_results_dir
        self.s2orc_data_path = s2orc_data_path
        self.s2orc_hash_map_path = s2orc_hash_map_path
        self.enable_caching = enable_caching

        self.s2orc_to_file_hash_map = self._load_json(s2orc_hash_map_path)

        # Cache for loaded papers
        self._paper_cache: Dict[str, Optional[Dict]] = {}
        self._citation_cache: Dict[str, List[str]] = {}
    
    @staticmethod
    def _load_json(file_path: str) -> Dict:
        """Load JSON file with error handling"""
        try:
            with open(file_path, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading {file_path}: {e}")
            return {}

    def load_input_by_file(self, file_path: str) -> Dict:
        """Load processed citation results from a file"""
        try:
            with open(file_path, 'r') as f:
                result = json.load(f)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return {}

        print(f"Loaded processed result from {file_path}")
        return result

    def load_input_by_directory(self) -> List[Dict]:
        """Load all processed citation results in a directory"""
        results = []
        processed_dir = Path(self.processed_results_dir)
        
        for file_path in processed_dir.glob("processed_*.json"):
            result = self.load_by_file(file_path)
            if result:
                results.append(result)

        print(f"Loaded {len(results)} processed results")
        return results
    
    def get_paper_citations(self, corpus_id: str) -> List[str]:
        """
        Get citations for a given corpus ID
        
        Args:
            corpus_id: The corpus ID to get citations for
            
        Returns:
            List of cited corpus IDs
        """
        if corpus_id in self._citation_cache:
            return self._citation_cache[corpus_id]
        
        paper = self.load_paper_by_corpus_id(corpus_id)
        citations = []
        
        if paper:
            annotations = paper.get('content', {}).get('annotations', {})
            bibentry = annotations.get('bibentry', [])

            if bibentry is not None:
                if isinstance(bibentry, str):
                    bibentry = json.loads(bibentry)

                for entry in bibentry:
                    matched_paper_id = entry.get('attributes', {}).get('matched_paper_id')
                    if matched_paper_id:
                        citations.append(str(matched_paper_id))

        self._citation_cache[corpus_id] = citations
        return citations
    
    def load_paper_by_corpus_id(self, corpus_id: str) -> Optional[Dict]:
        """
        Load paper metadata by corpus ID
        
        Args:
            corpus_id: The corpus ID to load
            
        Returns:
            Paper dictionary or None if not found
        """
        if self.enable_caching and corpus_id in self._paper_cache:
            return self._paper_cache[corpus_id]
        
        filename = self.s2orc_to_file_hash_map.get(corpus_id)
        if not filename:
            if self.enable_caching:
                self._paper_cache[corpus_id] = None
            print(f"Paper with corpus id {corpus_id} not found in s2orc.")
            return None
        
        file_path = os.path.join(self.s2orc_data_path, filename)
        try:
            with open(file_path, 'r') as f:
                paper = json.load(f)
            
            if self.enable_caching:
                self._paper_cache[corpus_id] = paper
            
            return paper
            
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading paper {corpus_id}: {e}")
            if self.enable_caching:
                self._paper_cache[corpus_id] = None
            return None
    
    def extract_paper_metadata(self, paper: Dict) -> Dict:
        """Extract relevant metadata from paper"""
        metadata = {}
        
        # Basic paper info
        metadata['pdfurls'] = paper.get('content', {}).get('source', {}).get('pdfurls')
        metadata['pdfsha'] = paper.get('content', {}).get('source', {}).get('pdfsha')
        
        return metadata


class CitationTreeBuilder:
    """Builds citation trees using breadth-first search"""
    
    def __init__(self, data_loader: CitationDataLoader, max_depth: int = 3):
        """
        Initialize tree builder.
        
        Args:
            data_loader: Data loader instance
            max_depth: Maximum depth for the tree
        """
        self.data_loader = data_loader
        self.max_depth = max_depth
        self.stats = TreeBuildingStats()
    
    def build_tree_from_processed_result(self, processed_result: Dict) -> CitationNode:
        """
        Build citation tree from a processed result
        
        Args:
            processed_result: Processed citation result dictionary
            
        Returns:
            Root node of the citation tree
        """
        root_corpus_id = list(processed_result.keys())[0]
        citations = json.loads(processed_result.get(root_corpus_id).get('cites'))

        cited_corpus_ids = []
        for citation_block in citations:
            cited_corpus_ids.extend(citation_block.get('citee'))
        
        # Remove duplicates and None values and convert to strings
        cited_corpus_ids = list(set(filter(None, cited_corpus_ids)))
        cited_corpus_ids = list(map(str, cited_corpus_ids))

        print(f"Building tree for {root_corpus_id} with {len(cited_corpus_ids)} initial citations")
        
        return self.build_tree_bfs(root_corpus_id, initial_citations=cited_corpus_ids)
    
    def build_tree_bfs(self, root_corpus_id: str, initial_citations: List[str] = None) -> CitationNode:
        """
        Build citation tree using breadth-first search.
        
        Args:
            root_corpus_id: Root corpus ID
            initial_citations: Pre-extracted citations for root (optional)
            
        Returns:
            Root node of the citation tree
        """
        start_time = time.time()
        
        # Create root node
        root_paper = self.data_loader.load_paper_by_corpus_id(root_corpus_id)
        root_metadata = self.data_loader.extract_paper_metadata(root_paper) if root_paper else {}
        
        root_node = CitationNode(
            corpus_id=root_corpus_id,
            depth=0,
            **root_metadata
        )
        
        # Initialize BFS
        print(f"{root_corpus_id}: {initial_citations}")
        queue = deque([(root_node, initial_citations or [])])
        visited = {root_corpus_id}
        nodes_by_corpus_id = {root_corpus_id: root_node}
        
        self.stats.total_nodes = 1
        self.stats.nodes_by_depth[0] = 1
        
        while queue:
            current_node, citations_to_process = queue.popleft()
            
            if current_node.depth >= self.max_depth:
                continue
            
            # If no pre-extracted citations, get them from the paper
            if not citations_to_process:
                citations_to_process = self.data_loader.get_paper_citations(current_node.corpus_id)
                print(f"{current_node.corpus_id}: {citations_to_process}")

            # Process each citation
            for cited_corpus_id in citations_to_process:
                if not cited_corpus_id or cited_corpus_id in visited:
                    continue

                # Load cited paper
                cited_paper = self.data_loader.load_paper_by_corpus_id(cited_corpus_id)

                if not cited_paper:
                    self.stats.missing_papers.add(cited_corpus_id)
                    continue

                # Create child node
                cited_metadata = self.data_loader.extract_paper_metadata(cited_paper)
                child_node = CitationNode(
                    corpus_id=cited_corpus_id,
                    depth=current_node.depth + 1,
                    **cited_metadata
                )
                
                # Add to tree
                current_node.children.append(child_node)
                nodes_by_corpus_id[cited_corpus_id] = child_node
                visited.add(cited_corpus_id)
                
                # Add to queue for next level
                if child_node.depth < self.max_depth:
                    queue.append((child_node, []))  # Will load citations in next iteration
                
                # Update stats
                self.stats.total_nodes += 1
                self.stats.nodes_by_depth[child_node.depth] += 1
        
        self.stats.processing_time = time.time() - start_time
        
        print(f"Tree building completed:")
        print(f"  Total nodes: {self.stats.total_nodes}")
        print(f"  Nodes by depth: {dict(self.stats.nodes_by_depth)}")
        print(f"  Missing papers: {len(self.stats.missing_papers)}")
        print(f"  Processing time: {self.stats.processing_time:.2f}s")
        
        return root_node
    
    def build_multiple_trees(self, processed_results: List[Dict]) -> List[CitationNode]:
        """
        Build citation trees for multiple processed results.
        
        Args:
            processed_results: List of processed citation results
            
        Returns:
            List of root nodes for citation trees
        """
        trees = []
        
        for result in tqdm(processed_results, desc="Building citation trees"):    
            tree = self.build_tree_from_processed_result(result)
            trees.append(tree)
        
        return trees


class TreeAnalyzer:
    """Analyzes and provides insights about citation trees."""
    
    @staticmethod
    def analyze_tree(root: CitationNode) -> Dict:
        """Analyze a single citation tree."""
        analysis = {
            'root_corpus_id': root.corpus_id,
            'total_nodes': 0,
            'max_depth': 0,
            'nodes_by_depth': defaultdict(int),
            'branching_factors': [],
            'leaf_nodes': 0,
            'avg_citations_per_node': 0,
            'most_cited_papers': [],
        }
        
        def traverse(node, stats):
            stats['total_nodes'] += 1
            stats['nodes_by_depth'][node.depth] += 1
            stats['max_depth'] = max(stats['max_depth'], node.depth)
            
            if not node.children:
                stats['leaf_nodes'] += 1
            else:
                stats['branching_factors'].append(len(node.children))
            
            for child in node.children:
                traverse(child, stats)
        
        traverse(root, analysis)
        
        if analysis['branching_factors']:
            analysis['avg_branching_factor'] = sum(analysis['branching_factors']) / len(analysis['branching_factors'])
        else:
            analysis['avg_branching_factor'] = 0
        
        return analysis
    
    @staticmethod
    def find_common_citations(trees: List[CitationNode]) -> Dict[str, int]:
        """Find papers that appear in multiple trees."""
        paper_counts = defaultdict(int)
        
        def collect_papers(node):
            paper_counts[node.corpus_id] += 1
            for child in node.children:
                collect_papers(child)
        
        for tree in trees:
            collect_papers(tree)
        
        return dict(sorted(paper_counts.items(), key=lambda x: x[1], reverse=True))


class TreePersistence:
    """Handles saving and loading citation trees."""

    @staticmethod
    def extract_all_citations(root: CitationNode) -> List[str]:
        citations = []

        def traverse(node: CitationNode):
            for child in node.children:
                citations.append(child.corpus_id)
                traverse(child)

        traverse(root)
        return citations
    
    @staticmethod
    def save_tree(tree: CitationNode, output_dir: str):
        """Save citation tree to JSON file."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        output_path = os.path.join(output_dir, f"citation_tree_{tree.corpus_id}.json")

        tree_data = {
            'tree': tree.to_dict(),
            'metadata': {
                'created_at': time.time(),
                'root_corpus_id': tree.corpus_id,
                'total_nodes': TreePersistence._count_nodes(tree)
            }
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(tree_data, f, indent=2)
    
    @staticmethod
    def save_multiple_trees(trees: List[CitationNode], output_dir: str):
        """Save multiple trees to separate files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for tree in trees:
            filename = f"citation_tree_{tree.corpus_id}.json"
            tree_path = output_path / filename
            TreePersistence.save_tree(tree, str(tree_path))
        
        # Save summary
        summary = {
            'total_trees': len(trees),
            'trees': [
                {
                    'corpus_id': tree.corpus_id,
                    'filename': f"citation_tree_{tree.corpus_id}.json",
                    'total_nodes': TreePersistence._count_nodes(tree)
                }
                for tree in trees
            ]
        }
        
        with open(output_path / "trees_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
    
    @staticmethod
    def _count_nodes(node: CitationNode) -> int:
        """Count total nodes in tree."""
        count = 1
        for child in node.children:
            count += TreePersistence._count_nodes(child)
        return count


def main():
    # Configuration
    config = {
        'processed_results_dir': "/sciphi-prod/data-curation/tmp/ai_papers/input",
        's2orc_data_path': "/sciphi-project/data/s2_data/s2orc",
        's2orc_hash_map_path': "/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json",
        'output_dir': "/sciphi-prod/data-curation/tmp/citation_trees",
        'max_depth': 2
    }
    
    # Initialize components
    data_loader = CitationDataLoader(
        processed_results_dir=config['processed_results_dir'],
        s2orc_data_path=config['s2orc_data_path'],
        s2orc_hash_map_path=config['s2orc_hash_map_path'],
        enable_caching=True
    )
    
    tree_builder = CitationTreeBuilder(data_loader, max_depth=config['max_depth'])
    
    # Load processed results
    processed_result_path = '/sciphi-prod/data-curation/tmp/reasoning/processed_219401765.json'
    processed_result = data_loader.load_input_by_file(processed_result_path)

    tree = tree_builder.build_tree_from_processed_result(processed_result)
    citations = TreePersistence.extract_all_citations(tree)
    print(f"Extracted {len(citations)} citations from the tree")
    
    # Save trees
    TreePersistence.save_tree(tree, config['output_dir'])
    print(f"Tree saved to {config['output_dir']}")

    config = s2icl.CitationLinkingConfig(
        data_path="/sciphi-project/data/s2_data/s2orc",
        s2orc_hash_map_path="/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json",
        output_dir="/sciphi-prod/data-curation/tmp",
        save_files=True
    )

    linker = s2icl.CitationLinker(config)
    for corpus_id in citations:
        print('==' * 10)
        linker.process_sample(str(corpus_id))
    

    # print(f"Building citation trees for {len(processed_results)} papers...")
    # trees = tree_builder.build_multiple_trees(processed_results)
    
    # Analyze trees
    # print("\nAnalyzing citation trees...")
    # analyzer = TreeAnalyzer()
    
    # for i, tree in enumerate(trees[:3]):  # Analyze first 3 trees
    #     analysis = analyzer.analyze_tree(tree)
    #     print(f"\nTree {i+1} Analysis:")
    #     print(f"  Root: {analysis['root_corpus_id']}")
    #     print(f"  Total nodes: {analysis['total_nodes']}")
    #     print(f"  Max depth: {analysis['max_depth']}")
    #     print(f"  Nodes by depth: {dict(analysis['nodes_by_depth'])}")
    #     print(f"  Avg branching factor: {analysis['avg_branching_factor']:.2f}")
    
    # # Find common citations
    # common_citations = analyzer.find_common_citations(trees)
    # print(f"\nMost common papers across trees:")
    # for corpus_id, count in list(common_citations.items())[:5]:
    #     if count > 1:
    #         print(f"  {corpus_id}: appears in {count} trees")
    
    # Save trees
    # print(f"\nSaving {len(trees)} citation trees...")
    # TreePersistence.save_multiple_trees(trees, config['output_dir'])
    # print(f"Trees saved to {config['output_dir']}")


if __name__ == "__main__":
    main()
    