import os
import json
import re
import random
from typing import List, Dict, Tuple, Optional

from tqdm import tqdm
from datasets import load_dataset

from inline_citation_linking import CitationLinker, pes2oSampler


class CitationExtractor:
    def __init__(
        self, pes2o_dataset: dict, pes2o_hash_map_path: str, s2orc_hash_map_path: str
    ):
        """
        Initialize the CitationExtractor.

        Args:
            pes2o_dataset: Downloaded pes2o dataset from hf
            pes2o_hash_map_path: Path to pes2o to s2orc hash map
            s2orc_hash_map_path: Path to s2orc to file hash map
        """

        self.pes2o_to_s2orc_hash_map = self._load_json(pes2o_hash_map_path)
        self.s2orc_to_file_hash_map = self._load_json(s2orc_hash_map_path)
        self.pes2o_dataset = pes2o_dataset

    @staticmethod
    def _load_json(file_path: str) -> Dict:
        try:
            with open(file_path, "r") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error loading {file_path}: {e}")
            return {}

    @staticmethod
    def _save_json(data: any, file_path: str) -> None:
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Error saving to {file_path}: {e}")

    def load_file_objects(
        self, corpus_id: str, linker: CitationLinker, config: dict
    ) -> Tuple[Dict, Dict]:
        print(f"\nProcessing corpus ID: {corpus_id}")

        pes2o_path = os.path.join(config["pes2o_dir"], f"pes2o_sample_{corpus_id}.json")

        with open(pes2o_path, "r") as f:
            pes2o_object = json.load(f)

        # Load s2orc object
        filename = linker.s2orc_to_file_hash_map.get(corpus_id)
        if not filename:
            print(f"No filename found for corpus ID {corpus_id}")
            return

        s2orc_file_path = os.path.join(linker.data_path, filename)
        try:
            with open(s2orc_file_path, "r") as file:
                s2orc_object = json.load(file)

            if (
                not isinstance(s2orc_object, dict)
                or str(s2orc_object.get("corpusid")) != corpus_id
            ):
                print(f"Corpus ID mismatch in {filename}")
                return

            # Save s2orc object
            s2orc_output_path = os.path.join(
                config["s2orc_dir"], f"s2orc_{corpus_id}.json"
            )
            CitationLinker._save_json(s2orc_object, s2orc_output_path)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"Error processing {filename}: {e}")

        return pes2o_object, s2orc_object

    def process_citation(self, text: str) -> str:
        return re.sub(r"[()\[\],;]", "", text)

    # s2corpus ids corresponding to each of the cited papers for a given paper in peS2o,
    # and the other a list describing how each of these papers is used with the peS2o dataset.
    def extract_citations(
        self, peS2o_id: str, linker: CitationLinker, config: dict
    ) -> Tuple[List[str], List[int]]:
        peS2o_obj, s2orc_obj = self.load_file_objects(peS2o_id, linker, config)

        pes2o_text = peS2o_obj["text"]
        s2orc_text = s2orc_obj.get("content", {}).get("text", "")
        annotations = s2orc_obj.get("content", {}).get("annotations", {})

        bibentry = annotations.get("bibentry", [])
        bibref = annotations.get("bibref", [])

        if isinstance(bibentry, str):
            bibentry = json.loads(bibentry)
        if isinstance(bibref, str):
            bibref = json.loads(bibref)

        # Create mapping from bid to corpus ID
        bid_to_corpusid = {
            b.get("attributes", {})
            .get("id"): b.get("attributes", {})
            .get("matched_paper_id")
            for b in bibentry
        }

        # extract relevant author-title information from s2orc
        bid_titles = [
            (b.get("attributes", {}).get("id"), b.get("start"), b.get("end"))
            for b in bibentry
        ]
        for b in bid_titles:
            attribute_id = b[0]
            start_idx = int(b[1])
            end_idx = int(b[2])
            title = s2orc_text[start_idx:end_idx]
        #     print(f"{{Citation for id: {attribute_id}}}  {title}")

        print(bid_to_corpusid)

        citations = {}
        current_block = None
        last_idx = 0

        for citation_ref in bibref:
            start_idx = citation_ref.get("start")
            end_idx = citation_ref.get("end")
            bid = citation_ref.get("attributes", {}).get("ref_id")

            if start_idx is None or end_idx is None or bid is None:
                print(
                    f"Reference index or ID information is missing for {citation_ref}"
                )
                continue

            if isinstance(start_idx, str):
                start_idx = int(start_idx)
            if isinstance(end_idx, str):
                end_idx = int(end_idx)

            target_citation = self.process_citation(s2orc_text[start_idx:end_idx])
            corpusid = bid_to_corpusid.get(bid)

            # Find citation in pes2o text
            pattern = re.compile(re.escape(target_citation))
            citation_match = pattern.search(pes2o_text, pos=last_idx)

            if citation_match is None:
                print(f"Could not find citation: {target_citation} in pes2o text")
                continue

            cit = citation_match[0]
            # create entry first
            if cit not in citations:
                citations[cit] = bid_to_corpusid[bid]
            else:  # update corpusid in case first ref was null
                if bid_to_corpusid[bid]:
                    citations[cit] = bid_to_corpusid[bid]

            pes2o_start = citation_match.start()
            pes2o_end = citation_match.end()
            last_idx = pes2o_end  # unidirectional traversal of text

            print(
                f"Matched citation: {target_citation} at {pes2o_start}-{pes2o_end} for corpus ID {corpusid}"
            )

        paper_ref = [k for k in citations.keys()]
        paper_id = [v for v in citations.values()]

        return paper_ref, paper_id


def main():
    config = {
        "tmp_dir": "/sciphi-prod/data-curation/tmp",
        "pes2o_dir": "/sciphi-prod/data-curation/tmp/pes2o",
        "s2orc_dir": "/sciphi-prod/data-curation/tmp/s2orc",
        "output_dir": "/sciphi-prod/data-curation/tmp/output/citations/",
        "data_path": "/sciphi-project/data/s2_data/s2orc",
        "pes2o_hash_map_path": "/sciphi-project/data/dataset/hash_tables/pes2o_to_s2orc.json",
        "s2orc_hash_map_path": "/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json",
        "num_samples": 25,
    }

    # Create output directory
    os.makedirs(config["tmp_dir"], exist_ok=True)
    os.makedirs(config["pes2o_dir"], exist_ok=True)
    os.makedirs(config["s2orc_dir"], exist_ok=True)
    os.makedirs(config["output_dir"], exist_ok=True)

    dataset = load_dataset("allenai/peS2o", "v2", split="train")
    # dataset = dataset.filter(lambda x: x["source"] == "s2orc/train")

    linker = CitationLinker(
        config["data_path"],
        config["pes2o_hash_map_path"],
        config["s2orc_hash_map_path"],
    )

    # Get random samples
    indices_save_path = os.path.join(config["tmp_dir"], "pes2o_indices.json")
    samples, sample_indices = pes2oSampler.get_random_samples(
        config["num_samples"], indices_save_path, seed=42
    )

    for sample in samples:
        sample_output_path = os.path.join(
            config["pes2o_dir"], f"pes2o_sample_{sample['id']}.json"
        )
        CitationLinker._save_json(sample, sample_output_path)

    extractor = CitationExtractor(
        dataset, config["pes2o_hash_map_path"], config["s2orc_hash_map_path"]
    )

    corpus_ids = []
    for idx in sample_indices:
        corpus_id = linker.pes2o_to_s2orc_hash_map.get(str(idx))
        filename = linker.s2orc_to_file_hash_map.get(corpus_id)
        if corpus_id and filename:
            corpus_ids.append(corpus_id)
            print(f"Sample {idx} -> Corpus ID: {corpus_id}, Filename: {filename}")

    for corpus_id in corpus_ids:
        paper_ref, paper_id = extractor.extract_citations(corpus_id, linker, config)
        incomplete = True if (None in paper_id or not paper_id) else False
        result = {
            "corpus_id": corpus_id,
            "incomplete": incomplete,
            "paper_refs": paper_ref,
            "paper_ids": paper_id,
        }
        result_output_path = os.path.join(
            config["output_dir"], f"citations_{corpus_id}.json"
        )
        CitationExtractor._save_json(result, result_output_path)


if __name__ == "__main__":
    main()
