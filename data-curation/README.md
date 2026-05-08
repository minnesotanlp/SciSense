## Purpose and Data Preparation Flow

The main purpose of this directory is to prepare Semantic Scholar (S2) data for use by the rest of `sciphi-prod`. The most important dataset for the current code is S2ORC: it provides full-paper text, structured annotations, citation references, bibliography entries, PDF source metadata, and S2 corpus IDs. Downstream citation-linking and reasoning scripts rely on S2ORC records being available as local JSON files that can be loaded directly by corpus ID.

The preparation flow has three central outputs:

1. Downloaded S2 release files under `/sciphi-project/data/s2_data`.
2. Extracted per-paper S2ORC JSON files under `/sciphi-project/data/s2_data/s2orc`.
3. Hash tables under `/sciphi-project/data/dataset/hash_tables` that map between peS2o indices, S2 corpus IDs, local S2ORC files, and PDF SHA values.

### Runtime and Data Locations

This code is intended to run inside the project container, where the repository is available at `/sciphi-prod` and shared project data is available at `/sciphi-project/data`. The important data directories are:

1. `/sciphi-project/data/s2_data`: downloaded S2 release data, including `s2orc`, `authors`, `papers`, and `citations`.
2. `/sciphi-project/data/dataset/hash_tables`: lookup tables created by the preparation scripts.
3. `/sciphi-project/data/hf`: shared Hugging Face datasets and model data, including the `allenai/peS2o` dataset used to create the peS2o-to-S2ORC mapping.

Use these shared data locations when running the preparation scripts or downstream citation-linking code. The rest of `sciphi-prod` expects these paths and hash tables to exist.

### Downloading S2ORC from Semantic Scholar

`download_s2_data.py` downloads files from the Semantic Scholar Datasets API. It accepts a dataset name and calls the latest-release endpoint for that dataset:

```
https://api.semanticscholar.org/datasets/v1/release/latest/dataset/{dataset_name}
```

For the main S2ORC preparation path, run it with `s2orc`:

```
export S2_KEY=...
python download_s2_data.py --dataset_name s2orc
```

The script reads the API key from the `S2_KEY` environment variable, requests the latest file list for the requested dataset, and downloads each file URL returned by S2. By default, files are stored under:

```
/sciphi-project/data/s2_data/{dataset_name}
```

For S2ORC, this becomes:

```
/sciphi-project/data/s2_data/s2orc
```

Each downloaded S2 file is first written as `file_{idx}.gz`, decompressed into `file_{idx}.json`, and then the temporary `.gz` file is removed. The resulting `.json` files are JSONL shards: each line is one S2ORC paper record, not a single JSON array.

The same downloader can also retrieve other S2 datasets, such as `authors`, `papers`, and `citations`, into their own subdirectories. Those datasets are useful for adjacent work, but the main preparation path in this directory centers on `s2orc`.

### Extracting S2ORC into Per-Paper Files

`split_s2.py` converts the downloaded S2ORC JSONL shards into individually addressable paper files. It reads from:

```
/sciphi-project/data/s2_data/s2orc
```

For each downloaded shard, such as `file_0.json`, it creates a subdirectory named after the shard basename:

```
/sciphi-project/data/s2_data/s2orc/file_0
```

It then reads the shard line by line. Each valid JSON line is written as a separate file named with the shard basename and line index:

```
/sciphi-project/data/s2_data/s2orc/file_0/file_0_0.json
/sciphi-project/data/s2_data/s2orc/file_0/file_0_1.json
...
```

After a shard is split, `split_s2.py` deletes the original shard file. This keeps the local S2ORC directory organized around per-paper records rather than very large JSONL files.

While splitting, the script also extracts two fields that are required by later processing:

1. `corpusid`: the S2 corpus ID for the paper.
2. `content.source.pdfsha`: the PDF SHA value when present in the S2ORC source metadata.

These values are used to build the S2ORC hash tables.

### Hash Tables

The hash tables in `/sciphi-project/data/dataset/hash_tables` are the shared lookup layer used by downstream code. They should be treated as the canonical way to move between peS2o examples, S2 corpus IDs, local files, and PDF source identifiers.

`pes20_to_s2orc.py` creates:

```
/sciphi-project/data/dataset/hash_tables/pes2o_to_s2orc.json
```

This maps a peS2o dataset row index to the corresponding S2 corpus ID. The script loads `allenai/peS2o` from Hugging Face, scans the `train` split, and keeps examples whose `source` starts with `s2orc`. The output lets downstream code start from a peS2o index and find the matching S2ORC corpus ID.

`split_s2.py` creates or updates:

```
/sciphi-project/data/dataset/hash_tables/s2orc_to_file.json
/sciphi-project/data/dataset/hash_tables/s2orc_to_sha.json
```

`s2orc_to_file.json` maps each S2 corpus ID to the extracted local S2ORC JSON file that contains that paper. Citation-linking and reasoning scripts use this file to load a paper by corpus ID without scanning all S2ORC shards.

`s2orc_to_sha.json` maps each S2 corpus ID to the paper's `content.source.pdfsha` value. This is useful when downstream work needs to connect an S2ORC paper record back to source PDF metadata.

The expected preparation sequence is:

```
export S2_KEY=...
python download_s2_data.py --dataset_name s2orc
python split_s2.py
python pes20_to_s2orc.py
```

The S2ORC download and split steps must be completed before scripts such as `inline_citation_linking.py`, `extract_citation_list.py`, `reasoning/s2orc_inline_citation_linking.py`, or `reasoning/bfs.py` can reliably load papers by corpus ID.

### Downstream Use

The rest of the code in this directory consumes the prepared S2ORC data rather than creating the core S2ORC store. `inline_citation_linking.py` and `extract_citation_list.py` use peS2o text, S2ORC annotations, and the hash tables to align citation mentions with S2 corpus IDs. The scripts under `reasoning/` use the extracted S2ORC records and citation metadata to create processed reasoning examples and traverse citation links. The `external_files/` directory contains adjacent preparation and analysis work, including GitHub artifact handling and URL/domain analysis over S2ORC text.
