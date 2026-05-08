

### Scripts
- github-api.py: python code for filtering -> parsing -> downloading -> cleaning github repos associated with papers. 
- github-api.ipynb: walk through of pipeline with explanation

### Dataset
simplified_github_occurrences.parquet: filtered, parsed github urls: `github_urls` column
simplified_github_with_zips.parquet: pes2o_index, paperid, text, github_urls and downloaded zip path `github_urls` column and `zip_paths`. 
