import pandas as pd

from helpers.extract_github_df import simplify_df, extract_github_occurrences_df
from helpers.extract_urls import extract_urls_from_github_df
from helpers.config import ALLOWED_EXTS
from helpers.download_clean_repo import download_and_clean_repos

# Create filter DICT



SIZE_LIMITS = ALLOWED_EXTS 
GITHUB_REPOS = "/sciphi-project/data/dataset/github_zip"
MAX_FILES_PER_LEVEL = 100
GH_OCCURANCES = "dataset/github_occurrences.parquet"
SIMPL_GH_W_URL = "dataset/simplified_github_occurrences.parquet"
GH_W_URL_W_ZIPS = "dataset/temp/simplified_github_with_zips.parquet"
REPO_SIZE_LIMIT = 10 * 1024**3  # 5 GB

df = pd.read_parquet("./helpers/sample_df.parquet")
download_and_clean_repos(
        df=df, 
        # inp_df_parquet=SIMPL_GH_W_URL,
        out_df_parquet=GH_W_URL_W_ZIPS,
        zip_dir=GITHUB_REPOS, 
        size_limits=SIZE_LIMITS,
        max_files_per_level=MAX_FILES_PER_LEVEL, 
        max_bytes=REPO_SIZE_LIMIT
)
