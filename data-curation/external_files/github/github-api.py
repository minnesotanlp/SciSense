

"""
Extract github link from peS2o paper
Query Github for repo
** Determine if the downloaded repo corresponds to the paper (this step will require more annotation - you can skip this step for now). **
Extract the full file structure of the repo.
Remove uneccessary files.
**Add link to this file somewhere in a hash table so that we can easily load it during pretraining (also not necessary for right now. We will return to this later).**
"""

# BUG: The logging script always logs info level messages to error.log, despite it shouldn't do so
import os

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
GH_W_URL_W_ZIPS = "dataset/simplified_github_with_zips.parquet"
REPO_SIZE_LIMIT = 10 * 1024**3  # 5 GB

if __name__ == '__main__':
    
    # 1. filter out github df "dataset/simplified_github_occurrences.parquet"
    if not os.path.exists(GH_OCCURANCES):
        # perform extraction
        print("Extracting github occurrences from peS2o paper...")
        df = extract_github_occurrences_df(out_parquet=GH_OCCURANCES)
    else: 
        print("Skipping extraction of github occurrences DF, file already exists.")
    
    # 2. extract the urls "dataset/simplified_github_with_urls.parquet"
    if not os.path.exists(SIMPL_GH_W_URL):
        # perform url extraction; 'github_urls' column
        # create simplified_github with "github.com" occurances, 
        df = simplify_df(
            gh_occurences_df=GH_OCCURANCES,
        )
        # then extract the urls
        df = extract_urls_from_github_df(
            df, output=SIMPL_GH_W_URL, column_name='github_urls'
        )
    else:
        print("Skipping extraction of github URLs, file already exists.")
        

    # 3. download the repos "dataset/simplified_github_with_zips.parquet"
    # 4. Extract file structure (with a width limit of MAX_FILES_PER_LEVEL) + 
    # Remove unnecessary files according to our FILTER_DICT, add hash table link
        ### download; `zip_paths` column
    print(f"Downloading and cleaning GitHub repos... at {GITHUB_REPOS} from {SIMPL_GH_W_URL}")
    df = download_and_clean_repos(
        df=None, 
        inp_df_parquet=SIMPL_GH_W_URL,
        out_df_parquet=GH_W_URL_W_ZIPS,
        zip_dir=GITHUB_REPOS, 
        size_limits=SIZE_LIMITS,
        max_files_per_level=MAX_FILES_PER_LEVEL, 
        max_bytes=REPO_SIZE_LIMIT
    )
        
    
