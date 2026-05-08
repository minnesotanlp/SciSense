import os
import re
import time
import logging
import requests
import pandas as pd
from github import Github
from dotenv import load_dotenv
from contextlib import contextmanager

# ─── Load environment ────────────────────────────────────────────────────────
load_dotenv()



# ─── GitHub client ──────────────────────────────────────────────────────────
TOKEN = os.getenv('GITHUB_TOKEN', None)
gh = Github(TOKEN) if TOKEN else Github()


def download_repo_as_zip(text: str, output_dir: str = None, max_bytes=5*1024**3, force_redownload=False, logger: logging.Logger=None) -> dict:
    """
    Three segments:
      1) Preprocessing  (extract owner/repo, auth & URL)
      2) Download       (HTTP GET)
      3) ReadWrite      (stream to disk, count bytes)
    Logs each segment immediately (simple formatter) and returns
    {'path', 'bytes', 'time'}.
    
    Args:
        text (str): The GitHub URL or identifier in the format "github.com/owner/repo".
        output_dir (str): Directory to save the downloaded zip file.
        max_bytes (int): Maximum allowed size of the repo in bytes (default: 5 GB).
        force_redownload (bool): If True, forces redownload even if the file exists.
        logger (logging.Logger): Optional logger to use for logging messages.
    Returns:
        dict: A dictionary containing the path to the downloaded ZIP file, the number of bytes downloaded, and the total time taken for the download.
    """
    logger = logger or logging.getLogger('github_downloader')
    logger.propagate = False
    
    # ─── Segment 0: Parse owner and repo name. Check if present ──────────────────────────────────────────────────────
    t0 = time.time()
    m = re.search(r'github\.com/([^/\s]+)/([^/\s]+)', text)
    if not m:
        raise ValueError(f"No GitHub repo found in: {text!r}")
    owner, repo_name = m.group(1), m.group(2).rstrip('.,;!?)')
    
    output_dir = output_dir or os.getenv('GITHUB_ZIP_DIR', "./github_zip")
    output_path = os.path.join(output_dir, f"{owner}--{repo_name}.zip")
    # Check if exist
    base, ext = os.path.splitext(output_path)
    cleaned_path = f"{base}__cleaned{ext}"
    if not force_redownload and (os.path.exists(output_path) or os.path.exists(cleaned_path)):
        logger.info(f"Output path {output_path} already exists; skipping download.")
        return {'path': output_path, 'bytes': 0, 'time': 0}
        

        
        
    # ─── Segment 1: Preprocessing: Getting url ───────────────────────────────────────────
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    repo = gh.get_repo(f"{owner}/{repo_name}")
    archive_url = repo.get_archive_link(
        archive_format='zipball',
        ref=repo.default_branch
    )
    t1 = time.time()
    logger.info(f"Preprocessing Time: {t1 - t0:.2f}s")
    
    # ─── Segment 1.5: Check Exist, Check Size ────────────────────────────────────────────
    
    # Check if too large
    size = repo.size*1024 #repo size is in KB
    if size is not None:
        size = int(size)
        if size > max_bytes:
            gb = size / (1024**3)
            logger.error(f"Archive {archive_url} is {gb:.2f} GB, which exceeds {max_bytes / (1024**3)} GB; skipping download.")
            return {'path': None, 'bytes': 0, 'time': time.time() - t0}
    else:
        logger.info("Content-Length header missing; will check size as we stream.")

    
    # ─── Segment 2: Download ────────────────────────────────────────────────
    t2 = time.time()
    headers = {'Authorization': f'TOKEN {TOKEN}'} if TOKEN else {}
    resp = requests.get(archive_url, headers=headers, stream=True)
    resp.raise_for_status()
    t3 = time.time()
    logger.info(f"Download {archive_url}: {t3 - t2:.2f}s")


    # ─── Segment 3: ReadWrite ───────────────────────────────────────────────


    t4 = time.time()
    total_bytes = 0
    with open(output_path, 'wb') as f:
        for chunk in resp.iter_content(chunk_size=64 * 1024):
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)
            # file size check
            if total_bytes > max_bytes:
                logger.warning(f"Downloaded > 1 GB ({total_bytes/(1024**3):.2f} GB); aborting and deleting partial file.")
                f.close()
                os.remove(output_path)
                return {'path': None, 'bytes': 0, 'time': time.time() - t0}
    t5 = time.time()
    logger.info(f"Segment ReadWrite: {t5 - t4:.2f}s, {total_bytes / (1024*1024):.2f} MB")

    return {
        'path': output_path,
        'bytes': total_bytes,
        'time': (t1 - t0) + (t3 - t2) + (t5 - t4)
    }
    
    

# def download_repos(df=None, inp_df_parquet= 'dataset/simplified_github_with_urls.parquet', out_df_parquet= 'dataset/simplified_github_with_zips.parquet', zip_dir="", max_count=20000, max_bytes=None):
#     zip_dir = zip_dir or os.path.abspath("/sciphi-project/data/dataset/github_zip/")
#         # Configuration
#     ZIP_DIR = zip_dir
#     os.makedirs(ZIP_DIR, exist_ok=True)
    
#     if df is None:
#         df = pd.read_parquet(inp_df_parquet)
    
#     all_zip_paths = []

#     # ─── Batch trackers for summary.log ─────────────────────────────────────
#     batch_count = 0
#     batch_bytes = 0
#     batch_start = time.time()

#     print(f"Starting download of {len(df)} repository lists")
#     for i, row in df.iterrows():
#         if i % 1000 == 0:
#             print(f"Processing {i} / {len(df)} rows...")
#         for url in row['github_urls']:
#             clean = url.rstrip('/')
#             owner, repo = clean.split('/')[-2:]

#             # ─── Timestamped STARTING header ────────────────────────────────
#             with use_full_format():
#                 logger.info(f"STARTING repo {owner}/{repo}")

#             try:
#                 out_path = os.path.join(ZIP_DIR, f"{owner}--{repo}.zip")
#                 info = download_repo_as_zip(clean, output_path=out_path)

#                 # ─── Simple FINISHED line ────────────────────────────────────
#                 logger.info(
#                     f"FINISHED {owner}/{repo} → "
#                     f"{info['bytes'] / (1024*1024):.2f} MB in {info['time']:.2f}s"
#                 )
#                 all_zip_paths.append(info['path'])

#                 # ─── Update batch stats & every-100 summary ────────────────
#                 batch_count += 1
#                 batch_bytes += info['bytes']
#                 if batch_count % 100 == 0:
#                     now = time.time()
#                     elapsed = now - batch_start
#                     mb = batch_bytes / (1024**2)
#                     summary_logger.info(
#                         f"Processed {batch_count} repos — "
#                         f"{mb:.2f} MB in {elapsed:.2f}s "
#                         f"({(mb/elapsed):.2f} MB/s)"
#                     )
#                     batch_start = now
#                     batch_bytes = 0

#             except Exception as e:
#                 logger.error(f"id={row.get('id')} url={url} error={e}")
#         if batch_count >= max_count:
#             logger.info(f"Reached max_count={max_count}, stopping.")
#             break

#     # Save results
#     df['zip_paths'] = all_zip_paths
#     os.makedirs(os.path.dirname(out_df_parquet) or '.', exist_ok=True)
#     df.to_parquet(out_df_parquet, index=False)

#     print("Done. See logs/performance.log, logs/error.log, and logs/summary.log for details.")
#     return df

if __name__ == '__main__':
    download_repos()
 