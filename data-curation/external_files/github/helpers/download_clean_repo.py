import os
import pandas as pd
import os
import pandas as pd
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
import multiprocessing

from logging.handlers import QueueHandler, QueueListener


from .download_zip import download_repo_as_zip
from .clean_repo import generate_repo_tree_structure, remove_invalid_repo_files

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

def configure_main_logger(log_queue):
    """
    Set up root 'github_downloader' logger to use a QueueHandler,
    and start a QueueListener writing to perf, error, and summary logs.
    """
    # Performance handler (INFO+ -> performance.log)
    perf_handler = logging.FileHandler(os.path.join(LOG_DIR, 'performance.log'))
    perf_handler.setLevel(logging.INFO)
    perf_handler.setFormatter(logging.Formatter('%(message)s'))

    # Error handler (ERROR+ -> error.log)
    err_handler = logging.FileHandler(os.path.join(LOG_DIR, 'error.log'))
    err_handler.setLevel(logging.ERROR)
    err_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(message)s',
        datefmt='%m-%d %H:%M:%S'
    ))
    class ErrorFilter(logging.Filter):
        def filter(self, record):
            return record.levelno >= logging.ERROR
    err_handler.addFilter(ErrorFilter())

    # Summary handler (INFO+ -> summary.log), filtered to only github_downloader.summary records
    summary_handler = logging.FileHandler(os.path.join(LOG_DIR, 'summary.log'))
    summary_handler.setLevel(logging.INFO)
    summary_handler.setFormatter(logging.Formatter('%(message)s'))
    class SummaryFilter(logging.Filter):
        def filter(self, record):
            return record.name == 'github_downloader.summary'
    summary_handler.addFilter(SummaryFilter())

    # Start listener
    listener = QueueListener(
        log_queue,
        perf_handler,
        err_handler,
        summary_handler
    )
    listener.start()

    # Attach QueueHandler to root logger
    root = logging.getLogger('github_downloader')
    root.setLevel(logging.INFO)
    root.addHandler(QueueHandler(log_queue))
    return listener


def worker_init(log_queue):
    """
    Initialize each worker to send all logs to the main-process queue.
    """
    qh = QueueHandler(log_queue)

    # Redirect root logger
    root = logging.getLogger('github_downloader')
    root.handlers = [qh]
    root.setLevel(logging.INFO)

    # Redirect summary logger
    summary = logging.getLogger('github_downloader.summary')
    summary.handlers = [qh]
    summary.setLevel(logging.INFO)
    
    
def process_and_clean_repo(url: str,
                           zip_dir: str,
                           size_limits: dict,
                           force_redownload=False, 
                           max_files_per_level: int = 100, 
                           max_bytes: int = 5 * 1024**3, 
                           logger=None
                           ) -> str:
    """
    Download a GitHub repo as a zip, generate its tree structure,
    clean invalid files, remove the original zip and extracted folder,
    and return the path to the cleaned zip.
    """
    logger = logging.getLogger('github_downloader')

    # Download raw repo zip
    info = download_repo_as_zip(
        url, output_dir=zip_dir, 
        force_redownload=force_redownload, 
        max_bytes=max_bytes, logger=logger)
    raw_path = info.get('path')
    if raw_path is None:
        return None

    # Generate tree and extract to directory; returns the .md file path
    tree_md_path = generate_repo_tree_structure(raw_path, max_files_per_level)
    if not tree_md_path:
        # failed to unzip or invalid zip
        return None

    # The extraction root is the sibling directory named after the zip
    extract_dir = os.path.dirname(tree_md_path)

    # Clean invalid files on the extracted directory; returns cleaned zip and removed list
    cleaned_zip_path, removed_files = remove_invalid_repo_files(extract_dir, size_limits)

    return cleaned_zip_path


def download_and_clean_repos(
    df=None,
    inp_df_parquet: str = 'dataset/simplified_github_with_urls.parquet',
    out_df_parquet: str = 'dataset/simplified_github_with_zips.parquet',
    zip_dir: str = 'dataset/github_zip',
    size_limits: dict = None,
    num_workers: int = None, 
    max_files_per_level: int = 100, 
    max_bytes: int = 5 * 1024**3
) -> pd.DataFrame:
    """
    Parallel download and cleanup of GitHub repos using multiple processes.

    - Loads DataFrame or reads inp_df_parquet
    - Spawns a ProcessPoolExecutor (num_workers or os.cpu_count())
    - Submits one task per repo URL (first in list)
    - Gathers cleaned zip paths into 'zip_paths'
    - Logs progress every 1000 completed tasks with overall speed
    - On KeyboardInterrupt, waits for in-flight tasks to finish then saves partial results
    """
    # Load DataFrame if not provided
    if df is None:
        df = pd.read_parquet(inp_df_parquet)

    os.makedirs(zip_dir, exist_ok=True)
    n = len(df)
    zip_paths = [None] * n

    # Set up logging queue and listener
    log_queue = multiprocessing.Queue(-1)
    listener = configure_main_logger(log_queue)

    
    # Determine worker count
    workers = num_workers or os.cpu_count() or 1

    start_time = time.time()
    executor = ProcessPoolExecutor(max_workers=workers)
    futures = {}

    logger = logging.getLogger('github_downloader')
    # Submit all tasks
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=worker_init,
        initargs=(log_queue,)
    ) as executor:
        for idx, row in df.iterrows():
            urls = row.get('github_urls', [])
            if urls is None or urls.size == 0:
                continue
            for url in urls:
                url = urls[0].rstrip('/')
                future = executor.submit(process_and_clean_repo, 
                                         url=url, zip_dir=zip_dir, size_limits=size_limits, 
                                         max_files_per_level=max_files_per_level, 
                                         max_bytes=max_bytes, 
                                         logger=logger)
                futures[future] = idx

        processed = 0
        try:
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    result = future.result()
                except Exception:
                    result = None
                zip_paths[idx] = str(result) if result else None
                processed += 1
                if processed % 1000 == 0 or processed == n:
                    elapsed = time.time() - start_time
                    speed = processed / elapsed if elapsed > 0 else 0
                    print(f"Processed {processed}/~{n*1.2} repos ({speed:.2f} repos/s)")
                    logging.getLogger('github_downloader.summary').info(
                f"Processed {processed}/{n} repos ({speed:.2f} repos/s)"
            )
        except KeyboardInterrupt:
            print("Interrupted by user. Waiting for in-flight tasks to finish...")
            executor.shutdown(wait=False)
        else:
            executor.shutdown(wait=False)

    listener.stop()
    # Attach results and write output
    df['zip_paths'] = zip_paths
    os.makedirs(os.path.dirname(out_df_parquet) or '.', exist_ok=True)
    df.to_parquet(out_df_parquet, index=False)
    print(f"Results written to {out_df_parquet}")

    return df
