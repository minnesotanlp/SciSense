
import os
import requests
import shutil
import gzip
import argparse
import time
from tqdm import tqdm


def download_s2_files(dataset_name, download_dir="/sciphi-project/data/s2_data", sleep_time=15):
    download_dir = os.path.join(download_dir, dataset_name)
    os.makedirs(download_dir, exist_ok=True)
    api_key = os.getenv("S2_KEY")
    headers = {"x-api-key": api_key}

    print('Getting current files for dataset:', dataset_name)
    cur_req = requests.get('https://api.semanticscholar.org/datasets/v1/release/latest/dataset/' + dataset_name, headers=headers).json()
    print('Retrieved current files for dataset:', dataset_name)

    # List out the current files downloaded at download_dir
    existing_files = set(os.path.basename(f) for f in os.listdir(download_dir) if os.path.isfile(os.path.join(download_dir, f)))
    # Start at the next file index
    next_file_index = len(existing_files)
    for idx, s3_file in enumerate(tqdm(cur_req['files'], desc="Downloading files")):
        if idx < next_file_index:
            # Skip files that have already been downloaded
            continue
        output = requests.get(s3_file)
        zip_file = os.path.join(download_dir, f"file_{idx}.gz")
        with open(zip_file, "wb") as f:
            f.write(output.content)

        json_file = zip_file.replace(".gz", ".json")
        with gzip.open(zip_file, 'rb') as f_in:
            with open(json_file, 'wb') as f_out:
                shutil.copyfileobj(f_in, f_out)

        os.remove(zip_file)

        time.sleep(sleep_time)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download S2 dataset files.")
    parser.add_argument("--dataset_name", type=str, help="Name of the S2 dataset to download.")
    args = parser.parse_args()

    download_s2_files(args.dataset_name)


