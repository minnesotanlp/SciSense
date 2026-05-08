from tqdm import tqdm
from datasets import load_dataset
import json

all_valid_ids = {}

train_dataset = load_dataset("allenai/peS2o", "v2", split="train")

for idx, item in enumerate(tqdm(train_dataset, desc="Processing train dataset")):
    if item['source'].startswith("s2orc"):
        all_valid_ids[idx] = item['id']

# Save the resulting array to '/sciphi-project/data/dataset' directory
output_path = "/sciphi-project/data/dataset/hash_tables/pes2o_to_s2orc.json"
with open(output_path, "w") as f:
    json.dump(all_valid_ids, f)