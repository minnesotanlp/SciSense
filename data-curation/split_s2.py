import os
import json
import tqdm

SRC_DIR = '/sciphi-project/data/s2_data/s2orc'
HASH_DIR = '/sciphi-project/data/dataset/hash_tables'

def load_hash_files():
    s2orc_to_file = {}
    s2orc_to_sha = {}
    
    if os.path.exists(os.path.join(HASH_DIR, 's2orc_to_file.json')):
        with open(os.path.join(HASH_DIR, 's2orc_to_file.json'), 'r', encoding='utf-8') as f:
            s2orc_to_file = json.load(f)
    
    if os.path.exists(os.path.join(HASH_DIR, 's2orc_to_sha.json')):
        with open(os.path.join(HASH_DIR, 's2orc_to_sha.json'), 'r', encoding='utf-8') as f:
            s2orc_to_sha = json.load(f)
    
    return s2orc_to_file, s2orc_to_sha


def split_json_files(src_dir):
    s2orc_to_file, s2orc_to_sha = load_hash_files()
    no_corpusid_count = 0
    for fname in tqdm.tqdm(os.listdir(src_dir), desc="Processing files"):
        if fname.endswith('.json'):
            file_path = os.path.join(src_dir, fname)
            base_name = os.path.splitext(fname)[0]
            out_dir = os.path.join(src_dir, base_name)
            os.makedirs(out_dir, exist_ok=True)
            with open(file_path, 'r', encoding='utf-8') as f:
                for idx, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # skip malformed lines
                    out_fname = f"{base_name}_{idx}.json"
                    out_path = os.path.join(out_dir, out_fname)
                    with open(out_path, 'w', encoding='utf-8') as out_f:
                        json.dump(obj, out_f)
                        out_f.write('\n')
                    
                    # Store the mapping of S2ORC ID to file name and SHA
                    s2orc_id = obj.get('corpusid')
                    pdfsha = obj.get("content", {}).get("source", {}).get("pdfsha")
                    
                    if s2orc_id:
                        s2orc_to_file[s2orc_id] = out_path
                        s2orc_to_sha[s2orc_id] = pdfsha
                    else:
                        no_corpusid_count += 1

            # Delete the original file after processing
            os.remove(file_path)
    
            # Save the mappings to hash tables
            with open(os.path.join(HASH_DIR, 's2orc_to_file.json'), 'w', encoding='utf-8') as f:
                json.dump(s2orc_to_file, f, indent=2)
            with open(os.path.join(HASH_DIR, 's2orc_to_sha.json'), 'w', encoding='utf-8') as f:
                json.dump(s2orc_to_sha, f, indent=2)

    print(f"Processed {len(s2orc_to_file)} files with S2ORC IDs.")
    print(f"Skipped {no_corpusid_count} entries without S2ORC IDs.")

if __name__ == "__main__":
    split_json_files(SRC_DIR)
