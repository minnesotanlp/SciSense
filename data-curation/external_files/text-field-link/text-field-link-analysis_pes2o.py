import re
from urllib.parse import urlparse
from datasets import load_dataset

# load dataset
dataset = load_dataset("allenai/peS2o", "v2", split="train")

# # Get only indicies after 30569017. The ones with s2orc
mask = range(30569017, len(dataset))
subset = dataset.select(mask)

df = subset.to_pandas()


# extract urls to a separate column
def extract_urls(text: str):
    """
    Finds all substrings in `text` that look like URLs (http, https, www, ftp).
    Returns a list of the matches (empty list if none).
    """
    url_pattern = re.compile(
        r'\b(?:https?://|ftp://|www\.)'    # scheme
        r'[^\s<>()\[\]]+'                      # domain, path, query, etc.
        , flags=re.IGNORECASE
    )
    patters = url_pattern.findall(text or "")
    return [u.rstrip('.,;:!?)\'"').removeprefix("http://").removeprefix("https://") for u in patters]


for i in range(20):
    if links := extract_urls(df.iloc[i]['text']): # This paper contains urls
        print(f"Paper {i} contains URLs:{links}")
        break
    
        
urls = df['text'].apply(extract_urls)


# Start counting
all_urls = urls.explode().dropna()

# count URLs
url_counts = all_urls.value_counts()
url_counts.drop("http://www", inplace=True, errors="ignore")
url_counts.drop("https://www", inplace=True, errors="ignore")

# count domains
def extract_domain(url: str) -> str:
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
    except ValueError as e: 
        print(f"Invalid url {url}")
        print(f"{e}")
        return ""
    # strip a leading “www.” if you want to normalize
    if domain.startswith("www."):
        domain = domain[4:]
    return domain

domains = all_urls.map(extract_domain)
domain_counts = domains.value_counts()
domain_counts.drop("", inplace=True, errors="ignore")
domain_counts.drop("www", inplace=True, errors="ignore")

with open("pes2o_url_counts.txt", "w", encoding="utf-8") as f:
    for url, count in url_counts.items():
        f.write(f"{count}\t{url}\n")
print("URL counts saved to url_counts.txt")

with open("pes2o_domain_counts.txt", "w", encoding="utf-8") as f:
    for domain, count in domain_counts.items():
        f.write(f"{count}\t{domain}\n")
print("Domain counts saved to domain_counts.txt")
