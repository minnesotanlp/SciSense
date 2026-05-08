import os
import re
import requests
from github import Github
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("GITHUB_TOKEN")
gh = Github(TOKEN) if TOKEN else Github()

def get_zip_size_and_download(repo_url: str, max_bytes=1*1024**3, timeout=5):
    """
    1) Use a single requests.Session for HEAD + GET
    2) HEAD the archive URL to get Content‑Length
    3) If it’s under max_bytes, download it and compare sizes
    """
    # Extract owner/repo
    m = re.search(r"github\.com/([^/]+)/([^/]+)", repo_url)
    if not m:
        raise ValueError("Invalid GitHub URL")
    owner, repo_name = m.group(1), m.group(2).rstrip("/")

    # Build the archive URL via PyGithub
    repo = gh.get_repo(f"{owner}/{repo_name}")
    archive_url = repo.get_archive_link("zipball", ref=repo.default_branch)

    # Reuse a session for both HEAD and GET
    session = requests.Session()
    session.headers.update({"Authorization": f"token {TOKEN}"})
    
    # 1) Try HEAD first
    head = session.head(archive_url, allow_redirects=True, timeout=5)
    size = head.headers.get("Content-Length")

    # 2) If missing, do a 1-byte ranged GET
    if size is None:
        r = session.get(
            archive_url,
            headers={**session.headers, "Range": "bytes=0-0"},
            timeout=5,
            allow_redirects=True
        )
        r.raise_for_status()
        # Content-Range looks like "bytes 0-0/12345678"
        content_range = r.headers.get("Content-Range", "")
        size = int(content_range.split("/")[-1]) if "/" in content_range else 0

    print(f"Remote ZIP will be {size/(1024**2):.2f} MB")


    # # 2) GET with streaming + timeout
    # resp = session.get(archive_url, stream=True, timeout=timeout)
    # resp.raise_for_status()

    # out_path = f"{owner}--{repo_name}.zip"
    # total = 0
    # with open(out_path, "wb") as f:
    #     for chunk in resp.iter_content(64*1024):
    #         if not chunk:
    #             continue
    #         f.write(chunk)
    #         total += len(chunk)
    #         if total > max_bytes:
    #             print("  → Aborting: downloaded > max_bytes")
    #             f.close()
    #             os.remove(out_path)
    #             return

    # print(f"[DOWNLOAD] wrote {total/(1024**2):.2f} MB to {out_path}")
    # assert total == zip_bytes, "Downloaded size differs from HEAD size!"

if __name__ == "__main__":
    # Example usage; replace with any repo you like:
    get_zip_size_and_download("https://github.com/Robert-Jia00129/Machine-Learning-Intro")
