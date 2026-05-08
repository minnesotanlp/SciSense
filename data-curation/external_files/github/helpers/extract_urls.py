import re
import pandas as pd

def extract_github_urls(text: str) -> list[str]:
    """
    Extract GitHub repo URLs from text and return them as
    'https://github.com/<owner>/<repo>'. Warn if whitespace was removed.
    """
    pattern = re.compile(
        r'github\.com'            # domain
        r'\s*/\s*'                # slash with optional spaces
        r'([A-Za-z0-9_.-]+)'      # owner
        r'\s*/\s*'                # slash with optional spaces
        r'([A-Za-z0-9_.-]+)'      # repo
        , re.IGNORECASE
    )

    results = []
    for m in pattern.finditer(text):
        raw = m.group(0)
        owner, repo = m.group(1), m.group(2)

        # rebuild and strip any trailing punctuation
        clean_path = f"github.com/{owner}/{repo}"
        clean_path = re.sub(r'[.,;:!?)\]>\s]+$', '', clean_path)

        # warn if raw had spaces around slashes
        if re.search(r'\s', raw):
            print(f"Warning: normalized whitespace in '{raw}' → '{clean_path}'")

        results.append(f"https://{clean_path}")
        
    results = list(set(results))  # remove duplicates
    return results



def extract_urls_from_github_df(df, output='simplified_github_with_urls.parquet', column_name='github_urls') -> list[str]:
    """
    Extract GitHub URLs from a DataFrame column and return them as a list.
    Assumes the DataFrame has a column named `column_name` containing text.
    """
    df[column_name] = df['text'].apply(extract_github_urls)

    # # Identify rows with >5 URLs
    # too_many = df[df[column_name].apply(len) > 5]
    # if not too_many.empty:
    #     print("Rows with more than 5 GitHub URLs:")
    #     print(too_many[[column_name]])

    # # (Optional) Drop the helper list column
    if output:
        df.to_parquet(output, index=False)
    return df
