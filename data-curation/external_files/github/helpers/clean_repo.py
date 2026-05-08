import os
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple, Union
import shutil


def generate_repo_tree_structure(path: str, max_files_per_level=100) -> str:
    """
    Given a path to either a directory or a .zip archive:
      - If it's a zip, unzip it into the same parent directory.
      - Generate a `tree`-style file/directory listing.
        * If any directory has > max_files_per_level, skip listing its contents and note "[omitted X files]".
      - Compute a unique hash of that listing.
      - Write the listing to a file named "{hash}-file-structure" in the root directory.
      - REMOVES the input path
    Args:
        path (str): Path to the directory or zip file.
        max_files_per_level (int): Maximum number of files to list per directory level.
    Returns:
        str: Path to the generated file structure markdown FILE.
    """
    if not path: 
        print("No path provided, nothing to generate or clean.")
        return ""
    zip_path = None
    # 1. Prepare root directory
    if zipfile.is_zipfile(path):
        # only treat it as a zip if it really is one
        zip_path = os.path.abspath(path)
        parent   = os.path.dirname(zip_path)
        root     = os.path.join(parent, os.path.splitext(os.path.basename(zip_path))[0])
        # only extract if the folder doesn't already exist
        if not os.path.exists(root):
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(root)
    elif os.path.isdir(path):
        # normal folder
        root = os.path.abspath(path)
    else:
        # neither a valid zip nor a directory
        base, ext = os.path.splitext(path)
        cleaned_path = f"{base}__cleaned.zip"
        if os.path.exists(cleaned_path): # test the __cleaned zip as well
            # print(f"{path!r} does not exist, but {cleaned_path!r} does, skipping file structure generation and cleaning.")
            pass
        else:   
            print(f"{path!r} does not exist, nothing to do. ")
            print(f"{path!r} is not a directory or a valid zip file, removing it.")
            if os.path.exists(path):
                os.remove(path)
        return ""

    # 2. Build the tree
    lines = []
    def walk(dir_path, prefix=""):
        try:
            entries = sorted(os.listdir(dir_path))
        except PermissionError:
            lines.append(f"{prefix}[permission denied]")
            return

        # Omit content if too many
        if len(entries) > max_files_per_level:
            lines.append(f"{prefix}{os.path.basename(dir_path)}/ [omitted {len(entries)} files]")
            return

        for idx, name in enumerate(entries):
            full = os.path.join(dir_path, name)
            connector = "└── " if idx == len(entries)-1 else "├── "
            if os.path.isdir(full):
                lines.append(f"{prefix}{connector}{name}/")
                extension = "    " if idx == len(entries)-1 else "│   "
                walk(full, prefix + extension)
            else:
                lines.append(f"{prefix}{connector}{name}")

    # Root header
    lines.append(f"{os.path.basename(root)}/")
    walk(root)

    tree_str = "\n".join(lines)

    # 4. Write to file
    out_fname = os.path.join(root, "_file-structure.md")
    # remove if exists
    if os.path.exists(out_fname):
        os.remove(out_fname)
    with open(out_fname, 'w', encoding='utf-8') as f:
        f.write(tree_str)

    # remove the zip file. `remove_invalid_repo_files`` would produce the cleaned one right after our return
    if zip_path:
        os.remove(zip_path)
        
    return out_fname


def remove_invalid_repo_files(
    path: Union[str, Path],
    size_limits: Dict[str, int]
) -> Tuple[Path, List[str]]:
    """
    Given a path to a zipfile or directory, this function
    - unpacks the zipfile if needed,
    - copies everything into a new '<name>__cleaned' folder,
    - writes a '.cleaning' file with the size_limits,
    - removes any file in the cleaned copy that violates extension or size rules,
    - zips the cleaned folder into '<name>__cleaned.zip',
    - removes the cleaned directory.

    Returns:
        cleaned_zip (Path): Path to the cleaned zip
        removed_files (List[str]): List of file paths (relative to cleaned root) removed
    """
    input_path = Path(path)
    if not input_path.exists():
        return Path(), []

    # 1. Prepare working dir (extract zip or use dir)
    if zipfile.is_zipfile(input_path):
        temp_dir = input_path.with_suffix('')
        if not temp_dir.exists():
            temp_dir.mkdir()
            with zipfile.ZipFile(input_path, 'r') as z:
                z.extractall(temp_dir)
        working_dir = temp_dir
    elif input_path.is_dir():
        working_dir = input_path
    else:
        # invalid input, remove and exit
        input_path.unlink(missing_ok=True)
        return Path(), []

    # 2. Copy to a new cleaned directory
    cleaned_dir = working_dir.parent / f"{working_dir.name}__cleaned"
    if cleaned_dir.exists():
        shutil.rmtree(cleaned_dir)
    shutil.copytree(working_dir, cleaned_dir)

    # # 3. Write the .cleaning file
    # cleaning_file = cleaned_dir / ".cleaning"
    # with cleaning_file.open('w') as cf:
    #     json.dump(size_limits, cf, indent=2)

    # 4. Walk cleaned_dir and remove invalid files
    removed_files: List[str] = []
    for file_path in cleaned_dir.rglob('*'):
        if not file_path.is_file():
            continue
        ext = file_path.suffix
        max_size = size_limits.get(ext)
        if max_size is None or file_path.stat().st_size > max_size:
            try:
                file_path.unlink()
                removed_files.append(str(file_path.relative_to(cleaned_dir)))
            except Exception:
                continue

    # 5. Zip the cleaned directory and remove it
    cleaned_zip = cleaned_dir.parent / f"{cleaned_dir.name}.zip"
    if cleaned_zip.exists():
        cleaned_zip.unlink()
    with zipfile.ZipFile(cleaned_zip, 'w', zipfile.ZIP_DEFLATED) as z_out:
        for file_path in cleaned_dir.rglob('*'):
            z_out.write(file_path, file_path.relative_to(cleaned_dir))

    shutil.rmtree(cleaned_dir)
    # Remove the original input if zip or dir
    if input_path.is_file():
        input_path.unlink(missing_ok=True)
    # if dir
    if input_path.is_dir():
        shutil.rmtree(input_path)

    return cleaned_zip, removed_files


def clean_all_repos(
    root_dir: str,
    size_limits: Dict[str, int],
    max_files_per_level: int = 100
) -> None:
    """
    Iterate through every .zip or directory in root_dir, skipping any that
    end with '__cleaned' or already have a corresponding cleaned artifact.
    For each raw repo:
      1. generate_repo_tree_structure(...)
      2. remove_invalid_repo_files(...)

    Prints a summary for each repo.
    """
    root = Path(root_dir)

    for entry in sorted(root.iterdir()):
        name = entry.name

        # 1) skip already-cleaned entries
        if name.endswith("__cleaned") or name.endswith("__cleaned.zip"):
            continue

        # 2) determine what the “cleaned” path *would* be
        if entry.is_dir():
            cleaned_artifact = entry.with_name(f"{entry.name}__cleaned")
        elif entry.is_file() and entry.suffix.lower() == ".zip":
            # e.g. myrepo.zip → myrepo__cleaned.zip
            cleaned_artifact = entry.with_name(f"{entry.stem}__cleaned.zip")
        else:
            # neither a zip nor a folder → ignore
            continue

        # # 3) skip if the cleaned version already exists
        # if cleaned_artifact.exists():
        #     continue

        print(f"\n>>> Processing {entry!s}")

        # 4) generate and write the tree
        generate_repo_tree_structure(str(entry), max_files_per_level)

        # 5) clean (copies to __cleaned, writes .cleaning, zips if needed)
        cleaned_path, removed_files = remove_invalid_repo_files(entry, size_limits)
        
    print("\nAll done.")


def remove_invalid_zips(directory: str) -> None:
    """
    Remove any .zip file in `directory` that is not a valid ZIP archive.

    Args:
        directory: Path to the directory to scan (non-recursive).
    """
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"{directory!r} is not a valid directory")

    for path in dir_path.iterdir():
        # Only consider files with a .zip extension
        if path.is_file() and path.suffix.lower() == ".zip":
            # zipfile.is_zipfile returns False if the file isn't a valid ZIP
            if not zipfile.is_zipfile(path):
                try:
                    path.unlink()
                    print(f"Removed invalid ZIP: {path.name}")
                except Exception as e:
                    print(f"Error removing {path.name}: {e}")

if __name__ == "__main__":
    remove_invalid_zips("/sciphi-project/data/dataset/github_zip")
