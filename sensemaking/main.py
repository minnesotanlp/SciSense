from pathlib import Path
import sys
import asyncio

sys.path.append(str(Path(__file__).resolve().parent / "src"))
from sensemaking.pipeline import run_pipeline  # type: ignore  # noqa: E402


def main() -> None:
    asyncio.run(run_pipeline())


if __name__ == "__main__":
    main()
