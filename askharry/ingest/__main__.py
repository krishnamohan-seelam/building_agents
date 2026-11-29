"""CLI: python -m askharry.ingest [--config PATH] [--rebuild]"""

import argparse
import sys
import time

from dotenv import load_dotenv

from askharry.core.certificates import use_system_certificates
from askharry.core.config import DEFAULT_CONFIG, load_config
from askharry.core.protocols import UnreadableBookError
from askharry.ingest.container import build_pipeline
from askharry.ingest.pipeline import EmptyBookError, NoBooksError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m askharry.ingest")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--rebuild", action="store_true", help="re-index even if unchanged")
    args = parser.parse_args(argv)

    load_dotenv()
    started = time.perf_counter()
    try:
        report = build_pipeline(load_config(args.config)).run(rebuild=args.rebuild)
    except (NoBooksError, EmptyBookError) as error:
        print(error)
        return 1
    except UnreadableBookError as error:  # raised while loading, before any index change
        print(f"{error} The index was not changed.")
        return 1

    if report.skipped:  # the counts below are for this run, so they are all 0
        print("Nothing changed since the last run; skipped. Use --rebuild to force it.")

    print(f"Pages loaded: {report.pages_loaded}")
    print(f"Pages dropped: {report.pages_dropped}")
    print(f"Chunks written: {report.chunks_written}")
    print(f"Time taken: {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    use_system_certificates()
    sys.exit(main())
