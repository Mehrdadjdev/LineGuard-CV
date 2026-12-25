"""Command line entry point. Subcommands are registered by later tasks."""

import argparse
from collections.abc import Sequence

from lineguard import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lineguard", description=__doc__)
    parser.add_argument("--version", action="version", version=f"lineguard {__version__}")
    parser.add_subparsers(dest="command")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage()
        return 2
    return 0
