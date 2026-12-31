"""CLI wrapper forwarding to `personal_vad.cli.prepare_dataset`."""

import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)
from personal_vad.cli import prepare_dataset as _impl  # noqa: E402


def __getattr__(name: str):
  return getattr(_impl, name)


def __dir__() -> list[str]:
  return dir(_impl)


main = _impl.main
parse_args = _impl.parse_args


if __name__ == "__main__":
  main()
