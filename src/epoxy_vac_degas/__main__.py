"""Package module entrypoint supporting `python3 -m epoxy_vac_degas`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from epoxy_vac_degas.cli import main as cli_main


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke the epoxy vacuum degassing CLI with normalized environment."""
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    effective_argv = list(sys.argv[1:]) if argv is None else list(argv)
    try:
        return int(cli_main(effective_argv))
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(run_entrypoint())
