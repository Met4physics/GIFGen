#!/usr/bin/env python3
"""Run an isolated Astra session, sharing six slots across benchmark batches."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from tempfile import gettempdir

def main():
    slots = Path(gettempdir()) / f"gifgen-bench-astra-{os.getuid()}"
    slots.mkdir(mode=0o700, exist_ok=True)
    if slots.is_symlink() or slots.stat().st_uid != os.getuid() or slots.stat().st_mode & 0o077:
        raise RuntimeError(f"Expected a private slot directory owned by the current user: {slots}")

    while True:
        for index in range(6):
            with (slots / str(index)).open("a") as slot:
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                # Keep the lock here even when the CLI closes inherited descriptors.
                with subprocess.Popen(["codex", "exec", "--ephemeral", "-m", "gpt-6.2-astra",
                                       "-c", 'model_reasoning_effort="xhigh"', *sys.argv[1:]],
                                      pass_fds=(slot.fileno(),)) as child:
                    sys.exit(child.wait())
        time.sleep(0.25)


if __name__ == "__main__":
    main()
