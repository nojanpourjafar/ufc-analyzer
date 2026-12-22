"""CLI diagnostics and interrupted-output cleanup."""

import argparse
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def cli_errors(*extra):
    try:
        yield
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as error:
        # Native readers raise their own exceptions and are optional dependencies.
        if not isinstance(
            error, (OSError, ValueError, KeyError, sqlite3.Error, ImportError, *extra)
        ) and type(error).__module__.split(".")[0] not in ("cv2", "onnxruntime"):
            raise
        message = " ".join(str(error).splitlines())
        if isinstance(error, KeyError):
            message = f"Missing field {message}"
        raise SystemExit(message or type(error).__name__) from None


@contextmanager
def staged_files(folder):
    """Keep incomplete writes private and replace each finished file on the same filesystem."""
    with TemporaryDirectory(dir=folder) as tmp:
        yield Path(tmp)
        for path in Path(tmp).rglob("*"):
            if path.is_file():
                target = folder / path.relative_to(tmp)
                target.parent.mkdir(exist_ok=True, parents=True)
                path.replace(target)


@contextmanager
def new_output(path):
    """Publish without overwriting a file created by another process during a long export."""
    if path is None:
        yield None
        return
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"File exists: '{path}'")
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        yield staged
        path.hardlink_to(staged)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
