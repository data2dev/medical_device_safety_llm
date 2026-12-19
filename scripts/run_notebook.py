"""Execute a notebook in place (used by `make notebook`)."""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

path = Path(sys.argv[1])
nb = nbformat.read(path, as_version=4)
NotebookClient(
    nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}
).execute()
nbformat.write(nb, path)
print(f"executed {path}")
