"""Execute the notebook with this Python environment; preserve outputs."""
from pathlib import Path
import sys
import tempfile
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
import json
import os

root = Path(__file__).resolve().parent
for variable, folder in [('IPYTHONDIR','ipython'),('JUPYTER_RUNTIME_DIR','jupyter'),('MPLCONFIGDIR','matplotlib')]:
    directory = root / 'data' / folder
    directory.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(directory)
path = root / 'road_safety_lakehouse.ipynb'
with tempfile.TemporaryDirectory(prefix='cmps360-kernel-') as temp:
    kernel_dir = Path(temp) / 'python3'
    kernel_dir.mkdir()
    (kernel_dir / 'kernel.json').write_text(json.dumps({
        'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
        'display_name':'Project Python', 'language':'python'}))
    manager = KernelSpecManager(kernel_dirs=[temp])
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=300, kernel_name='python3',
                            resources={'metadata':{'path':str(root)}})
    from jupyter_client import KernelManager
    client.km = KernelManager(kernel_name='python3', kernel_spec_manager=manager)
    try:
        client.execute()
    finally:
        nbformat.write(notebook, path)
print('Notebook executed successfully:', path.name)
