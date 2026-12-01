"""Run the A/B-testing notebook in a fresh kernel and save all outputs."""
from pathlib import Path
import json
import os
import sys
import tempfile
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT=Path(__file__).resolve().parent
for variable,folder in [('IPYTHONDIR','ipython'),('JUPYTER_RUNTIME_DIR','jupyter'),('MPLCONFIGDIR','matplotlib')]:
    directory=ROOT/'data'/folder
    directory.mkdir(parents=True,exist_ok=True)
    os.environ[variable]=str(directory)
path=ROOT/'learning_platform_ab_test.ipynb'
notebook=nbformat.read(path,as_version=4)
with tempfile.TemporaryDirectory(prefix='cmps360-hw4-') as temporary:
    kernel=Path(temporary)/'python3';kernel.mkdir()
    (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
        'display_name':'Project Python','language':'python'}))
    client=NotebookClient(notebook,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
    client.km=KernelManager(kernel_name='python3',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temporary]))
    try:
        client.execute()
    finally:
        nbformat.write(notebook,path)
print('Notebook executed successfully:',path.name)
