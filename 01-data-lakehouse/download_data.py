"""Run from any directory: python 01-data-lakehouse/download_data.py."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parent
SOURCES = {
    'collisions_2024.csv': 'https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2024.csv',
    'data_guide.xlsx': 'https://assets.publishing.service.gov.uk/media/6ab2a71d997a4b2950cced58/dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx',
}

def download():
    raw = ROOT / 'data' / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name, url in SOURCES.items():
        target = raw / name
        if not target.exists() or target.stat().st_size == 0:
            print('Downloading', url, flush=True)
            temporary = target.with_suffix('.partial')
            request = urllib.request.Request(url, headers={'User-Agent': 'road-safety-data-lakehouse (academic project)'})
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open('wb') as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            temporary.replace(target)
            manifest[name] = {'url': url, 'accessed_at_utc': datetime.now(timezone.utc).isoformat()}
        manifest.setdefault(name, {'url': url, 'accessed_at_utc': datetime.fromtimestamp(target.stat().st_mtime, timezone.utc).isoformat()})
        if manifest[name].get('accessed_at_utc') is None:
            manifest[name]['accessed_at_utc'] = datetime.fromtimestamp(target.stat().st_mtime, timezone.utc).isoformat()
            manifest[name]['access_date_note'] = 'Initial project download timestamp recovered from local file modification time.'
        manifest[name].update(bytes=target.stat().st_size, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        print(name, manifest[name]['bytes'], manifest[name]['sha256'], flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest

if __name__ == '__main__':
    download()
