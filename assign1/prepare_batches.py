"""One-time simulation prep: preserve source values in twelve month-end folders."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent


def prepare_batches():
    path = ROOT / 'data/raw/collisions_2024.csv'
    source = pd.read_csv(path, dtype=str, keep_default_na=False)
    dates = pd.to_datetime(source['date'], format='%d/%m/%Y', errors='coerce')
    if dates.isna().any() or not dates.dt.year.eq(2024).all():
        raise ValueError('Historical splitting needs valid 2024 dates; investigate before assigning arrival batches')
    arrivals = (dates+pd.offsets.MonthEnd(0)).dt.strftime('%Y-%m-%d')
    directory = ROOT / 'data/batches'
    directory.mkdir(parents=True, exist_ok=True)
    entries, rebuilt = [], []
    for load_date in sorted(arrivals.unique()):
        folder = directory / load_date
        folder.mkdir(exist_ok=True)
        target = folder / 'collisions.csv'
        expected = source.loc[arrivals.eq(load_date)]
        if not target.exists():
            temporary = target.with_suffix('.partial')
            expected.to_csv(temporary, index=False)
            temporary.replace(target)
        actual = pd.read_csv(target, dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(expected.reset_index(drop=True), actual, check_dtype=False)
        rebuilt.append(actual)
        entries.append({'load_date':load_date, 'file':f'{load_date}/collisions.csv', 'rows':len(actual),
                        'columns':len(actual.columns), 'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
    reconstructed = pd.concat(rebuilt).sort_values('collision_index').reset_index(drop=True)
    pd.testing.assert_frame_equal(source.sort_values('collision_index').reset_index(drop=True), reconstructed, check_dtype=False)
    manifest = {'simulation':'Monthly collision-date groups arrive at month end; simulated arrival dates, not DfT publication dates.',
                'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'source_rows':len(source), 'batches':entries}
    (directory / 'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return pd.DataFrame(entries)


if __name__=='__main__':
    print(prepare_batches().to_string(index=False))
