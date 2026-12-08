"""Export Part 1 Gold tables; optionally rebuild them with the original pipeline."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent
PART1_DIR = ROOT.parent / '01-data-lakehouse'
TABLES = ['fact_collision', 'dim_date', 'dim_location', 'dim_road', 'dim_severity']
sys.path.insert(0, str(PART1_DIR))
from pipeline import connect, run_batch, check_model


def export_gold(rebuild=False):
    if rebuild:
        from download_data import download
        from prepare_batches import prepare_batches
        download()
        batches = prepare_batches()
        catalog_directory = ROOT / 'data/rebuilt_hw1'
        con = connect(catalog_directory)
        for load_date in batches.load_date:
            report = run_batch(con, load_date)
            print(load_date, report['cumulative_gold_rows'], flush=True)
    else:
        candidates = sorted((PART1_DIR / 'lakehouse/notebook_runs').glob('*/catalog.ducklake'),
                            key=lambda p:p.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError('No local Part 1 notebook lakehouse; rerun with --rebuild.')
        catalog_directory = candidates[0].parent
        con = connect(catalog_directory)
    try:
        source_manifest = json.loads((PART1_DIR / 'source_manifest.json').read_text(encoding='utf-8'))
        for name,metadata in source_manifest.items():
            source_path = PART1_DIR / 'data/raw' / name
            if source_path.exists():
                actual_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
                if actual_hash!=metadata['sha256']:
                    raise ValueError(f'{name} differs from the frozen Part 1 input; investigate the revision before export.')
        checks = check_model(con)
        count, distinct_ids, months = con.execute('''SELECT count(*),count(DISTINCT collision_id),
            count(DISTINCT load_date) FROM gold.fact_collision''').fetchone()
        if (count, distinct_ids, months)!=(100927,100927,12):
            raise ValueError('Export requires the complete verified 2024 Part 1 Gold dataset.')
        output = ROOT / 'gold_snapshot'
        output.mkdir(exist_ok=True)
        entries = []
        for table in TABLES:
            path = output / f'{table}.parquet'
            # Keep the complete Gold table, including keys and load lineage.
            con.execute(f"COPY (SELECT * FROM gold.{table} ORDER BY ALL) TO '{path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
            entries.append({'table':f'gold.{table}', 'file':path.name,
                            'rows':con.execute(f'SELECT count(*) FROM gold.{table}').fetchone()[0],
                            'columns':[item[0] for item in con.execute(f'DESCRIBE gold.{table}').fetchall()],
                            'bytes':path.stat().st_size, 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        manifest = {'origin':'Part 1 verified Gold star schema; no new analytical source data',
                    'source_assignment_commit':'87d5453',
                    'exported_at_utc':datetime.now(timezone.utc).isoformat(),
                    'source_grain':'One valid police-recorded personal-injury collision on a public road in Great Britain',
                    'scope':'Calendar year 2024', 'analytical_source':'Department for Transport collision extract',
                    'source_files':source_manifest,
                    'tables':entries, 'pk_fk_violations':int(checks.violations.sum()),
                    'note':'These are unchanged exports of Part 1 Gold tables, including fact load_id/load_date.'}
        (output / 'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
        print('Exported five unchanged Gold tables:',sum(item['bytes'] for item in entries),'bytes')
    finally:
        con.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rebuild',action='store_true',help='Rebuild with the Part 1 pipeline and downloads before export')
    export_gold(parser.parse_args().rebuild)
