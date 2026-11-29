"""Rebuild native Q3 targets from the local layout and verify frozen holdouts."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT/'Answer-Q3/scratch/ablation'
RESULTS = WORK/'rerun_results'
CACHE = WORK/'cache'
sys.path[:0] = [str(ROOT/'Answer-Q3/scripts'), str(ROOT/'Answer-Q2/scripts'),
                str(ROOT/'Answer-Q1/src/Q1/scripts')]
import common_q3 as c
import data_bridge_q3 as bridge
import fusion_q3 as b
import numpy as np
from data_io import read_xlsb_measurements
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'sensitivity_oof'))
from hgb_bins import enable
enable()


def upstream(path):
    group, name = path.split('/')[1], Path(path).name
    dirs = {'Q0': 'Answer-Q0/src/Q0', 'Q1': 'Answer-Q1/src/Q1', 'Q2': 'Answer-Q2'}
    return (ROOT / dirs[group] / 'results' / name).read_bytes()


def load_raw():
    out = {}
    for i in c.IDS:
        source, = (ROOT/'2026 APMCM Problem B/Data').glob(f'Attachment {i}. *.xlsb')
        number, heat, z, provenance = read_xlsb_measurements(source)
        assert number == i
        out[i] = dict(wl=z['wavelengths'],frames=z['intensity'],oxygen=z['cum_o2'],
                      gas=np.column_stack((z['co2'],z['co'])),sequence=z['sequence'],
                      group=heat[:2],source_sha256=provenance['source_sha256'])
    return out


def prepare():
    CACHE.mkdir(parents=True,exist_ok=True)
    RESULTS.mkdir(parents=True,exist_ok=True)
    bridge.upstream = upstream
    raw = load_raw()
    targets = c.build_fold_inner_targets(raw,bridge.OfflineAlignment(raw),bridge.load_contracts())
    counts = c.self_test_targets(targets)
    for h in c.IDS:
        data = {f'{i}_{key}':array for i in c.IDS for key,array in targets[h,i].items()
                if isinstance(array, np.ndarray)}
        b.s3.save_npz(CACHE/f'targets_{h}.npz', data)
    base = {str(i):b.NativeSpectrum(r['wl'],r['group']).batch(r['frames']) for i,r in raw.items()}
    b.s3.save_npz(CACHE/'base.npz',base)
    (RESULTS/'input_checks.json').write_text(json.dumps({
        'source_sha256': {i:r['source_sha256'] for i,r in raw.items()},
        'frozen_measured_counts':counts},indent=2))
    print('Verified frozen targets against the ten original workbooks', counts,flush=True)


if __name__ == '__main__':
    prepare()
