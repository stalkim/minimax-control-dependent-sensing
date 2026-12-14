"""Reproduce the two archived experiments or evaluate the saved trajectories."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'experiments' / 'sensing_mujoco'
NOMINAL = 'run_vector_v2_20260923'
OBSERVER = 'run_floor_v1_20260923'


def run(script, *args, log):
    start = time.monotonic()
    with log.open('w') as stream:
        subprocess.run([sys.executable, str(script), *map(str, args)], cwd=ROOT, check=True,
                       stdout=stream, env={**os.environ, 'MUJOCO_GL': 'disable', 'MPLBACKEND':'Agg',
                                           'MPLCONFIGDIR': str(log.parent / 'mplcache'),
                                           'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})
    print(f'{script.name} completed in {time.monotonic()-start:.1f} s', flush=True)


def full(out):
    # Use absolute admission paths so the frozen auditors can resolve this output from any directory.
    a1, a2 = out / 'cyclic_design', out / 'observer_design'
    results=out/'results'
    results.mkdir()
    n, o = results / NOMINAL, results / OBSERVER
    run(BASE/'admit_vector.py', '--output', a1, log=out/'admit_vector.log')
    run(BASE/'run.py', '--admission', a1/'admission.json', '--output', n, log=out/'run_vector.log')
    run(BASE/'admit_floor.py', '--reference', n/'manifest.json', '--output', a2, log=out/'admit_floor.log')
    run(BASE/'run_floor.py', '--admission', a2/'admission.json', '--output', o, log=out/'run_floor.log')
    for folder, count in [(n,1944),(o,1098)]:
        m = json.loads((folder/'manifest.json').read_text())
        assert (m['status'],m['completed_cases'],m['failures']) == ('COMPLETED',count,0), folder
    return n,o


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['full','saved'])
    p.add_argument('--output', type=Path, required=True, help='fresh directory for generated files')
    args=p.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    if args.action=='full':
        n,o=full(out)
    else:
        n,o=(BASE/'results'/name for name in (NOMINAL,OBSERVER))
    run(BASE/'audit_run.py','--run',n,'--output',out/'cyclic_audit.json',log=out/'audit_run.log')
    run(BASE/'audit_floor.py',o,log=out/'observer_audit.json')
    review_base = out if args.action=='full' else BASE
    if args.action=='full':
        run(ROOT/'compare_runs.py','--archived',BASE/'results','--rerun',out/'results',
            '--output',out/'run_comparison.json',log=out/'compare.log')
        # The review script imports the same archived matrix-map routines for either input directory.
        from shutil import copyfile
        for name in ('floor.py','vector_cyclic.py','cyclic.py'):
            copyfile(BASE/name,review_base/name)
    run(ROOT/'design_tables.py','--base',out if args.action=='full' else BASE/'results',
        '--output',out/'design_tables',log=out/'design_tables.log')
    run(ROOT/'review_numeric.py','--base',review_base,'--output',out/'review_numeric.json',log=out/'review_numeric.log')
    run(ROOT/'review_figures.py','--base',review_base,'--output',out/'figures',log=out/'figures.log')
    run(ROOT/'sensitivity.py','--results',n.parent,'--output',out/'sensitivity.json',log=out/'sensitivity.log')


if __name__=='__main__':
    main()
