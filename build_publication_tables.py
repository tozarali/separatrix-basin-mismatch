"""Rebuild the manuscript's two evidence tables from the archived inputs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from theory.snapshots import read_rows
from theory.theory_check import cell, compare


def index(path):
    rows = read_rows(path)
    indexed = {cell(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'duplicate cells in {path}')
    return indexed


def build_tables(data):
    accepted, excluded, _ = compare(data / 'study_completed.csv')
    dense = index(data / 'c4_followup.csv')
    sobol = index(data / 'c5_followup_p18.csv')
    if len(accepted) + len(excluded) != 660:
        raise ValueError('expected the complete 660-cell study')
    if dense.keys() != {cell(r) for r in excluded if r['C4'] == 'FAIL'}:
        raise ValueError('dense follow-up cells differ from baseline C4 failures')
    if sobol.keys() != {cell(r) for r in excluded if r['C5'] == 'FAIL'}:
        raise ValueError('expanded Sobol cells differ from baseline C5 failures')

    cases = []
    grouped = defaultdict(list)
    for row in sorted(accepted + excluded, key=cell):
        key = cell(row)
        eps, c, h, theta, radius = key
        refined = dense.get(key)
        mc = sobol.get(key, row)
        if refined is not None:
            if refined['dense_trace_check'] != 'PASS':
                raise ValueError(f'dense follow-up failed for {key}')
            source = '2500_section_followup'
            v, horizontal = (float(refined[f'trace_{axis}_2500']) for axis in 'vh')
        else:
            if mc['flag'] != 'OK':
                raise ValueError(f'checks failed for {key}')
            source = 'sobol_power18_followup' if key in sobol else 'baseline'
            v, horizontal = (float(row[f'c4_trace_{axis}_1000']) for axis in 'vh')
        trace = (v + horizontal) / 2
        prediction = float(row['pred_first_order'])
        mc_mean, mc_se = float(mc['mc_mean']), float(mc['mc_se'])
        case = dict(
            eps=eps, c=c, h=h, theta=theta, R=radius, evidence=source,
            prediction_provenance=row['prediction_provenance'], baseline_flag=row['flag'],
            original_C3=row['C3'], original_C4=row['C4'], original_C5=row['C5'],
            followup_trace_check=refined['dense_trace_check'] if refined else '',
            followup_C5=mc['C5'] if key in sobol else '', trace_nlines=2500 if refined else 1000,
            trace_v=v, trace_h=horizontal, trace_mean=trace, trace_axis_gap=abs(v - horizontal),
            predicted=prediction, absolute_error=abs(prediction - trace),
            relative_abs_error=abs(prediction / trace - 1), mc_mean=mc_mean, mc_se=mc_se,
            mc_power=int(mc['mc_power']), mc_reps=int(mc['reps']), original_or_c5_followup_z=mc['z'],
            z_dense_diagnostic=(v - mc_mean) / mc_se,
        )
        cases.append(case)
        grouped[eps, c, h, radius].append(case)

    groups = []
    for (eps, c, h, radius), candidates in sorted(grouped.items()):
        if len(candidates) != (6 if eps == 0 else 5):
            raise ValueError(f'incomplete theta group {(eps, c, h, radius)}')
        prediction = min(candidates, key=lambda r: r['predicted'])
        best, runner = sorted(candidates, key=lambda r: r['trace_mean'])[:2]
        v = min(candidates, key=lambda r: r['trace_v'])
        horizontal = min(candidates, key=lambda r: r['trace_h'])
        dg = next(r for r in candidates if r['theta'] == 1)
        groups.append(dict(
            eps=eps, c=c, h=h, R=radius, theta_theory=prediction['theta'],
            theta_trace_mean=best['theta'], theta_trace_vertical=v['theta'],
            theta_trace_horizontal=horizontal['theta'], trace_at_theory_theta=prediction['trace_mean'],
            trace_minimum=best['trace_mean'], trace_at_theta_1=dg['trace_mean'],
            relative_loss_vs_grid_best=prediction['trace_mean'] / best['trace_mean'] - 1,
            reduction_vs_theta_1=1 - prediction['trace_mean'] / dg['trace_mean'],
            runner_up_theta=runner['theta'], runner_up_gap=runner['trace_mean'] - best['trace_mean'],
        ))
    return cases, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    data = Path(__file__).resolve().parent / 'results'
    tables = build_tables(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [args.output_dir / name for name in ('publication_evidence.csv', 'publication_theta_grid.csv')]
    if any(path.exists() for path in outputs):
        parser.error('choose an output folder without existing publication tables')
    for path, rows in zip(outputs, tables):
        with path.open('x', encoding='utf-8', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'{path}: {len(rows)} rows')


if __name__ == '__main__':
    main()
