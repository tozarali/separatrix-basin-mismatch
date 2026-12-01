"""Compare frozen predictions with a completed copy of the study CSV."""

import argparse
import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

from .snapshots import PREDICTIONS, PREDICTIONS_SHA256, STUDY_AT_CAPTURE, STUDY_SHA256, read_rows


PARAMETERS = ('eps', 'c', 'h', 'theta', 'R')
CHECKS = ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7')
SETTINGS = ('mc_power', 'reps', 'nlines', 'nseed')
TRACE_FIELDS = ('trace_v', 'trace_h', 'c4_trace_v_1000', 'c4_trace_h_1000',
                'bad_lines', 'c4_bad_lines', 'c3_delta', 'c4_delta',
                'endpoint_unresolved_ref', 'endpoint_unresolved_disc',
                'c4_endpoint_unresolved_ref', 'c4_endpoint_unresolved_disc')
FIELDS = PARAMETERS + ('visible_at_capture', 'prediction_provenance', 'common_h_support',
                       'pred_first_order', 'trace_estimate', 'trace_estimate_basis',
                       'theory_minus_trace', 'theory_over_trace', 'theory_minus_trace_over_h2',
                       'theory_minus_c4_trace_v_1000') + TRACE_FIELDS + (
                       'mc_mean', 'mc_sd', 'mc_se', 'mc_unresolved_ref', 'mc_unresolved_disc',
                       'mc_unresolved', 'z', 'flag', 'error') + CHECKS + ('exclusion_reason',)
SUMMARY_FIELDS = ('h', 'observed', 'accepted', 'excluded', 'n_common', 'n_common_positive_trace',
                  'ratio_mean_common', 'ratio_sd_common', 'max_abs_delta_common')


def cell(row):
    return tuple(float(row[name]) for name in PARAMETERS)


def theta_group(case):
    eps, c, h, _, radius = case
    return eps, c, h, radius


def find_case(row, candidates):
    case = cell(row)
    matches = [candidate for candidate in candidates[theta_group(case)]
               if isclose(case[3], candidate[3], rel_tol=0, abs_tol=1e-10)]
    if len(matches) != 1:
        raise ValueError(f'expected one frozen prediction for {case}, found {len(matches)}')
    return matches[0]


def comparable_cell(case):
    eps, c, _, theta, radius = case
    return eps, c, theta, radius


def finite_fields(row, names):
    return all(row.get(name) and isfinite(float(row[name])) for name in names)


def exclusion_reason(row):
    reasons = []
    if row['flag'] != 'OK':
        reasons.append(f"flag={row['flag']}")
    for check in CHECKS:
        expected = 'N/A' if check == 'C7' and float(row['eps']) != 0 else 'PASS'
        if row.get(check) != expected:
            reasons.append(f"{check}={row.get(check) or 'missing'}")
    if not finite_fields(row, ('trace_v', 'trace_h', 'mc_mean', 'mc_se')):
        reasons.append('missing/non-finite baseline estimate')
    if row['bad_lines'] != '0':
        reasons.append('baseline sections invalid or missing')
    return ', '.join(reasons)


def estimate_trace(row):
    dense_valid = row.get('c4_bad_lines') == '0'
    if dense_valid and finite_fields(row, ('c4_trace_v_1000', 'c4_trace_h_1000')):
        return mean(float(row[name]) for name in ('c4_trace_v_1000', 'c4_trace_h_1000')), 'v1000+h1000'
    if row['bad_lines'] == '0' and finite_fields(row, ('trace_v', 'trace_h')):
        if dense_valid and finite_fields(row, ('c4_trace_v_1000',)):
            return mean(float(row[name]) for name in ('c4_trace_v_1000', 'trace_h')), 'v1000+h_baseline'
        return mean(float(row[name]) for name in ('trace_v', 'trace_h')), 'v_baseline+h_baseline'
    return None, ''


def compare(study):
    predictions = {cell(row): float(row['pred_first_order'])
                   for row in read_rows(PREDICTIONS, PREDICTIONS_SHA256)}
    candidates = defaultdict(list)
    for case in predictions:
        candidates[theta_group(case)].append(case)
    captured = {find_case(row, candidates)
                for row in read_rows(STUDY_AT_CAPTURE, STUDY_SHA256) if row['mode'] == 'study'}
    study_rows = [row for row in read_rows(study) if row['mode'] == 'study']
    if len({tuple(row[name] for name in SETTINGS) for row in study_rows}) > 1:
        raise ValueError('use a CSV with a single Sobol budget, section count, and seed count')
    accepted_by_step = {case[2]: set() for case in predictions}
    accepted, excluded = [], []
    seen = set()
    for row in study_rows:
        case = find_case(row, candidates)
        if case in seen:
            raise ValueError(f'duplicate study case {case}')
        seen.add(case)
        eps, c, h, _, _ = case
        if eps == 0 and c <= 0.15:
            provenance = 'retrospective_reported_regime'
        elif case in captured:
            provenance = 'visible_at_capture'
        else:
            provenance = 'absent_at_capture'
        estimate, basis = estimate_trace(row)
        prediction = predictions[case]
        delta = prediction - estimate if estimate is not None else None
        dense_delta = (prediction - float(row['c4_trace_v_1000'])
                       if row.get('c4_bad_lines') == '0' and finite_fields(row, ('c4_trace_v_1000',)) else '')
        reason = exclusion_reason(row)
        comparison = {**row, **dict(zip(PARAMETERS, case)), 'visible_at_capture': case in captured,
                      'prediction_provenance': provenance, 'common_h_support': False,
                      'pred_first_order': prediction, 'trace_estimate': estimate,
                      'trace_estimate_basis': basis, 'theory_minus_trace': delta,
                      'theory_over_trace': prediction / estimate if estimate and estimate > 0 else None,
                      'theory_minus_trace_over_h2': delta / h**2 if delta is not None else None,
                      'theory_minus_c4_trace_v_1000': dense_delta, 'exclusion_reason': reason}
        if reason:
            excluded.append(comparison)
        else:
            accepted.append(comparison)
            accepted_by_step[h].add(comparable_cell(case))
    common = set.intersection(*accepted_by_step.values())
    for row in accepted:
        row['common_h_support'] = comparable_cell(cell(row)) in common
    return accepted, excluded, sorted(accepted_by_step)


def summaries(accepted, excluded, steps):
    zero_trace_cells = {comparable_cell(cell(row)) for row in accepted
                        if row['common_h_support'] and row['theory_over_trace'] is None}
    rows = []
    for h in steps:
        all_accepted = [row for row in accepted if row['h'] == h]
        all_excluded = [row for row in excluded if row['h'] == h]
        common = [row for row in all_accepted if row['common_h_support']]
        ratios = [row['theory_over_trace'] for row in common
                  if comparable_cell(cell(row)) not in zero_trace_cells]
        rows.append(dict(h=h, observed=len(all_accepted) + len(all_excluded), accepted=len(all_accepted),
                         excluded=len(all_excluded), n_common=len(common), n_common_positive_trace=len(ratios),
                         ratio_mean_common=mean(ratios) if ratios else None,
                         ratio_sd_common=stdev(ratios) if len(ratios) >= 2 else None,
                         max_abs_delta_common=max((abs(row['theory_minus_trace']) for row in common), default=None)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    excluded_path = output.with_stem(output.stem + '_excluded')
    summary_path = output.with_stem(output.stem + '_by_h')
    try:
        accepted, excluded, steps = compare(args.study)
        summary = summaries(accepted, excluded, steps)
        for path in (output, excluded_path, summary_path):
            if path.exists():
                raise FileExistsError(f'output already exists: {path}')
        for path, fields, rows in ((output, FIELDS, accepted), (excluded_path, FIELDS, excluded),
                                   (summary_path, SUMMARY_FIELDS, summary)):
            with path.open('x', encoding='utf-8', newline='') as target:
                writer = csv.DictWriter(target, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.error(str(exc))

    for row in summary:
        ratio = row['ratio_mean_common']
        shown = f'{ratio:.6g}' if ratio is not None else 'NA'
        print(f"h={row['h']:g}  accepted={row['accepted']}  excluded={row['excluded']}  "
              f"common={row['n_common']}  ratio_mean_common={shown}")


if __name__ == '__main__':
    main()
