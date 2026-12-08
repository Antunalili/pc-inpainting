'''Side-by-side report for instruction 14 (5-layer PC, group A vs group B).'''
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'

# Reference for the depth comparison: the TWO-layer baseline, not a three-layer
# run.  There is no three-layer experiment in this repo.  The old constant
# 0.8696 was that run's *best* point (step 6700), recorded one eval before it
# crashed at step 7100; the honest yardstick is its tail median.
REF_2L_JSON = HERE.parent / 'pc2l' / 'results' / 'two_layer_T400_s0.json'
# Last-20 median of the two-layer run with the step-7100 crash point removed.
# The JSON keeps the same median *with* the crash point included (0.8544); the
# per-step history is not persisted, so the crash-free value is a constant
# taken from results/two_layer_T400_s0_report.txt.
REF_2L_EXCL_CRASH = 0.8532


def ref_two_layer():
    note = 'two-layer baseline, last-20 median excl. crash point'
    try:
        with open(REF_2L_JSON, encoding='utf-8') as fh:
            r = json.load(fh)
        note += ' (json %.4f incl. crash)' % r['test_r2_med']
    except (OSError, KeyError, ValueError):
        note += ' (json unavailable)'
    return REF_2L_EXCL_CRASH, note


REF_2L, REF_2L_NOTE = ref_two_layer()


def load(tag):
    p = OUT / ('deep5_%s.json' % tag)
    if not p.exists():
        return None
    with open(p, encoding='utf-8') as fh:
        return json.load(fh)


def shares(v):
    tot = sum(v)
    return [x / tot for x in v] if tot > 0 else [0.0] * len(v)


def shape(v):
    if v[0] == max(v):
        return 'monotone (e1 largest)'
    i = v.index(max(v))
    if i == len(v) - 1:
        return 'monotone (eL largest)'
    lo = min(v[1:-1])
    if v[i] > 2.0 * lo:
        return 'U-shaped (max at layer %d)' % (i + 1)
    return 'flat / no clear shape'


def main():
    tags = sys.argv[1:] or ['A_T400_s0', 'B_T400_s0']
    R = {}
    for t in tags:
        r = load(t)
        if r is None:
            print('missing %s' % t)
        R[t] = r
    for t, r in R.items():
        if r is None:
            continue
        print('=' * 74)
        print('%s   group %s   meta-PE %s   norm %s   %d/%d steps   %s'
              % (t, r['group'], 'on' if r['meta_pe'] else 'off',
                 'on' if r['normalise'] else 'off', r['steps_run'],
                 r['steps_requested'], r['stop_reason']))
        print('--- the eight numbers ---')
        print('1) test  R^2 tail-median   %.4f   (final %.4f, best %.4f @ %d)'
              % (r['test_r2_tail_med'], r['test_r2_final'],
                 r['best_test_r2'], r['best_test_step']))
        print('   train R^2 tail-median   %.4f' % r['train_r2_tail_med'])
        print('2) e share (own objective) ' + ' : '.join('%.3f' % x
                                                        for x in r['e_shares']))
        if 'e_std_shares' in r:
            print('   e share (plain-E probe) ' + ' : '.join('%.3f' % x
                                                          for x in r['e_std_shares']))
        print('3) sigma_max pre-norm      ' + ' / '.join('%.2f' % x
                                                        for x in r['sigma_pre_final']))
        print('   its product              %.2f' % r['sigma_pre_product'])
        print('   at step100 / last-20mean ' + ' '.join('%.2f' % x for x in r['sigma_pre_first'])
              + '   |   ' + ' '.join('%.2f' % x for x in r['sigma_pre_mean_last20']))
        print('4) crash                   ' + (r['crash'] if r['crash']
                                                else 'no (ran %d steps)' % r['steps_run']))
        print('5) M1 %.4f -> M2 %.4f  diff %+.4f  %s'
              % (r['M1'], r['M2'], r['M2_minus_M1'],
                 'CONVERGED' if r['converged'] else 'NOT converged'))
        print('6) J monotone in settling rises %d, worst rel %.1e, '
              'J %.2e -> %.2e, ||r||/||d|| %.1e'
              % (r['trace_jmono']['n_rises'], r['trace_jmono']['worst_rel_rise'],
                 r['trace_jmono']['start'], r['trace_jmono']['end'],
                 r['trace_ratio_final']))
        print('7) wall time               %.1f s (%.0f ms/step)'
              % (r['elapsed_s'], 1000.0 * r['elapsed_s'] / max(r['steps_run'], 1)))
        print('8) samples / param         train %.2f, test %.2f'
              % (r['samples_per_param']['train'], r['samples_per_param']['test']))
        print('   ||W||_2 final            ' + ' / '.join('%.3f' % x
                                                         for x in r['norms2_final']))
        print('   max|W| final / peak      %.3f / %.3f' % (r['wmax_final'], r['wmax_peak']))

    if len([r for r in R.values() if r]) == 2:
        A = R[tags[0]]
        B = R[tags[1]]
        print('=' * 74)
        print('ABLATION (the real acceptance test)')
        d = B['test_r2_tail_med'] - A['test_r2_tail_med']
        print('  test  R^2   A %.4f   B %.4f   B-A %+.4f' % (A['test_r2_tail_med'], B['test_r2_tail_med'], d))
        print('  train R^2   A %.4f   B %.4f   B-A %+.4f' % (A['train_r2_tail_med'], B['train_r2_tail_med'], B['train_r2_tail_med'] - A['train_r2_tail_med']))
        if d > 0.05:
            print('  verdict: B clearly better -> meta-PE plausibly helps')
        elif d > 0.01:
            print('  verdict: B marginally better -> weak evidence')
        else:
            print('  verdict: B not better than A -> the combination is not supported')
        print()
        print('QUESTION 1: error distribution U-shaped or monotone?')
        for t, r in R.items():
            v = r.get('e_std_shares', r['e_shares'])
            print('  %s plain-E probe: %s   [%s]'
                  % (t, ' : '.join('%.3f' % x for x in v), shape(v)))
            print('  %s own objective: %s   [%s]'
                  % (t, ' : '.join('%.3f' % x for x in r['e_shares']),
                     shape(r['e_shares'])))
        print()
        print('QUESTION 2: 5-layer vs the 2-layer baseline (%.4f, %s)'
            % (REF_2L, REF_2L_NOTE))
        for t, r in R.items():
            g = r['test_r2_tail_med']
            print('  %s %.4f  -> %s than 2-layer'
                % (t, g, 'HIGHER' if g > REF_2L else 'LOWER'))
        print()
        print('BRANCH CHECKS')
        for t, r in R.items():
            print('  %s converged=%s  R^2<0.70=%s'
                  % (t, r['converged'], r['test_r2_tail_med'] < 0.70))


if __name__ == '__main__':
    main()
