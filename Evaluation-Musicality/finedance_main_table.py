"""FineDance main table: Real dance, MACE-Dance (released) and MMC-Dance (ours = critic v5 + gain).

Columns: FID_k, FID_g, DIV_k, DIV_g, BAS (authors' code, MACE Table 2 protocol) + FSR, Lock (BPL), Loud (IMC), all ours.
Every cell is computed from the generated samples (FineDance test, 84 slices, 19 songs): seed 1 (the first sample per slice;
default) or the 10-seed mean (--tenseed). Real dance has no seed.
Marks: bold = best, underline = second best, over the two model rows.

    python3 finedance_main_table.py            # seed 1 -> results/finedance_main_table.{json,md}
    python3 finedance_main_table.py --tenseed  # 10-seed means -> results/finedance_main_table_10seed.{json,md}
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')

SEED1 = '--tenseed' not in sys.argv
COLS = ['FID_k', 'FID_g', 'FSR', 'DIV_k', 'DIV_g', 'BAS', 'Lock', 'Loud']
UP = {'FID_k': False, 'FID_g': False, 'FSR': False, 'DIV_k': True, 'DIV_g': True, 'BAS': True, 'Lock': True, 'Loud': True}
ORDER = ['Real dance', 'MACE-Dance', 'MMC-Dance (ours)']
# result keys per row in each of our result files
KEYS = {
    'Real dance': dict(am='real', lock='Real dance', loud='Real dance', fsr='real'),
    'MACE-Dance': dict(am='mace_test', lock='MACE released', loud='MACE released', fsr='released'),
    'MMC-Dance (ours)': dict(am='mace_test_mask2s_criticv5_s0.003_foot10_frz_gain10',
                             lock='Ours critic v5 + gain', loud='Ours critic v5 + gain', fsr='gain'),
}


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        sys.exit(f'missing {p}: generate it first (see the README for the order: generate samples, evaluate, make tables)')
    return json.load(open(p))


def build():
    am = {**load('authors_metrics_baselines.json'), **load('authors_metrics_gain10.json')}
    if SEED1:
        lock = load('lock_models_finedance_1seed_rescaled_seed1.json')['results']
        loud = load('loud_models_finedance_seed1_main.json')['results']
        fsr = {**load('fsr_table.json')['finedance'], **load('fsr_table_seed1.json')['finedance']}
        src = 'seed 1'
    else:
        lock = load('lock_models_finedance_10seed_rescaled_main.json')['results']
        loud = load('loud_models_10seed.json')['results']
        fsr = {**load('fsr_table.json')['finedance'], **load('fsr_table_gain10.json')['finedance']}
        src = '10-seed'

    def amv(key, m):   # authors' metric: seed 1 = first of the stored runs (the real row has a single value)
        return am[key][m]['runs'][0] if SEED1 else am[key][m]['mean']
    rows = {}
    for row, k in KEYS.items():
        ours = {
            'FID_k': amv(k['am'], 'FID_k'), 'FID_g': amv(k['am'], 'FID_g'),
            'FSR': fsr[k['fsr']]['FSR_pct'], 'DIV_k': amv(k['am'], 'Div_k'),
            'DIV_g': amv(k['am'], 'Div_g'), 'BAS': amv(k['am'], 'BAS'),
            'Lock': lock[k['lock']]['r_own'], 'Loud': loud[k['loud']]['r_own'],
        }
        rows[row] = {c: {'v': ours[c], 'src': src} for c in COLS}
        rows[row]['_our_FSR_pct'] = ours['FSR']
    return {r: rows[r] for r in ORDER}


def fmt(c, v):
    if c in ('FID_k', 'FID_g', 'DIV_k', 'DIV_g'):
        return f'{v:.2f}'
    if c == 'FSR':
        return f'{v:.1f}'
    return f'{v:.3f}'


def table_lines(rows, cols=None):
    """Markdown table lines; bold/underline over the non-real rows."""
    cols = cols or COLS
    models = [r for r in rows if r != 'Real dance']
    best, second = {}, {}
    for c in cols:
        vals = sorted({round(rows[r][c]['v'], 6) for r in models}, reverse=UP[c])
        best[c] = {r for r in models if round(rows[r][c]['v'], 6) == vals[0]}
        second[c] = {r for r in models if len(vals) > 1 and round(rows[r][c]['v'], 6) == vals[1]}
    arrows = {c: ('↑' if UP[c] else '↓') for c in cols}
    out = ['| Model | ' + ' | '.join(f'{c} {arrows[c]}' for c in cols) + ' |', '|---|' + '---:|' * len(cols)]
    for r, vals in rows.items():
        cells = []
        for c in cols:
            if r == 'Real dance' and c in ('FID_k', 'FID_g'):
                cells.append('–')
                continue
            s = fmt(c, vals[c]['v'])
            if r in best[c]:
                s = f'**{s}**'
            elif r in second[c]:
                s = f'<u>{s}</u>'
            cells.append(s)
        out.append(f'| {r} | ' + ' | '.join(cells) + ' |')
    return out


def markdown(rows):
    out = table_lines(rows)
    out.append('')
    out.append('Bold = best, underline = second best among the model rows (Real dance excluded). All cells are computed from '
               f'our samples ({"seed 1, first sample per slice" if SEED1 else "10-seed mean; FSR pooled over the 10 seeds"}). '
               'FSR (%) is the foot-skating ratio of fsr_table.py, computed on the generated joints of every row '
               '(84 slices; real test dance for Real dance).')
    return '\n'.join(out)


if __name__ == '__main__':
    rows = build()
    tag = '' if SEED1 else '_10seed'
    json.dump(rows, open(os.path.join(R, f'finedance_main_table{tag}.json'), 'w'), indent=1)
    md = markdown(rows)
    open(os.path.join(R, f'finedance_main_table{tag}.md'), 'w').write(md + '\n')
    print(md)
