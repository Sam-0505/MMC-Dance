"""Metric validity table on real dance: Delta = r(own music) - r(wrong music), per dataset and metric.

Reads the real-dance rows of loud_models_10seed.json (FineDance), loud_models_motorica_3seed.json,
lock_models_{finedance_10seed,motorica_3seed}_{rescaled,raw}.json and validity_real_aist.json.
q = Benjamini-Hochberg over the PRIMARY tests of the table (Loud and Lock with the rescaled null, every dataset row);
the raw-null Lock rows (the raw null credits following the tempo) are a diagnostic: kept in validity_table.json, not in the .md.

    python3 Evaluation-Musicality/validity_table.py

Also writes separate paper tables (Markdown and LaTeX): validity_table_real
(real dance on three datasets) and validity_table_finedance (real vs MACE).
validity_table_paper combines those two tables; diagnostic outputs retain raw-null rows.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: json.load(open(os.path.join(HERE, 'results', f)))  # noqa: E731


def bh(p):
    n = len(p)
    order = sorted(range(n), key=lambda i: p[i])
    q, prev = [0.0] * n, 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def row(r):
    return {k: r[k] for k in ('r_own', 'r_wrong', 'delta', 'delta_ci', 'n_pos', 'n', 'p_perm', 'p_wilcoxon')}


# older beat metrics (beat_suite.py), tempo-matched null; sign-flip two-sided in the files -> one-sided below
BS = {'FineDance': ('beat_suite_finedance_tempo_null.json', 'real', 'tempo'),
      'Motorica': ('beat_suite_motorica_3seed.json', 'real', 'tempo'),
      'AIST++ (basic + advanced, same BPM)': ('beat_suite_aist.json', 'real', 'same_bpm')}
# PopDanceSet is not in the table: its 3D is monocular HybrIK estimation, not mocap / multi-view (results kept in the json files)
aist = R('validity_real_aist.json')['results']
fd_l, mo_l = R('loud_models_10seed.json')['results']['Real dance'], R('loud_models_motorica_3seed.json')['results']['Real dance']
fd_k = {k: R(f'lock_models_finedance_10seed_{k}.json')['results']['Real dance'] for k in ('rescaled', 'raw')}
mo_k = {k: R(f'lock_models_motorica_3seed_{k}.json')['results']['Real dance'] for k in ('rescaled', 'raw')}

DATASETS = [  # label, unit, trim, Loud, Lock rescaled, Lock raw
    ('FineDance', '19 songs', '4 s', fd_l, fd_k['rescaled'], fd_k['raw']),
    ('Motorica', '52 pieces', '4 s', mo_l, mo_k['rescaled'], mo_k['raw']),
    ('AIST++', '70 pieces', '1/4 s', aist['pooled']['Loud'], aist['pooled']['Lock rescaled'], aist['pooled']['Lock raw']),
]
rows = []
for name, unit, trim, loud, lock, raw in DATASETS:
    for metric, r, primary in (('Loud', loud, True), ('Lock', lock, True), ('Lock, raw null', raw, False)):
        rows.append({'dataset': name, 'unit': unit, 'trim': trim, 'metric': metric, 'primary': primary, **row(r)})
prim = [r for r in rows if r['primary']]
for r, q in zip(prim, bh([r['p_perm'] for r in prim])):
    r['q'] = q
ref = []
for ds, (f, lab, nl) in BS.items():
    j = R(f)
    t = j['table'][lab]
    for m, mname in (('BAS', 'BAS'), ('PLV', 'Event PLV')):
        d, p2 = t[f'{m}_delta_{nl}'], t[f'{m}_delta_{nl}_p']
        ref.append({'dataset': ds, 'metric': mname, 'r_own': t[m], 'delta': d, 'pos': t[f'{m}_delta_{nl}_pos'],
                    'p_perm': p2 / 2 if d > 0 else 1 - p2 / 2, 'n_groups': j['n_groups']})


def fmt_p(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


MD_ROWS = [r for r in rows if r['primary']]   # raw-null Lock rows stay in the json only (diagnostic)
lines = ['| Dataset (unit) | Metric | r own | r wrong | Δ [95% CI] | Δ>0 | p | q |', '|---|---|---:|---:|---:|---:|---:|---:|']
for r in MD_ROWS:
    q = fmt_p(r['q']) if 'q' in r else '–'
    lines.append(f"| {r['dataset']} ({r['unit']}{', trim ' + r['trim'] if r['metric'] != 'Loud' else ''}) | {r['metric']} | "
                 f"{r['r_own']:.3f} | {r['r_wrong']:.3f} | {r['delta']:+.3f} [{r['delta_ci'][0]:+.3f}, {r['delta_ci'][1]:+.3f}] | "
                 f"{r['n_pos']}/{r['n']} | {fmt_p(r['p_perm'])} | {q} |")
lines += ['', 'Reference: older beat metrics, tempo-matched null (one-sided p from the two-sided sign-flip; no CI, no q)', '',
          '| Dataset | Metric | score | Δ | Δ>0 | p |', '|---|---|---:|---:|---:|---:|']
for r in ref:
    lines.append(f"| {r['dataset']} ({r['n_groups']} groups) | {r['metric']} | {r['r_own']:.3f} | {r['delta']:+.3f} | "
                 f"{r['pos']} | {fmt_p(r['p_perm'])} |")
md = '\n'.join(lines)
with open(os.path.join(HERE, 'results', 'validity_table.md'), 'w') as f:
    f.write(md + '\n')
with open(os.path.join(HERE, 'results', 'validity_table.json'), 'w') as f:
    json.dump({'rows': rows, 'reference_beat_metrics': ref, 'q': 'BH over the primary tests (Loud, Lock rescaled) of all dataset rows'}, f, indent=1)
print(md)


# ---------------------------------------------------------------- paper layouts: validation and model diagnosis
mace = {'Loud': R('loud_models_10seed.json')['results']['MACE released'],
        'Lock': R('lock_models_finedance_10seed_rescaled.json')['results']['MACE released']}
SECTIONS = [('Beat-Phase Locking (BPL)', 'Lock', lambda d: d[4]), ('Intensity--Motion Coupling (IMC)', 'Loud', lambda d: d[3])]


def p4(p):
    return f'{max(p, 1e-4):.4f}'   # 10,000 permutations: the smallest reportable p is 0.0001


def cells(r):
    return [f"{r['r_own']:.3f}", f"{r['r_wrong']:.3f}", f"{r['delta']:+.3f}",
            f"[{r['delta_ci'][0]:+.3f}, {r['delta_ci'][1]:+.3f}]", p4(r['p_perm']), 'Yes' if r['p_perm'] < 0.05 else 'No']


COMMON_CAPTION = (
    r'Original and mismatched scores are averaged over evaluation units; $\Delta$ is their paired difference '
    r'with a 95\% unit-bootstrap confidence interval. $p$ is the unadjusted one-sided sign-flip permutation '
    r'value for $\Delta>0$ (10,000 permutations). \textbf{Advantage detected?}: \textbf{Yes} for $p<0.05$, '
    r'\textbf{No} for $p\geq0.05$ (insufficient evidence of an advantage). '
    r'BPL uses mean-tempo-rescaled mismatched beat grids.'
)


def paper_table(first_column, panels, caption, label):
    """Render one complete float and its Markdown companion from saved results."""
    head = [first_column, 'Original', 'Mismatched', 'Δ', '95% CI', 'p', 'Advantage detected?']
    md = ['| ' + ' | '.join(head) + ' |', '|---|---:|---:|---:|---:|---:|:---:|']
    tex = [r'\begin{table*}[t]', r'    \centering',
           r'    \caption{' + caption + '}', r'    \label{' + label + '}',
           r'    \begin{tabular}{lrrrrrc}', r'        \toprule',
           first_column + r' & Original & Mismatched & $\Delta$ & 95\% CI & $p$ & \shortstack{Advantage\\detected?} \\']
    for section, entries in panels:
        md.append('| **' + section.replace('--', '–') + '** | | | | | | |')
        tex += [r'        \midrule', r'        \multicolumn{7}{l}{\textbf{' + section + r'}} \\']
        for name, result in entries:
            c = cells(result)
            md.append('| ' + name + ' | ' + ' | '.join(c) + ' |')
            tc = [c[0], c[1], '$' + c[2] + '$', '$' + c[3].replace(', ', r',\,') + '$', c[4], c[5]]
            tex.append('        ' + name + ' & ' + ' & '.join(tc) + r' \\')
    tex += [r'        \bottomrule', r'    \end{tabular}', r'\end{table*}']
    return '\n'.join(md) + '\n', '\n'.join(tex) + '\n'


real_panels = [(sec, [(d[0].replace(' (clips >= 16 s)', ''), pick(d)) for d in DATASETS])
               for sec, _, pick in SECTIONS]
fd_panels = [(sec, [('Real Dance', pick(DATASETS[0])), ('MACE-Dance', mace[metric])])
             for sec, metric, pick in SECTIONS]
real_caption = (
    r'Music specificity of real dance across three datasets. Units are 19 FineDance songs, 52 Motorica music pieces, '
    r'70 AIST++ evaluation groups (60 basic and 10 advanced). '
    + COMMON_CAPTION
    + r' For BPL, each clip is trimmed by four seconds at each end, except AIST++ basic dances, which use one second. '
    r'AIST++ groups are defined by music piece and choreography subset.'
)
fd_caption = (
    r'Music specificity of real dance and released MACE-Dance on FineDance. Both sources use the same mismatched '
    r'music, with ten generated samples per clip for MACE-Dance and aggregation over 19 songs. '
    + COMMON_CAPTION
    + r' BPL trims four seconds at each end.'
)
tables = [
    ('validity_table_real', 'Real dance across three datasets', real_panels, real_caption, 'tab:coupling_validation'),
    ('validity_table_finedance', 'Real Dance vs. MACE-Dance on FineDance', fd_panels, fd_caption, 'tab:coupling_finedance'),
]
combined_md, combined_tex = [], []
for stem, title, panels, caption, label in tables:
    md_table, tex_table = paper_table('Dataset' if stem.endswith('_real') else 'Motion source', panels, caption, label)
    note = ('Original = own music; Mismatched = mean over three tempo-matched other pieces; '
            'Δ = Original − Mismatched. p is the unadjusted one-sided sign-flip permutation value '
            '(10,000 permutations). Yes: p < 0.05; No: p ≥ 0.05, insufficient evidence of an advantage. '
            'BPL uses mean-tempo-rescaled mismatched grids. ')
    note += ('Units: 19 FineDance songs, 52 Motorica pieces, 70 AIST++ evaluation groups (60 basic and 10 advanced). '
             'BPL trims four seconds at each end except AIST++ basic dances, which use one second. '
             'AIST++ groups are defined by music piece and choreography subset.' if stem.endswith('_real')
             else 'FineDance only: 19 songs, Real Dance first, MACE-Dance second; ten generated samples per clip. '
             'BPL trims four seconds at each end.')
    md_text = '# ' + title + '\n\n' + md_table + '\n' + note + '\n'
    with open(os.path.join(HERE, 'results', stem + '.md'), 'w') as f:
        f.write(md_text)
    with open(os.path.join(HERE, 'results', stem + '.tex'), 'w') as f:
        f.write(tex_table)
    combined_md.append(md_text)
    combined_tex.append(tex_table)
    print(md_text)
with open(os.path.join(HERE, 'results', 'validity_table_paper.md'), 'w') as f:
    f.write('\n'.join(combined_md))
with open(os.path.join(HERE, 'results', 'validity_table_paper.tex'), 'w') as f:
    f.write('\n'.join(combined_tex))
