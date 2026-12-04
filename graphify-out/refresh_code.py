"""Incremental code-only refresh of this graph (graphify --update flow, no LLM).

Re-extracts changed/new code files under the scan root (.graphify_root) with the AST pass, merges them into
graph.json (keeping the semantic README/doc nodes of the full build), re-clusters, and carries each community's
existing name over to the new community with the largest node overlap. Doc/paper changes still need a full
`/graphify --update` in Claude Code.

    cd /home/sam0505/Documents/Code/MACE-Dance
    $(cat graphify-out/.graphify_python) graphify-out/refresh_code.py
"""
import json
from pathlib import Path

from graphify.analyze import god_nodes, suggest_questions, surprising_connections
from graphify.build import build_from_json, build_merge
from graphify.cli import _stamped_manifest_files
from graphify.cluster import cluster, score_all
from graphify.detect import detect_incremental, save_manifest
from graphify.export import to_json
from graphify.extract import extract
from graphify.report import generate

OUT = Path('graphify-out')
ROOT = Path(OUT.joinpath('.graphify_root').read_text(encoding='utf-8').strip())
CODE_ONLY = {'document', 'paper', 'image', 'video'}

inc = detect_incremental(ROOT)
changed, deleted = inc.get('new_files', {}), list(inc.get('deleted_files', []))
if any(changed.get(t) for t in CODE_ONLY):
    raise SystemExit('Docs/papers/images changed: run /graphify --update in Claude Code for the semantic pass.')
code = [Path(f) for f in changed.get('code', [])]
if not code and not deleted:
    raise SystemExit('No files changed since the last build.')
print(f'{len(code)} changed code file(s), {len(deleted)} deleted')

old = json.loads((OUT / 'graph.json').read_text(encoding='utf-8'))
old_comm = {}
for n in old['nodes']:
    old_comm.setdefault(n.get('community'), set()).add(n['id'])
old_labels = json.loads((OUT / '.graphify_labels.json').read_text(encoding='utf-8'))

new = extract(code, cache_root=ROOT) if code else {'nodes': [], 'edges': []}
G = build_merge([new], graph_path=str(OUT / 'graph.json'), prune_sources=deleted or None, root=str(ROOT),
                directed=False)
merged = {'nodes': [{'id': n, **d} for n, d in G.nodes(data=True)],
          'edges': [{**{k: v for k, v in d.items() if k not in ('_src', '_tgt', 'source', 'target')},
                     'source': d.get('_src', u), 'target': d.get('_tgt', v)} for u, v, d in G.edges(data=True)],
          'hyperedges': list(G.graph.get('hyperedges', [])), 'input_tokens': 0, 'output_tokens': 0}
G = build_from_json(merged, root=str(ROOT), directed=False)

communities = cluster(G)
cohesion = score_all(G, communities)
labels = {}
for cid, members in communities.items():
    best = max(old_comm.items(), key=lambda kv: len(kv[1] & set(members)), default=(None, set()))
    name = old_labels.get(str(best[0])) if best[1] & set(members) else None
    labels[cid] = name if name and name not in labels.values() else f'Community {cid}'
gods, surprises = god_nodes(G), surprising_connections(G, communities)
questions = suggest_questions(G, communities, labels)
if not to_json(G, communities, str(OUT / 'graph.json'), community_labels=labels):
    raise SystemExit('graphify refused to shrink graph.json (#479); rerun a full build with --force if intended.')
detection = {'files': inc.get('files', {}), 'total_files': sum(len(v) for v in inc.get('files', {}).values()),
             'total_words': inc.get('total_words', 0), 'skipped_sensitive': inc.get('skipped_sensitive', [])}
(OUT / 'GRAPH_REPORT.md').write_text(generate(G, communities, cohesion, labels, gods, surprises, detection,
                                              {'input': 0, 'output': 0}, str(ROOT), suggested_questions=questions),
                                     encoding='utf-8')
(OUT / '.graphify_labels.json').write_text(json.dumps({str(k): v for k, v in labels.items()}), encoding='utf-8')
save_manifest(_stamped_manifest_files(inc['files'], new, ROOT), root=str(ROOT),
              scan_corpus={f for fl in inc['files'].values() for f in fl})
unnamed = [c for c, v in labels.items() if v.startswith('Community ')]
print(f'graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, {len(communities)} communities'
      + (f'; unnamed communities: {unnamed}' if unnamed else ''))
