from pathlib import Path
import csv, json, numpy as np
root=Path.cwd(); assets=root/'report_assets'; (assets/'snippets').mkdir(parents=True,exist_ok=True)
snips={
'covariance.py':('src/adaptation.py',35,49),
'ea_whitening.py':('src/adaptation.py',52,56),
'riemannian_mean_ra.py':('src/cov_uda.py',140,163),
'csp_filters.py':('src/cov_uda.py',105,109),
'coral.py':('src/adaptation.py',59,83),
'nested_outcome_leakage_control.py':('src/selector_eval.py',183,206),
'conservative_pick.py':('src/selector_eval.py',125,145),
'langgraph_construction.py':('src/agent_graph.py',252,275),
}
for name,(file,start,end) in snips.items():
    lines=(root/file).read_text(encoding='utf-8').splitlines()
    (assets/'snippets'/name).write_text('\n'.join(lines[start-1:end])+'\n',encoding='utf-8')
for src,dst in [('outputs/cov_uda_B/selector_descriptors_bci2a_exclude.npz','bci2a_descriptors_v2.csv'),('outputs/cov_uda_B/selector_descriptors_openbmi_both.npz','openbmi_descriptors_v2.csv')]:
    d=np.load(root/src); feats=d['feats']; subjects=d['subjects']; names=['log_trace','log_cond','spec_entropy','dispersion','dist_to_sources'][:feats.shape[1]]
    with (assets/dst).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['subject',*names]); w.writerows([[int(s),*map(float,row)] for s,row in zip(subjects,feats)])
with (assets/'outputs_inventory.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['relative_path','size_bytes','modified_local','command_or_tag'])
    for p in sorted((root/'outputs').rglob('*')):
        if p.is_file():
            tag='NOT FOUND (no command/tag metadata in file)'
            if p.suffix=='.json':
                try:
                    j=json.loads(p.read_text(encoding='utf-8')); tag=str(j.get('tag',j.get('method',j.get('protocol','NOT FOUND'))))
                except Exception: pass
            elif p.suffix=='.csv': tag='NOT FOUND (no command metadata; infer from adjacent summary/name only)'
            w.writerow([p.relative_to(root).as_posix(),p.stat().st_size,__import__('datetime').datetime.fromtimestamp(p.stat().st_mtime).isoformat(sep=' ',timespec='seconds'),tag])
