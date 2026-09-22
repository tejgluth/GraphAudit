"""Draw figures from completed runs and compile paper/graphaudit.tex to PDF."""
from __future__ import annotations
import json
import os
import pathlib
import shutil
import statistics
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/pdf'
# The Kaggle submission used graphaudit-paper.pdf; keep that file untouched.
PDF_NAME = 'graphaudit-paper-latex.pdf'


def load(run, name='summary.json'):
    return json.loads((ROOT / 'results' / run / name).read_text())


def pct(x):
    return f'{100*x:.1f}'


def make_figures(external, official, model, ext_analysis, off_analysis):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    folder = ROOT / 'paper/figures'; folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold', 'figure.dpi': 160})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), constrained_layout=True)
    labels = ['Lexical', 'Real graph', 'Null mean', 'Protected 3']
    for ax, arms, title in ((axes[0], external, 'External extension'), (axes[1], official, 'Official public tasks')):
        vals = [arms['chunk_bm25']['macro']['recall10'], arms['rrf']['macro']['recall10'], statistics.mean(arms[f'null_{s}_rrf']['macro']['recall10'] for s in (11,29,47)), arms['protected_3']['macro']['recall10']]
        bars=ax.bar(range(4), np.array(vals)*100, color=['#64748b','#176c65','#b3bfbd','#509c91'], width=.64)
        ax.set_xticks(range(4), labels, rotation=15); ax.set_ylim(0, 100)
        ax.set_title(title); ax.set_ylabel('Repository-macro file Recall@10 (%)')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, val*100+2, pct(val), ha='center', fontsize=9)
        ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    fig.savefig(folder/'retrieval.png', dpi=200); fig.savefig(folder/'retrieval.pdf'); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), constrained_layout=True)
    a=ext_analysis['confirmation']; b=off_analysis['official']
    for j, (value, label) in enumerate(((a,'External extension'),(b,'Official public tasks'))):
        mean = value['macro_real_minus_null']*100; low, high = [x*100 for x in value['ci95']]
        axes[0].errorbar(mean,j,xerr=[[mean-low],[high-mean]],fmt='o',color='#176c65',capsize=4)
    axes[0].set_yticks([0,1],['External extension','Official public tasks']);axes[0].axvline(0, color='#94a3b8',ls='--',lw=1)
    axes[0].set_xlabel('Real minus mean null: Recall@10 (pp)');axes[0].set_title('Graph intervention contrast')
    arms=model['arms']; keys=['chunk_bm25','rrf','null_11_rrf']; vals=[arms[k]['macro_hit1']*100 for k in keys]
    bars=axes[1].bar(range(3), vals, color=['#64748b','#176c65','#b3bfbd'],width=.6)
    axes[1].set_xticks(range(3),['Lexical set','Real-graph set','Null-graph set'],rotation=12);axes[1].set_ylim(0,100)
    axes[1].set_ylabel('Repository-macro Hit@1 (%)');axes[1].set_title('Local Gemma candidate selection')
    for bar,val in zip(bars,vals):axes[1].text(bar.get_x()+bar.get_width()/2,val+2,f'{val:.1f}',ha='center')
    fig.savefig(folder/'intervention-model.png',dpi=200);fig.savefig(folder/'intervention-model.pdf');plt.close(fig)


def write_evidence(ext_run, off_run, model_run):
    ext=load(ext_run); off=load(off_run); model=load(model_run)
    ea=load(ext_run,'graph-analysis.json');oa=load(off_run,'graph-analysis.json')
    make_figures(ext['splits']['confirmation'],off['splits']['official'],model,ea,oa)
    (ROOT/'paper/evidence.json').write_text(json.dumps({'external_run':ext_run,'official_run':off_run,'model_run':model_run,'external':ext,'official_aggregate':off['splits'],'model':model,'external_graph_analysis':ea,'official_graph_analysis':oa},indent=2))


def compile_latex():
    tex=shutil.which('pdflatex') or '/Library/TeX/texbin/pdflatex'
    bib=shutil.which('bibtex') or '/Library/TeX/texbin/bibtex'
    paper=ROOT/'paper'; build=paper/'build'; build.mkdir(exist_ok=True)
    latex=[tex,'-interaction=nonstopmode','-halt-on-error','-output-directory',str(build),'graphaudit.tex']
    env={**os.environ,'BIBINPUTS':str(paper)}
    # pdflatex, bibtex, then two more passes to settle citations and cross-references.
    for step in (latex,[bib,'graphaudit'],latex,latex):
        result=subprocess.run(step,cwd=build if step[0]==bib else paper,env=env,capture_output=True,text=True)
        if result.returncode:
            raise RuntimeError(f'{pathlib.Path(step[0]).name} failed building paper/graphaudit.tex; see paper/build/graphaudit.log\n{result.stdout[-2000:]}')
    OUT.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(build/'graphaudit.pdf',OUT/PDF_NAME)
    return OUT/PDF_NAME


if __name__=='__main__':
    write_evidence('E006-complete-corpus','E007-official-complete','E003R2-transport-recovery')
    print('Paper PDF:',compile_latex().relative_to(ROOT))
