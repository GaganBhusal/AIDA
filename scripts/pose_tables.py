"""Regenerate aggregate scientific figures and tables without reading hidden labels."""
import os
from statistics import mean
import numpy as np
from pose_raw import OUT, read, FOLDS, LOG, digest


def chart(d):
    os.environ.setdefault('MPLCONFIGDIR',str((OUT/'plot_cache').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    colors = ['#42526a','#bb5038','#06786c','#3647a5']
    fig,axes = plt.subplots(1,2,figsize=(11,4.9))
    fig.subplots_adjust(left=.08,right=.966,bottom=.255,top=.73,wspace=.24)
    fig.text(.045,.91,'How camera changes affected held-out predictions',size=18,weight='bold',color='#182b3c')
    fig.text(.045,.844,'Five-fold mean for the core ensemble, with the same reference clips in every comparison',size=11,color='#4c5e6c')
    for ax,title,task in zip(axes,['Track 1   /   Translation','Track 2   /   Recognition'],['t1','t2']):
        ax.set_title(title,loc='left',weight='bold',fontsize=12,pad=12,color='#182b3c')
        vals = [d['five']['scores'][k][task] for k in ('original_density','density_damaged','density_fixed','density_fused')]
        ax.bar(range(4),vals,color=colors,width=.68,zorder=3)
        for j,y in enumerate(vals):
            ax.text(j,y+.006,f'{y:.4f}',ha='center',fontsize=10,weight='bold',color=colors[j])
        ax.set_ylim(0,.265)
        ax.set_yticks(np.arange(0,.26,.05))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.set_xticks(range(4),['Clean','Shifted','Shifted +\nalignment','Aligned +\nretrained¹'])
        ax.grid(axis='y',color='#e5ebef',zorder=0)
        ax.tick_params(axis='both',length=0,pad=6,labelsize=9,colors='#374b5e')
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.045,.085,'¹ The main neural component averages the old and retrained models. Both receive aligned inputs.',fontsize=9,color='#46556a')
    fig.text(.045,.035,'Local validation only. Shifted clips have simulated camera rotation, scale, translation and noise.',fontsize=9,color='#46556a')
    path = OUT/'camera_study.png'
    fig.savefig(path,dpi=155,facecolor='white')
    plt.close(fig)


def main():
    joint = read('paired.json')
    d = joint['summary']
    t = read('translation.json')
    r = read('recognition.json')
    audit = read('audit.json')
    lines = ['# Pose study · complete local comparisons','',
             'Higher scores are better. Means give equal weight to each fold. A dash marks an unavailable combination. [Methods](METHODS.md) · [Main findings](RESULTS.md)','']
    def section(name,titles,note=''):
        lines.extend(['','## '+name,'',note,'','| Method | '+' | '.join(titles)+' |','|---|'+'---:|'*len(titles)])
    def row(name,values):
        def fmt(value):
            if value is None:
                return '—'
            if isinstance(value,(int,str)):
                return str(value)
            return f'{value:.5f}'
        lines.append('| '+name+' | '+' | '.join(map(fmt,values))+' |')
    section('Wrist disagreement',['Tracked observations','Raw count','Corrected count','Raw rate','Corrected rate','Median before','Median after'],
            'Separate hand and pose wrist estimates farther apart than 0.35 shoulder widths. Medians use the within-clip median distance, then the median across clips.')
    for task in ('T1','T2'):
        for split,x in read(task+'_geometry.json').items():
            row(task+' '+split,[x['raw']['total']]+[x[key][field] for field in ('bad','rate','median') for key in ('raw','corrected')])
    section('Model selection',['Clean F0','Clean F1','Shift F0','Shift F1','Mean'],
            'One seed, two folds and equal weights. Selection applied separately to both tracks.')
    for task in ('T1','T2'):
        scores = read(task+'_choice.json')
        for k,z in scores['folds'].items():
            row(task+' '+k+(' ★' if k==scores['arm'] else ''),[z[f][m] for m in ('clean','stress') for f in FOLDS[:2]]+[scores['score'][k]])
    section('Independent stress factors',['Clean','Tilt','Corrected','Noise only','Tilt + noise','Corrected','With gap','Corrected'],
            'Frozen seed 943 models, independent perturbations and a fixed duration estimate for translation. Tilt includes scale and translation. The final condition also hides both hands for a contiguous period.')
    for task in ('T1','T2'):
        for f,z in read(task+'_factors.json').items():
            row(task+' '+f,[z[k] for k in ('clean','tilt','tilt_fixed','noise','noisy_tilt','noisy_fixed','dropout','dropout_fixed')])
    cols = ['F0','F1','F2','F3','F4','Mean','F2–4','Replay']
    def collect(rows,key,metric):
        vals = [rows[f].get(key,{}).get(metric) for f in FOLDS]
        return vals+([None,None] if None in vals else [mean(vals),mean(vals[2:])])+[rows['retro'][key][metric]]
    section('Translation',cols+['Signer pool'],
            'The signer pool excludes each person from sentences and the dictionary. Those harder runs used one seed. All other rows average predictions from two training seeds per neural model.')
    for k,z in t['fold0'].items():
        row(k,collect(t,k,'t1_score')+[t['pooled'][k]['t1_score']])
    section('Translation quality',['BLEU-4','ROUGE-L','chrF++','Exact','No shared word','Right length','Repeated neighbors'],
            'Component means and clip counts across 281 held-out translations.')
    for k in t['fold0']:
        row(k,[mean(t[f][k][m] for f in FOLDS) for m in ('bleu4','rouge_l','chrf++')]+
            [sum(t[f][k][m] for f in FOLDS) for m in ('exact','empty_overlap','correct_len','adjacent')])
    section('Recognition',cols+['Hits / 409','Top 5','Mismatch hits'],
            'The first count covers 409 repeated-class queries. Mismatch counts hits when no correct reference shares the query’s one-wrist versus two-wrist visibility pattern.')
    for k in r['fold0']:
        vals = collect(r,k,'score')
        row(k,vals+([None]*3 if None in vals else [sum(r[f][k]['correct'] for f in FOLDS),
                mean(r[f][k]['top5'] for f in FOLDS),sum(r[f][k]['mismatch_ok'] for f in FOLDS)]))
    section('Signer and class exclusion',['Queries','Clean old','Clean new','Shifted old','Aligned old','Aligned new','Aligned blend'],
            'Recognition hit counts. Class exclusion adds one support per excluded class after training. Signer exclusion scores only supported queries. All use seed 943.')
    for name,n in [('strict',4),('novel',5)]:
        keys = [name+str(i) for i in range(n)]
        for f in keys+['total']:
            fs = keys if f=='total' else [f]
            row(name+' total' if f=='total' else f,[sum(r[j]['old']['n'] for j in fs)]+
                [sum(r[j][m]['correct'] for j in fs) for m in ('old','trained','broken','fixed','robust','mixed_stress')])
    section('Official combined metric',cols+['F0–1'],
            'Core density runs omit the BiLSTM consistently. Complete runs include it on the two available folds and replay. Compare within groups using the input conditions described in the methods.')
    for k in joint['folds']['fold0']:
        row(k,collect(joint['folds'],k,'final')+[d['screen']['scores'][k]['final']])
    section('Paired 95% intervals',['T1 low','T1 high','T2 low','T2 high','Joint low','Joint high'],
            '2,000 paired clip resamples per fold. The intervals describe the fitted systems on these clips. They omit model-selection, signer, random corruption and retraining uncertainty.')
    for group,z in d.items():
        for k,iv in z['intervals'].items():
            row(group+' · '+k,iv['t1']+iv['t2']+iv['final'])
    section('Local CSV checks',['Changed T1','Changed T2','Distinct T1','Distinct T2'],
            'The comparator is the previous submission_density.csv. Every candidate has the required 174 rows.')
    for key,z in audit['files'].items():
        row('['+key+']('+z['path']+')',[z[m][k] for m in ('changed','unique') for k in ('translation','recognition')])
    p = OUT/'comparison.md'
    p.write_text('\n'.join(lines)+'\n')
    chart(d)
    LOG.add('tables',sha256=digest(p),figure=digest(OUT/'camera_study.png'))


if __name__=='__main__':
    main()
