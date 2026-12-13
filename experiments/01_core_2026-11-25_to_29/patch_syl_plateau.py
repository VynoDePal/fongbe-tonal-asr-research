import sys
NL=chr(10)
p=sys.argv[1]; s=open(p,encoding='utf-8').read()
def rep(old,new):
    global s
    n=s.count(old)
    assert n==1,(old,n)
    s=s.replace(old,new)
rep("ap.add_argument('--init-head'", NL.join(["ap.add_argument('--plateau',action='store_true',help='taux fixe puis decroissance apres stagnation, arret anticipe')","ap.add_argument('--patience',type=int,default=2)","ap.add_argument('--decay-steps',type=int,default=3000)","ap.add_argument('--min-steps',type=int,default=0)","ap.add_argument('--init-head'"]))
rep("def sched(step):"+NL+"    dec=max(0.05,1-step/a.steps)", NL.join(["DECAY=[None]","def sched(step):","    if a.plateau:","        if DECAY[0] is None and step>=a.steps-a.decay_steps: DECAY[0]=a.steps-a.decay_steps","        dec=1.0 if DECAY[0] is None else max(0.05,1-(step-DECAY[0])/a.decay_steps)","    else:","        dec=max(0.05,1-step/a.steps)"]))
rep("step=0; epoch=0; best=1e9;", "bad=0; STOP=False; step=0; epoch=0; best=1e9;")
rep("while step<a.steps:", "while step<a.steps and not STOP:")
rep("        if step>=a.steps: break", "        if step>=a.steps or STOP: break")
rep("            log('EVAL pas',step,'general',g,'religieux',r)", NL.join(["            log('EVAL pas',step,'general',g,'religieux',r)","            crit=g['score']+0.5*r['score']; improved=crit<best-1e-4","            if improved: best=crit; bad=0","            else: bad+=1","            if a.plateau and DECAY[0] is None and bad>=a.patience and step>=a.min_steps: DECAY[0]=step; log('stagnation',bad,'evaluations : decroissance du taux sur',a.decay_steps,'pas a partir du pas',step)","            if a.plateau and DECAY[0] is not None and step>=DECAY[0]+a.decay_steps: STOP=True; log('arret anticipe au pas',step)"]))
rep("if g['score']<best:", "if improved:")
rep("best=g['score']; torch.save(", "torch.save(")
open(p,'w',encoding='utf-8').write(s); print('patch ok')
