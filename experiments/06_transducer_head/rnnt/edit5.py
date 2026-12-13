# Remplace le calcul RNN-T avec checkpoint de one() par rnnt_accum (retropropagation par enonce).
import sys
NL=chr(10)
p=sys.argv[1]; s=open(p).read()
s=s.replace('from rnnt_lib import TransducerHead, rnnt_losses, greedy, score_hyps','from rnnt_lib import TransducerHead, rnnt_losses, greedy, score_hyps, rnnt_accum')
a='    rn=None'+NL+'    if head is not None:'+NL+'        Hr=H if step'
b='    return float(ctc),(float(rn) if rn is not None else 0.0),float(loss.detach()),gs'+NL
assert s.count(a)==1 and s.count(b)==1, (s.count(a),s.count(b))
i=s.index(a); j=s.index(b)+len(b)
L=['    if head is not None:',
   '        Hr=H if step>=a.rnnt_detach_steps else H.detach()',
   '        f,fl2=head.enc_proj(Hr,fl)',
   '        fd=f.detach().requires_grad_(True); B=len(seqs)',
   '        ls=rnnt_accum(head,fd,fl2,seqs,[w*a.rnnt_w/(B*len(q)) for q in seqs])',
   '        rnv=float(np.mean([l/len(q) for l,q in zip(ls,seqs)]))',
   '        (w*a.ctc_w*ctc+(f*fd.grad).sum()).backward()',
   '        return float(ctc),rnv,a.ctc_w*float(ctc)+a.rnnt_w*rnv,{}',
   '    (w*ctc).backward()',
   '    return float(ctc),0.0,float(ctc),{}']
s=s[:i]+NL.join(L)+NL+s[j:]
open(p,'w').write(s); print('EDIT_OK')
