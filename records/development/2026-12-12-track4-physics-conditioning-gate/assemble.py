"""Close the initial evidence and the subsequent signed exchange in one result."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evidence import H,read,save,study

def main():
    pre=H/'primary.json'
    # The paired analysis finished before the head-specific decomposition.
    # Preserve its original bytes and bind them rather than replacing a receipt.
    os.link(H/'result.json',pre)
    paths=[Path(__file__),pre,H/'routing.json',H/'exchange.json',H/'closure-results.json',
           H/'exchange-plan.md',H/'stock.npz',H/'audit.json']
    with study('assembly',paths):
        r=read(pre)
        routing=read(H/'routing.json')['conditions']
        closure=read(H/'closure-results.json')['conditions']
        for reader in ('21','24'):
            for k in ('live','mid','reads','terminal'):
                assert routing[reader+'/swap/all/'+k]==closure[reader+'/role_end/'+k]
        cases=r['names'];reference=[r['original'][name]['original'] for name in cases]
        outcomes={}
        for k,q in routing.items():
            assert q['row']==list(range(len(cases)))
            outcomes[k]=dict(changed=[cases[j] for j,c in enumerate(q['winner']) if c!=reference[j]],
                downhill_plus=sum(q['winner'][i]==900 for i in r['descent']),
                friction_minus=sum(q['winner'][i]==753 for i in r['friction']),
                largest_friction_change=max(abs(q['change'][i]) for i in r['friction']))
        r['routing']=dict(file='routing.json',groups=outcomes,scope='post-census, all heads and complements')
        r['interpretation']=dict(
           effect='The two completed-energy boundary reads had opposing effects at 21 and 24. Mid FFNs mediated both changes. The later attention holds retained substantial continuous movement, not always the discrete choice.',
           bias='Every failed matched descent had a less negative margin than its friction counterpart. The same FFN24 activation change can move both strongly toward plus; its effect on the relation is not identically zero.',
           scope='Stock first decisions on original fixed prefixes. No new answer, checkpoint, replication, or loss. D1 uses native post-softcap common-history records, not an inferred weight action.')
        save(H/'combined.json',r)
        os.replace(H/'combined.json',H/'result.json')
if __name__=='__main__':main()
