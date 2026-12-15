"""Detached readback of already graded same-device outcomes. No scoring or selection."""
from collections import Counter

def paired(stock, candidate):
    if not stock or stock.keys()!=candidate.keys():
        raise ValueError('different or missing cases')
    out={'kept':[],'gained':[],'lost':[],'neither':[]}
    for key in sorted(stock):
        a,b=stock[key],candidate[key]
        if type(a) is not bool or type(b) is not bool:
            raise ValueError('outcome unavailable: '+str(key))
        name=('kept' if a else 'gained') if b else ('lost' if a else 'neither')
        out[name].append(key)
    return out

def partners(stock, candidate, families):
    """A family succeeds only when both question variants succeeded."""
    paired(stock,candidate)
    ids=Counter(i for members in families.values()for i in members)
    if any(len(t)!=2 for t in families.values()) or ids!=Counter(stock.keys()):
        raise ValueError('pairs must partition the same roster')
    def together(table):
        return {key:all(table[i] for i in members)for key,members in families.items()}
    return paired(together(stock),together(candidate))
