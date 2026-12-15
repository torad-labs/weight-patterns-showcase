"""Internal measurements only. No item identities, solutions, answer IDs or emissions."""
import numpy as np

def pressure(attention, values, output, query, keys):
    """Logit-gap contribution of assigning the two payloads vs exchanging them.
    output and query include coordinate gains, keys are in the query frame.
    The free axes are source head and receiver head, in that order.
    """
    h,d=attention.shape[0],values.shape[1]
    diff=(attention[:,0]-attention[:,1])[:,None]*(values[0]-values[1])
    written=np.einsum('shd,hd->hs',output.reshape(-1,h,d),diff)
    address=np.einsum('sjd,d->sj',query.T.reshape(query.shape[1],-1,d),keys[0]-keys[1])
    return written@address

def unrotate(x,angle):
    a,b=np.split(x,2,axis=-1)
    c,s=np.cos(angle),np.sin(angle)
    return np.concatenate((c*a+s*b,c*b-s*a),axis=-1)
