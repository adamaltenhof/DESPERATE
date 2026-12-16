"""Pure-shift NMR (TSE-PSYCHE)."""

import numpy as np
from .io import get_group


def tsepsyche(data, dic):
    """2D -> 1D TSE-PSYCHE Processing."""
    
    SW1 = dic['acqu2s']['SW_h']
    dw2 = 1/( dic['acqus']['SW_h'] )
    conc = 1/(SW1*dw2)
    grp = get_group(dic['acqus'])
    
    # print('Grp. Delay = %.2f'%grp)

    data = data[:,grp:(grp+int(conc))]
    # contour(data.real)
    # 1/0

    fid = np.reshape(data, (data.shape[0]*data.shape[1],) )
    return fid
