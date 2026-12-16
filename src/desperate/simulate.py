"""Simulated spectra."""

import numpy as np


def simJ(M, J, sw, zf, r2):
    """"Simulate a weak J-coupled spectrum
    M: list of multiplicities
    J: list of J couplings
    sw: spectral window [Hz]
    zf: numper of spectral points    
    r2: T2 rate or line broadening
    """
    
    dw = 1/sw
    td = int(zf/4)
    t = np.linspace(0, td*dw,td)
    
    if len(M) != len(J):
        raise KeyError('Number of Spins is Inconsistent!')
    
    J1 = np.ones((td,))
    for k in range(len(M)):
        
        J1 = np.multiply( np.cos((J[k]/2)*2*np.pi*t)**(M[k]-1) , J1) 
    
    ref = np.exp(-r2*t)*np.exp(-1j*0*t)*J1
    spec = ( np.fft.fftshift(np.fft.fft(ref,zf)) ).real
    
    return spec / max(spec)
