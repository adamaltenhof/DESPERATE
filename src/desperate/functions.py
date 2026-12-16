"""Every function under its original name, so code written for functions.py keeps working.

New code can import from the topic modules instead, e.g. from desperate.processing import phase.
"""

from .io import (  # noqa: F401
    read_acqus,
    load_fid as loadfid,
    load_ser as loadfid2,
    get_group,
    freq_axis_f2 as freqaxis,
    freq_axis_f1 as freqaxis1,
)
from .processing import (  # noqa: F401
    autozero,
    gauss,
    em,
    wurst,
    nearest,
    fft,
    fft2,
    fmc,
    peakp,
    phase,
    autophase,
    snr,
    region_spec,
    baseline_poly,
)
from .cpmg import (  # noqa: F401
    T2fit,
    SRfit,
    corr_mls,
)
from .denoise import (  # noqa: F401
    PCA,
    cadzow,
)
from .relaxation import (  # noqa: F401
    rmea1d,
    Lcurve,
    xcot_root,
    pore_sph,
    rmea2d,
)
from .mqmas import (  # noqa: F401
    mqproc,
    fiso,
)
from .pureshift import (  # noqa: F401
    tsepsyche,
)
from .simulate import (  # noqa: F401
    simJ,
)
from .plotting import (  # noqa: F401
    contour,
    mesh,
    plot2,
    plot2_inv,
    mphase,
)


# The original coadd and coaddgen, unchanged, so old scripts get exactly the same result.
# New code: desperate.cpmg.coadd, which merges both.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def coadd(fid,al='no',MAS='no',plot='no'):
    """Automatically coadd all spin echos and FT;
    Specifically works for WCPMG data acquired on NEO with
    or without inconsistent spacings"""
    
    g=open("acqus", mode='r')
    lines=g.readlines()
    for i in range(len(lines)):
        if lines[i] == '##$D= (0..63)\n': #D index -1
            d3 = float(lines[i+1].split()[3])
            d6 = float(lines[i+1].split()[6])
        
        if lines[i] == '##$L= (0..31)\n': #loop index -1
            l22 = int(lines[i+1].split()[22]) #CPMG loops
            l15 = int(lines[i+1].split()[15]) #MAS rotor sync integer
        
        if lines[i] == '##$P= (0..63)\n': #pulse width index -1
            tp = float(lines[i+1].split()[11])
        
        if lines[i].split()[0] == '##$DECIM=': #Decim actual index
            decim = int(round(float(lines[i].split()[1])))
        
        if lines[i].split()[0] == '##$SW_h=': #SW actual index
            SW = float(lines[i].split()[1])
    DW = 1/SW #(s)
    
    fid = fid[(2*decim-1):] #remove decimation points
    fid = fid[:int((l22)*np.round((d6 + 2*d3 + 2e-6 + tp*1e-6)/DW))] #remove trailing pts
    cpmg = np.transpose( np.reshape(fid, (l22, int(len(fid)/l22) )) )
    
    #For echo trains that aren't equally spaced, this roll algorithm will align them
    if al == 'yes':
        if MAS == 'yes':
            M = 2*l15-1
            rot = int((d6/DW)/(M)) #If MAS, this is the approx pts. per rotor echo
            l = int(len(cpmg[:,0])/2)
            q = np.argmax(np.abs(np.real( gauss(cpmg[l-rot:l+rot,0],10 ) ))) + (l-rot)
            for i in range(l22):
                r = np.argmax(np.abs(np.real( gauss(cpmg[l-rot:l+rot,i],10) ))) + (l-rot)
                cpmg[:,i] = np.roll(cpmg[:,i],(q-r))
        else:
            q = np.argmax(np.abs(np.real(cpmg[:,0])))
            for i in range(l22):
                r = q - np.argmax(np.abs(np.abs(cpmg[:,i]))) #amount to roll by is difference of index of echo tops
                cpmg[:,i] = np.roll(cpmg[:,i],r)
        
    fidcoadd = np.sum(cpmg, axis=1) 
 
    if plot=='yes':
        plt.plot(np.real(fidcoadd),'m')
        plt.title('Real Coadded FID')
    return cpmg, fidcoadd


def coaddgen(fid,pw=11,dring=3,dwindow=6,loop=22,lrot = 15,MAS='no', al='no'):
    """Automatically coadd all spin echos. Attempt at generic coaddition.
    Assumes that the CPMG pulse sequence has the following structure:
        
    pulse - tau1 - [tau2 - pulse - tau2 - tau_echo]_N
    
    parameters:
    dring: int
        Index of the ring down delay (tau2) in topsin (e.g., 3 for d3)
    dwindow: int
        Index of the windowed echo delay (tau_echo) in topsin (e.g., 6 for d6)
    loop: int
        Index of the loop counter (N) in topsin (e.g., 20 for l20)
    lrot: int
        Index of the MAS loop counter (M) in topsin (e.g., 15 for l15)
    pw: int
        Index of the pulse width (pulse) in topsin (e.g., 11 for p11)
    
    """
    
    g=open("acqus", mode='r')
    lines=g.readlines()
    for i in range(len(lines)):
        if lines[i] == '##$D= (0..63)\n': #D index -1
            d3 = float(lines[i+1].split()[dring])
            d6 = float(lines[i+1].split()[dwindow])
        
        if lines[i] == '##$L= (0..31)\n': #loop index -1
            l22 = int(lines[i+1].split()[loop]) #CPMG loops
            l15 = int(lines[i+1].split()[lrot]) #MAS rotor sync integer
        
        if lines[i] == '##$P= (0..63)\n': #pulse width index -1
            tp = float(lines[i+1].split()[pw])
        
        if lines[i].split()[0] == '##$DECIM=': #Decim actual index
            decim = int(round(float(lines[i].split()[1])))
        
        if lines[i].split()[0] == '##$SW_h=': #SW actual index
            SW = float(lines[i].split()[1])
    # l22 = 51 #may need to hardcode a re-write
    DW = 1/SW #(s)
    #par = [d3,d6,l22,l15,tp,decim,SW]
    
    # fid = fid[(2*decim-1):] #remove decimation points
    fid = fid[:int((l22)*np.round((d6 + 2*d3 + 2e-6 + tp*1e-6)/DW))] #remove trailing pts
    cpmg = np.transpose( np.reshape(fid, (l22, int(len(fid)/l22) )) )
    
    #For echo trains that aren't equally spaced, this roll algorithm will align them
    if MAS == 'yes':
        M = 2*l15-1
        rot = int((d6/DW)/(M)) #If MAS, this is the approx pts. per rotor echo
        l = int(len(cpmg[:,0])/2)
        q = np.argmax(np.abs(np.real( gauss(cpmg[l-rot:l+rot,0],10 ) ))) + (l-rot)
        for i in range(l22):
            r = np.argmax(np.abs(np.real( gauss(cpmg[l-rot:l+rot,i],10) ))) + (l-rot)
            cpmg[:,i] = np.roll(cpmg[:,i],(q-r))
    elif al=='yes':
        q = np.argmax(np.abs(np.real(cpmg[:,0])))
        for i in range(l22):
            r = q - np.argmax(np.abs(np.real(cpmg[:,i]))) #amount to roll by is difference of index of echo tops
            cpmg[:,i] = np.roll(cpmg[:,i],r)
        
    fidcoadd = np.sum(cpmg, axis=1) #note that it's more robust to do 2D FT and then coadd
    
    return cpmg, fidcoadd
