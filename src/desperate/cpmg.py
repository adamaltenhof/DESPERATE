"""(W)CPMG echo trains: coadding echoes, relaxation fits, MLS correlation."""

from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as sig
from .processing import gauss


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


def T2fit(tops,tau):
    """Fit the monoexponential T2 / T2eff of the (W)CPMG echo train"""
        
    tops = tops/np.amax(tops)
    tau = np.asarray(tau)
    plt.plot(tau,tops,'c*')
    plt.xlabel('Time (s)')
    def f(x,a,T2,c):
        return a*np.exp(-x/T2)+c
    
    popt, pcov = curve_fit(f, tau, tops, bounds= (0.0, [3., 1000., 3.]) )
    print('a = %5.3f' % popt[0])
    print('T2 = %5.5f (s)' % popt[1])
    
    rmse = np.sqrt(np.mean(np.square(f(tau, popt[0], popt[1], popt[2])-tops)))
    print('RMSE = %5.4f' % rmse)
    
    plt.plot(tau, f(tau, popt[0], popt[1], popt[2]),'k',
             label='fit a*exp[-t/T2]: a=%5.3f, T2=%5.3f (s), c=%5.3f, RMSE = %5.3f' % (popt[0],popt[1],popt[2],rmse))        
    plt.legend()
    
    print('sigma =',np.sqrt(np.diag(pcov)))
    return popt, np.sqrt(np.diag(pcov))


def SRfit(tops,tau):
    """TODO: write fcns and throw to fit
    pass fcns 
    pass bounds
    somehow have arb. print of params in fcns, should be able to with list stuff
    """
        
    tops = tops/np.amax(tops)
    tau = np.asarray(tau)
    plt.plot(tau,tops,'c*')
    plt.xlabel('Time (s)')
    def f(x,a,T2, c):
        return a*(1 - np.exp(-x/T2) ) + c
    
    popt, pcov = curve_fit(f, tau, tops, bounds= (0.0, [3., 1000., 2.0]) )
    print('a = %5.3f' % popt[0])
    print('T1 = %5.5f (s)' % popt[1])
    print('c = %5.5f (s)' % popt[2])
    
    rmse = np.sqrt(np.mean(np.square(f(tau, popt[0], popt[1], popt[2])-tops)))
    print('RMSE = %5.4f' % rmse)
    
    plt.plot(tau, f(tau, popt[0], popt[1], popt[2]),'k',
             label='fit a*(1-exp[-t/T1])+c: a=%5.3f, T1=%5.3f (s), c=%5.3f, RMSE = %5.3f' % (popt[0],popt[1],popt[2],rmse))        
    plt.legend()
    
    print('sigma =',np.sqrt(np.diag(pcov)))
    return popt, np.sqrt(np.diag(pcov))


def corr_mls(data, n, ref):
    """
    Calculate the correlation between an input signal and an MLS signal of defined length.
    Normalizes the MLS and the input signal to vary between +/-1.
    
    data : nd array
    n : power for the MLS
    ref : function to multiply the MLS by
    
    """
    
    l = 2**n-1
    
    td = len(data) ##total length of sim data.
    m = int(td/l)
    
    s0 = sig.max_len_seq(n)[0]-0.5 #nmr data is centered on zero
    
    seq0 = []
    for i in range(m):
        seq0 = np.concatenate((seq0,s0), axis=None)
    
    seq0 = seq0*ref
    
    seq0 = seq0 / np.max(seq0)
    data = data/np.max(data)
    
    # plt.figure(4)
    # plt.plot(data)
    # # plt.plot(np.fft.fftshift(np.fft.fft(seq0)))
    # plt.plot((seq0))
    # sys.exit()
    
    out = sig.correlate(data, seq0, mode='same', method = 'fft')
    
    print('length = %d' %(l))
    
    return out
