"""(W)CPMG echo trains: coadding echoes, relaxation fits, MLS correlation."""

from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as sig


def coadd(fid, pw=11, dring=3, dwindow=6, loop=22, al='no', strip_filter=True, plot='no'):
    """Coadd the echoes of a (W)CPMG echo train.

    Assumes the sequence pulse - tau1 - [tau2 - pulse - tau2 - tau_echo]_N and reads
    its parameters from acqus in the current folder.

    Parameters
    ----------
    fid : 1D array
        complex echo train; not modified.
    pw : int
        index of the refocusing pulse length in TopSpin (11 for p11, in us)
    dring : int
        index of the ring-down delay tau2 (3 for d3)
    dwindow : int
        index of the echo acquisition window tau_echo (6 for d6)
    loop : int
        index of the echo count N (22 for l22)
    al : str
        'yes' aligns every echo to the first by cross-correlation (whole echo shape,
        independent of phase), for static and MAS echo trains alike.
    strip_filter : bool
        True (default) drops the first 2*DECIM-1 points, the digital filter's
        lead-in, before cutting the train into echoes. Right for a raw FID from
        load_fid; set False if the lead-in was already removed.
    plot : str
        'yes' plots the real part of the coadded echo.

    Returns
    -------
    cpmg : 2D array, points per echo x echoes
    fidcoadd : the sum of all echoes
    """
    with open("acqus", mode='r') as g:
        lines = g.readlines()
    for i in range(len(lines)):
        if lines[i] == '##$D= (0..63)\n': #D index -1
            d3 = float(lines[i+1].split()[dring])
            d6 = float(lines[i+1].split()[dwindow])
        if lines[i] == '##$L= (0..31)\n': #loop index -1
            l22 = int(lines[i+1].split()[loop]) #CPMG loops
        if lines[i] == '##$P= (0..63)\n': #pulse width index -1
            tp = float(lines[i+1].split()[pw])
        if lines[i].startswith('##$DECIM='): #Decim actual index
            decim = int(round(float(lines[i].split()[1])))
        if lines[i].startswith('##$SW_h='): #SW actual index
            SW = float(lines[i].split()[1])
    DW = 1/SW #(s)

    fid = np.array(fid, dtype=complex)
    if strip_filter:
        fid = fid[(2*decim-1):] #remove the digital filter's lead-in
    fid = fid[:int((l22)*np.round((d6 + 2*d3 + 2e-6 + tp*1e-6)/DW))] #remove trailing pts
    cpmg = np.transpose( np.reshape(fid, (l22, int(len(fid)/l22) )) )

    #For echo trains that aren't equally spaced, roll every echo onto the first one
    if al == 'yes':
        # shift of each echo against the first: the peak of their circular cross-correlation
        n = cpmg.shape[0]
        ref = np.fft.fft(cpmg[:,0])
        for i in range(l22):
            shift = int(np.argmax(np.abs(np.fft.ifft(ref * np.conj(np.fft.fft(cpmg[:,i]))))))
            if shift > n//2:
                shift -= n
            cpmg[:,i] = np.roll(cpmg[:,i], shift)

    fidcoadd = np.sum(cpmg, axis=1)

    if plot == 'yes':
        plt.plot(np.real(fidcoadd),'m')
        plt.title('Real Coadded FID')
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
