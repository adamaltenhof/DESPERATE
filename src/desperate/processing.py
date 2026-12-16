"""Core processing: zero-filling, apodisation, Fourier transforms, phasing, SNR, peak regions, baselines."""

from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import numpy as np


def autozero(fid,n=0):
    """Automatically calculate zero fill amount for fid"""
    if n == 0:
        td = len(fid)
        zf = [2**n for n in range(28)] #auto zero-fill
        for i in range(24):
            if td < zf[i]:
                a = i
                break
        zfi = int(zf[a+1])
    else:
        zfi = int(n)
    return zfi


def gauss(fid,lb,c=0.5,ax=0):
    """Gaussian line broadening for whole or half echo fid
    Parameters
    ----------
    fid : ndarray
        1D or 2D NMR FID
    lb : int or float
        Amount of line-broadening
    c : float
        center of the gaussian curve, between 0 and 1; 0.5 is symmetric (default)
    ax : int
        axis to Gaussian broaden over for 2D (0 or 1)
    """
    td = len(fid)
    if lb != 0: 
        sd = 1e3/(lb)
        n = np.linspace(-int(c*td)/2,int((1-c)*td)/2,td)
        gauss = ((1/(2*np.pi*sd))*np.exp(-((n)**2)/(2*sd**2)))
        if fid.ndim == 1:
            gbfid = np.multiply(fid,gauss)
        elif fid.ndim == 2:
            [a,b] = fid.shape
            gbfid = np.zeros((a,b),dtype='complex64')
            if ax == 1:
                n = np.linspace(-int(c*b)/2,int((1-c)*b)/2,b)
                gauss = ((1/(2*np.pi*sd))*np.exp(-((n)**2)/(2*sd**2)))
                for i in range(a):
                    gbfid[i,:] = np.multiply(fid[i,:],gauss)    
            if ax == 0:
                n = np.linspace(-int(c*a)/2,int((1-c)*a)/2,a)
                gauss = ((1/(2*np.pi*sd))*np.exp(-((n)**2)/(2*sd**2)))
                for i in range(b):
                    gbfid[:,i] = np.multiply(fid[:,i],gauss)        
    else:
        gbfid = fid
    return gbfid


def em(fid,lb):
    """Exponential line broadening for half echo fid"""
    td = len(fid)
    if lb != 0: #line broadening bit
        sd = 1e3/(lb)
        n = np.linspace(0,td,td)
        lbfid = np.multiply(fid,np.exp(-(n/sd)))
    else:
        lbfid = fid
    return lbfid


def wurst(fid,N):
    """Use a WURST ampltidue profile to line broaden"""
    td = len(fid)
    n = np.linspace(0,td,td)
    
    w = (1 - abs(np.cos((np.pi*n)/td))**N)
    lbfid = np.multiply(fid,w)
    
    return lbfid


def nearest(a, a0):
    "Element index in nd array 'a' closest to the scalar value 'a0'"
    idx = np.abs(a - a0).argmin()
    return idx


def fft(fid,n=0):
    """1D fftshift and fft"""
    zfi = autozero(fid,n)
    spec = np.fft.fftshift(np.fft.fft(fid,n=zfi))
    return spec


def fft2(fid,zf1,zf2):
    spec = np.fft.fftshift(np.fft.fft2(fid,(zf1,zf2)))
    return spec


def fmc(fid,SW):
    """Calculates a FT and magnitude calculation of the FID"""
    
    zfi = autozero(fid)
    spec = np.abs(np.fft.fftshift(np.fft.fft(fid,n=zfi)))
    return spec


def peakp(f, spec):
    "Find peak width with same units as f"
    
    spec = np.real(spec)
    m = np.argmax(spec)
    idx = nearest(spec, np.max(spec)/2)
    delta = 2*( abs(f[m] - f[idx] ) )
    return delta


def phase(spec, phases, ax=0):
    """Phase 1D spectrum up to 2nd-order
    Parameters
    ----------
    spec : numpy array
        Complex spectrum (or FID)
    phases : list
        [ph0,ph1,ph2,offset]
    ax : int
        For 2D phasing choose which axis to apply phases over (default = 0)
    """
    ph0 = phases[0]
    ph1 = phases[1]
    ph2 = phases[2]
    off = phases[3]
    if spec.ndim == 1:
        m = spec.size
        a = np.transpose(np.arange(-m/2, m/2, 1))/m
        b = (np.transpose(np.arange((-m/2-off),(m/2-off),1)**2)) / ((m**2)/2)
        phase = ph0 + a*ph1 + b*ph2
        spec= np.multiply( spec, np.exp((phase*(np.pi*1j/180))))
    else:
        if ax == 1:
            spec = np.transpose(spec)
        m,n = spec.shape
        a = np.transpose(np.arange(-m/2, m/2, 1))/m
        b = (np.transpose(np.arange((-m/2-off),(m/2-off),1)**2)) / ((m**2)/2)
        phase = ph0 + a*ph1 + b*ph2
        spec= np.multiply( spec, np.outer(np.exp((phase*(np.pi*1j/180))),np.ones((1,n))) )
        if ax == 1:
            spec = np.transpose(spec)
    return spec


def autophase(spec,n,phase2='no'):
    """Automatically phases spectrum up to second order."""
    
    td = spec.size
    size = td
    if size > 512:
        size = 1024
    i = np.linspace(0,td,size)     # ph1 variables (in pts)
    j = np.linspace(0,360,size)     # ph0 variables  (in degrees)
    l = np.linspace(600*90,-600*90,size)  # ph2 variables (in degrees)
    ph0_1 = np.zeros(n)
    BestOffset = np.zeros(n)
    #offsets = np.arange(td,-td+1,-4)
    offsets = np.linspace(-td/2,td/2,10)
    Iter1 = np.zeros((n,size)); Iter3 = np.zeros((n,size))
    M_ph1 = np.zeros(n); M_ph0 = np.zeros(n)
    ph1_1 = np.zeros(n)
    area1 = np.zeros(n)
    ph2_1 = np.zeros(n)
    if phase2 == 'yes':
        Iter2 = np.zeros((n,len(offsets),size))
        M_ph2 = np.zeros((n,len(offsets)))
        
    for k in range(n):
        #Find first-order phase 
        for r in range(len(i)):
            Iter1[k,r] = np.sum(np.real(phase(spec,[ph0_1[k],360*i[r],ph2_1[k],round(BestOffset[k])])))
        M_ph1[k] = np.max(np.abs(Iter1[k,:]))
        ph1_1[k] = i[np.argwhere(abs(Iter1[k,:]) == M_ph1[k])].item()
        
        #Find zero-order phase
        for r in range(len(j)):
            Iter3[k,r] = np.sum(np.real(phase(spec,[j[r],360*ph1_1[k],ph2_1[k],round(BestOffset[k])])))
        M_ph0[k] = np.max(np.real(Iter3[k,:]))
        a = np.argwhere(np.real(Iter3[k,:]) == M_ph0[k])
        if len(a) > 1:
            a = a[1]
        ph0_1[k] = j[a].item()
        
        if phase2 == 'yes':
        #Find second-order phase and offset
            for mm in range(len(offsets)):
                for r in range(len(l)):
                    Iter2[k,mm,r] = np.sum(np.real(phase(spec,[ph0_1[k],360*ph1_1[k],l[r],(offsets[mm])])))
                M_ph2[k,mm] = np.max(abs(Iter2[k,mm,:]))
        
            BestOffsetIndex = int( np.min( np.argwhere(abs(M_ph2[k,:]) == np.max(abs(M_ph2[k,:]))) ))
            BestOffset[k] = offsets[BestOffsetIndex]
            ph2_1[k] = l[np.argwhere((abs(Iter2[k,BestOffsetIndex])) == abs(M_ph2[k,BestOffsetIndex]))].item()
    
        else:
            BestOffset[k] = 0
        
        area1[k] = np.sum(np.real(phase(spec,[ph0_1[k],360*ph1_1[k],ph2_1[k],round(BestOffset[k])])))
        
        a = np.argmax(area1) 
        ph0 = ph0_1[a]
        ph1 = ph1_1[a]
        ph2 = ph2_1[a]
    
        i = ph1 + np.linspace(-64/(k+1), 64/(k+1), round(size/(k+1))) #MJJ shrinks these sizes each run, but mismatches with spec
        j = ph0 + np.linspace(0, 360/(k+1), round(size/(k+1)))
        l = ph2 + np.linspace(400*90/(k+1), -400*90/(k+1), round(size/(k+1)))
        offsets = BestOffset[a] + np.linspace(128,-128, round(len(offsets)))
        
        print('Iteration %d/%d' % (k+1,n))
        
    off = BestOffset[a]
    phases = [ph0,ph1*360,ph2,off]
    # plt.plot(np.real(phase(spec,phases)) + 1*np.max(np.abs(spec)),'m',label='Phased')
    # plt.plot(np.abs(spec),'k',label='Magnitude')
    # plt.plot(np.abs(spec) - np.real(phase(spec,phases)) + 2*np.max(np.abs(spec)),'r--',label='Difference')
    # plt.gca().invert_xaxis()
    # plt.legend(loc='upper right')
    
    phases = np.round(phases,0)
    print('[%d, %d, %d, %d]' % (phases[0],phases[1],phases[2],phases[3]))
    return phases


def snr(spec,j=0):
    """SNR measure in the frequency domain. Specturm needs to be phased for accurate measure"""
    
    spec = np.real(spec)
    #plt.plot(spec) #plot the spectrum to determine the index #'s of noise basline
    if j!=0:    
        sn = np.max(spec) / np.std(spec[j:-1])
    else:
        # sn = np.max(spec) / np.std(spec[0:int(0.1*len(spec))])
        sn = np.max(spec) / np.std(spec[-int(0.1*len(spec)):-1]) #last 10p of data
    #print('SNR = %.3f' %sn)
    return sn


def region_spec(data, thresh=1, buffer=0.02):
    """
    Find the points of a spectrum that contain signal, via its 2nd derivative.

    For clean or denoised spectra only: on noisy data the 2nd derivative marks
    nearly every point as signal. For noisy spectra use
    wavelet_denoise.region_spec instead.

    thresh : prominence threshold, in percent of the largest 2nd-derivative peak.
    buffer : margin added on both sides of every signal region, as a fraction
        of the spectrum length (default 0.02 = 2 %), clipped to the spectrum.

    Returns a sorted list of indices, ready for baseline_poly(signal=...).
    """
    data = np.asarray(data)
    n = len(data)
    diff = np.diff(np.diff(data))
    l0 = find_peaks(diff, prominence=max(diff)*(thresh*1e-2))[0]

    pad = int(round(buffer*n))
    l = set()
    for i in range(len(l0)//2):
        l.update(range(max(l0[2*i] - pad, 0), min(l0[2*i+1] + pad, n)))
    return sorted(l)


def baseline_poly(data, order=3, signal=None, x=None, plot='no'):
    """Polynomial baseline correction, without any baseline package.

    Fits a polynomial to the baseline points only and subtracts it.

    Parameters
    ----------
    data : 1D array
        Phased spectrum, real or complex (real and imaginary parts are fitted
        together).
    order : int
        Polynomial order.
    signal : array, optional
        Points that contain signal, left out of the fit. Either a list of
        indices (as from region_spec here, for clean or denoised spectra) or
        a 0/1 or boolean array as long as data, 1 = signal (as from
        wavelet_denoise.region_spec, which also works on noisy spectra).
        None fits every point.
    x : 1D array, optional
        Axis values (ppm, Hz). Default: point index. The fit rescales x
        internally, so high orders stay well conditioned.
    plot : str
        'yes' plots the data, the baseline and the points used for the fit.

    Returns
    -------
    corrected : data - baseline
    baseline : the fitted polynomial evaluated at every point
    """
    data = np.asarray(data)
    if data.ndim != 1:
        raise ValueError(f"baseline_poly needs 1D data, got shape {data.shape}")
    n = data.size
    x = np.arange(n, dtype=float) if x is None else np.asarray(x, dtype=float)
    if x.shape != (n,):
        raise ValueError(f"x needs {n} values, got {x.shape}")

    use = np.ones(n, dtype=bool)  # True = baseline point, used in the fit
    if signal is not None:
        s = np.asarray(signal)
        if s.shape == (n,) and (s.dtype == bool or np.isin(s, (0, 1)).all()):
            use = ~s.astype(bool)
        else:
            idx = s.astype(int).ravel()
            if idx.size and (idx.min() < -n or idx.max() >= n):
                raise ValueError(f"signal indices must lie in 0..{n - 1}")
            use[idx] = False
    if use.sum() <= order:
        raise ValueError(f"only {use.sum()} baseline points left for a polynomial of order {order}")

    base = np.polynomial.Polynomial.fit(x[use], data[use], order)(x)
    corrected = data - base

    if plot == 'yes':
        plt.plot(x, np.real(data), 'k', label='data')
        plt.plot(x, np.real(base), 'r', label='baseline')
        plt.plot(x[use], np.real(data[use]), 'c.', ms=2, label='fitted points')
        plt.legend()

    return corrected, base
