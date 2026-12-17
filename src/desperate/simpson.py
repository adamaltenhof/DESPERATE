#Functions for processing SIMPSON data and some numerical tools
import numpy as np
import matplotlib.pyplot as plt


def _load(name):
    """Parse a SIMPSON text file.

    Layout: a KEY=value header (NP=, SW=, ...), a line DATA, one 'real imag' pair
    per line, and a line END. Returns the complex data and the header as a dict.
    """
    with open(name, mode='r') as g:
        lines = [line.strip() for line in g]
    try:
        start = lines.index('DATA') + 1
        end = lines.index('END', start)
    except ValueError:
        raise ValueError(f"{name}: not a SIMPSON file (no DATA ... END block)") from None
    header = {}
    for line in lines[:start - 1]:
        if '=' in line:
            key, value = line.split('=', 1)
            header[key.strip()] = value.strip()
    data = np.array([[float(v) for v in line.split()] for line in lines[start:end]])
    expected = int(header['NP']) * int(header.get('NI', 1))
    if data.shape != (expected, 2):
        raise ValueError(f"{name}: header says {expected} points, DATA block has {data.shape}")
    return data[:, 0] + 1j*data[:, 1], header

def read(name, plot='no'):
    """Read a SIMPSON file, preferably the FID. Returns (fid, SW).

    The data are returned as stored: no normalisation, no line broadening
    (apply those separately). This was read3. The old pandas-based read and read2
    returned imag + i*real with the pandas of 2021 (a frequency-reversed spectrum, used for
    the 2023 paper with matching settings) and imag + i*imag with pandas 1.4 and later.
    """
    if plot not in ('yes', 'no'):
        raise ValueError(
            f"plot must be 'yes' or 'no', got {plot!r}. read() no longer takes lb: "
            "normalise and line-broaden the returned fid yourself")
    
    fid, header = _load(name)
    td = int(header['NP'])
    SW = float(header['SW'])
    DW = 1/SW
    time = np.linspace(0, DW*float(td), num=td)
    
    
    fid = np.reshape(fid,(td,))
        
    if plot == 'yes':
        plt.subplot(211)
        plt.plot(time,np.real(fid),'b')
        plt.title('Real')
        plt.subplot(212)
        plt.plot(time,np.imag(fid),'r')
        plt.title('Imaginary')
        plt.xlabel('Time (s)')
    
    return fid, SW

def scale_decay(fid, SW, lb=0):
    """Normalise a FID to its maximum and multiply it by exp(-t/lb).

    This is what the old read(name, lb, plot) did after loading. lb is a decay
    time constant in seconds (not a line broadening in Hz); 0 means no decay.
    """
    td = len(fid)
    DW = 1/SW
    time = np.linspace(0, DW*float(td), num=td)
    fid = fid/np.max(fid)
    if lb != 0:
        fid = np.multiply(fid, np.exp(-time/lb))
    return fid

def freqaxis(spec,SW,off = 0):
    """Frequency Axis in kHz"""
    freq = np.linspace(-SW/2e3+off, SW/2e3+off, len(spec))
    return freq

def noise(fid, th):
    """Add Guassian noise to simulated data. Fid is normalized and so is noise."""
    
    noise = np.random.normal(loc=0, scale=np.sqrt(2)/2, size=(len(fid),2)).view(np.complex128)
    noise = noise[:,0]
    fid = fid + th*noise
    
    return fid

def snrp(spec,i,j,th=0.1):
    """Peak-to-peak SNR. Need to know the indicies of the max [i] and min[j] peaks."""
    
    spec = np.real(spec)
    sn = ( spec[i] - spec[j] ) / np.std(spec[0:int(th*len(spec))])
    #print('SNRp = %.3f' %sn)
    return sn

def nearest(a, a0):
    "Element in nd array `a` closest to the scalar value `a0`"
    idx = np.abs(a - a0).argmin()
    return idx

def ssim(specref, measure):
    X = np.real( measure )
    Y = np.real( specref )
    SSIM = (2*np.mean(X)*np.mean(Y) + 0)*( 2*np.cov(X,Y)[0][1] + 0) /( (np.mean(X)**2 + np.mean(Y)**2 +0)*(np.std(X)**2 +np.std(Y)**2 + 0))
    return SSIM

def coadd(fid,td,r):
    """Coadd simpson cpmg echo train with r # echoes for td # points"""
    
    fid = np.reshape(fid,(r,td))
    fidcoadd = np.sum(fid,axis=0)
    return fidcoadd
    
def residual(specref,specrecon):
    """compare source signal and reconstructed signal"""
    
    residual = np.sum( np.real( specref - specrecon ) ) / np.sum(np.real(specref))
    
    print('Residual = %5.3f' % residual)
    
    return residual

def rmse(specref,specrecon):
    """RMSE between two vectors"""
    ref = np.real(specref)/np.max(np.abs(np.real(specref)))
    result = np.real(specrecon)/np.max(np.abs(np.real(specrecon)))
    
    rmse = np.sqrt(np.mean((result-ref)**2))
    return rmse