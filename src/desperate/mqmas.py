"""MQMAS processing: shearing and the isotropic F1 axis."""

import numpy as np
import os
from .processing import autozero, gauss


def mqproc(fid, SH = -7/9, q = 0, zf1=0, zf2=0, lb1=0, lb2=0):
    """Process whole-echo MQMAS data with shearing.

    Reads SW_h and the t1 increment IN from acqus in the current folder.
    Returns the sheared spectrum, F1 x F2, with zero frequency in the middle of
    both axes. The input array is not modified.

    Parameters
    ----------
    fid : ndarray
        complex FID matrix, t1 x t2
    SH : float
        Shearing constant; default = -7/9 for I = 3/2
    q : int
        Optional input to do Q-shearing with Fiso expansion, will use zf1 for freq. zero-fill
    zf1 : int
        0-fill F1
    zf2 : int
        0-fill F2
    lb1 : int
        Gaussian broaden t1 without mean (shift) 0
    lb2 : int
        Gaussian broaden t2, centred on the echo top
    """
    fid = np.array(fid, dtype=complex)
    np1 = fid.shape[0]; np2 = fid.shape[1]
    if zf2 == 0:
        zf2 = autozero(fid[0,:])
    if zf1 == 0:
        zf1 = autozero(fid[:,0])
    fid = fid * gauss(np.ones(np1), lb1, c=0)[:, None]  # t1 broadening, same window for every column

    #FT t2
    spec1 = np.fft.fftshift(np.fft.fft(fid, zf2, axis=1), axes=1)

    #Shearing t1-F2 matrix
    with open("acqus", mode='r') as g:
        lines = g.readlines()
    for i in range(len(lines)):
        if lines[i].startswith('##$SW_h='): #SW actual index
            SW2 = float(lines[i].split()[1])
        if lines[i] == '##$IN= (0..63)\n': #Assumes in0 for DW1
            DW1 = float(lines[i+1].split()[0])

    freq2 = np.linspace(-SW2/2,SW2/2,zf2) #F2 freq. (Hz)
    t1 = np.arange(np1)*DW1                 #t1 time vector (s); linspace here stretched it by np1/(np1-1)

    def broaden_f2(spec, row):
        # Gaussian on the t2 echo, centred on its top in the given row. No net shift,
        # so no (-1)^k sign flip (the old fft(fftshift(ifft(...))) added ph1 = 180*zf2).
        echo = np.fft.fftshift(np.fft.ifft(spec, axis=1), axes=1)
        c2 = np.argmax(np.abs(echo[row])) / zf2
        echo = echo * gauss(np.ones(zf2), lb2, c2)
        return np.fft.fft(np.fft.ifftshift(echo, axes=1), zf2, axis=1)

    if q != 0:
        p = int((zf1-np1)/2)
        if np1 + 2*p != zf1:
            raise ValueError(f"Q-shearing needs zf1 - np1 to be even, got zf1={zf1}, np1={np1}")
        spec1 = spec1 * np.exp(1j*q*2*np.pi*np.outer(t1,freq2)) #Q-shear
        #FT t1, no zero-fill here
        specq = np.fft.fftshift(np.fft.fft(spec1, np1, axis=0), axes=0)
        # Disabled 2026-12: the original shifted F1 by a fixed 6 points here ("kill"), with no
        # stated reason, and fiso does not account for it. To be checked against a 17O example
        # and the SIMPSON simulation before deciding whether it belongs.
        # specq = np.roll(specq,6,axis = 0)
        specq2 = np.pad(specq, [(p,p), (0,0)], mode='constant',constant_values=0) #0-filled
        l = (zf1/np1)
        spec = np.fft.ifft(specq2, axis=0) #IFT for reverse-Q-shear
        t1s = np.arange(zf1)*(DW1/l) #faster t1 from 0-fill
        spec = spec * np.exp(-1j*q*2*np.pi*np.outer(t1s,freq2)) #reverse-Q-shear
        spec = spec * np.exp(1j*SH*2*np.pi*np.outer(t1s,freq2)) #isotropic shear
        spec = np.fft.fft(spec, axis=0) #FT t1 post shear
        z = np.unravel_index(np.argmax(np.abs(spec)), spec.shape)
        spec = broaden_f2(spec, z[0])
    else:
        spec1 = spec1 * np.exp(1j*SH*2*np.pi*np.outer(t1,freq2)) #normal shear
        spec1 = broaden_f2(spec1, 0)
        #FT t1
        spec = np.fft.fftshift(np.fft.fft(spec1, zf1, axis=0), axes=0)
    return spec


def fiso(spec,SH = 7/9,q=3,unit='kHz',s=1):
    """Generate the referenced isotropic F1 axis for MQMAS.
    q: int
        MQC coherence order (default = 3)
    s: int
        If you used Q-shearing, scale Fiso by this factor (zf1/np1)
    """
    
    zfi = spec.size
    cwd = os.getcwd()
    
    with open("acqus", mode='r') as g:
        lines=g.readlines()
    for i in range(len(lines)):
        if lines[i] == '##$IN= (0..63)\n': #Assumes in0 for DW1
            DW1 = float(lines[i+1].split()[0])
    SW1 = 1/DW1 #Hz
            
    with open(os.path.join(cwd, "pdata", "1", "proc2s"), mode='r') as h: ##Pulling from proc2
        lines=h.readlines()
    for i in range(len(lines)):
        if lines[i].split()[0] == '##$OFFSET=': #Offset actual index
            OFFSET = float(lines[i].split()[1])
        
        if lines[i].split()[0] == '##$SF=': #SW actual index
            SF = float(lines[i].split()[1])
    
    off = ((OFFSET*SF)-SW1/2)  #ref off in Hz
    #freq = np.linspace(-SW/2e3+off, SW/2e3+off, num=zfi)
    
    freq1 =  np.linspace(-(SW1)/2, (SW1)/2, zfi)*s ##F1 in Hz 
    fiso =  ( (freq1+off) / (1 + abs(SH)) )/1e3 ##F1iso in kHz 
    #freq1 = np.linspace(-SW1/2,SW1/2,zfi)
    
    if unit == 'ppm':
        fiso = (freq1)/((SF)*(q-SH)) + (off/SF) #F1iso in ppm
    return fiso
