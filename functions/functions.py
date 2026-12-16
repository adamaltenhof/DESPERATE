# Adam Altenhof

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import os
import scipy 
from scipy.optimize import curve_fit
import scipy.signal as sig
from scipy.signal import find_peaks
from scipy.optimize import nnls
from scipy.optimize import brentq
from scipy.sparse.linalg import svds # SciPy Version 1.11.


def loadfid(name,plot='no'):
    """loads Topspin FID with optional plotting"""
    
    g=open("acqus", mode='r')
    lines=g.readlines()
    for i in range(len(lines)):
        if lines[i].split()[0] == '##$SW_h=': #SW actual index
            SW = float(lines[i].split()[1])
        if lines[i].split()[0] == '##$DTYPA=': #TD actual index
            dt = int(lines[i].split()[1])
    DW = 1/SW
    
    f=open(name, mode='rb')
    fid = np.frombuffer(f.read(), dtype = [np.dtype(np.int32), np.dtype(np.float32), np.dtype(np.float64)][dt]) #float or int #Need to look for byt
    l = int(len(fid))
    fid = fid[0:l:2] + 1j*fid[1:l:2]
    
    td = len(fid)
    time = np.linspace(0, DW*td, num=td)
    
    if plot == 'yes':
        fig=plt.figure()
        ax1 = plt.subplot(211)
        ax2 = plt.subplot(212, sharex = ax1)
        ax1.plot(time,np.real(fid),'b')
        ax2.plot(time,np.imag(fid),'r')
        plt.xlabel('Time (s)')
    return fid

def loadfid2(name,plot='no'):
    """loads Topspin 2D SER"""

    g=open("acqus", mode='r')
    lines=g.readlines()
    for i in range(len(lines)):
        if lines[i].split()[0] == '##$SW_h=': #SW actual index
            SW2 = float(lines[i].split()[1])
            
        # if lines[i].split()[0] == '##$TD=': #TD actual index
            # td2 = int(int(lines[i].split()[1]) / 2)
            
        if lines[i] == '##$IN= (0..63)\n': #Assumes in0 for DW1
            DW1 = float(lines[i+1].split()[0])
            
        if lines[i].split()[0] == '##$DTYPA=': #TD actual index
            dt = int(lines[i].split()[1])
        # if lines[i] == '##$TD_INDIRECT= (0..7)\n': #TD1 index -1
            # td1 = int(lines[i+1].split()[1])
            
    h=open("acqu2s", mode='r')
    lines=h.readlines()
    for i in range(len(lines)):
        if lines[i].split()[0] == '##$TD=': #TD actual index
            td1 = int(lines[i].split()[1])
            
    f=open(name, mode='rb')
    fid = np.frombuffer(f.read(), dtype = [np.dtype(np.int32), np.dtype(np.float32), np.dtype(np.float64)][dt]) #float or int #Need to look for byt
    fid = fid[0::2] + 1j*fid[1::2]
            
    DW2 = 1/SW2
    # td1 = int(len(fid)/td2)  ##TD1 from acqus seems to miss
    td2 = int(len(fid)/td1)  ##TD2 from acqus seems to miss
    fid = np.reshape(fid,(td1,td2))
    
    t2 = np.linspace(0, DW2*td2, num=td2)
    t1 = np.linspace(0, DW1*td1, num=td1)
    if plot == 'yes':
        plt.contour(t2,t1,np.abs(fid),40)
        plt.title('Magnitude 2D FID')
        plt.xlabel('t$_2$ (s)')
        plt.ylabel('t$_1$ (s)')
    return fid

def get_group(dic):
    """Return the # points from the Bruker digital filter.
    dic : dictionary of acqus
    """
    
    # g=open("acqus", mode='r')
    # lines=g.readlines()
    # for i in range(len(lines)):
    #     if lines[i].split()[0] == '##$SW_h=': #SW actual index
    #         SW = float(lines[i].split()[1])
    #     if lines[i].split()[0] == '##$DTYPA=': #TD actual index
    #         dt = int(lines[i].split()[1])
    # DW = 1/SW
    
    ##ssnake fcn
    dspfirm = dic["DSPFIRM"]
    digtyp = dic["DIGTYP"]
    decim = int(dic["DECIM"]) # decim can be float ?
    dspfvs = dic["DSPFVS"]
    digmod = dic["DIGMOD"]
    
    if digmod == 0:
        return None
    if dspfvs >= 20:
        return dic["GRPDLY"] #* 2 * np.pi
    if ((dspfvs == 10) | (dspfvs == 11) |
                         (dspfvs == 12) | (dspfvs == 13)):
        grpdly_table = {
            10:     {
                2: 44.7500,
                3: 33.5000,
                4: 66.6250,
                6: 59.0833,
                8: 68.5625,
                12: 60.3750,
                16: 69.5313,
                24: 61.0208,
                32: 70.0156,
                48: 61.3438,
                64: 70.2578,
                96: 61.5052,
                128: 70.3789,
                192: 61.5859,
                256: 70.4395,
                384: 61.6263,
                512: 70.4697,
                768: 61.6465,
                1024:    70.4849,
                1536: 61.6566,
                2048: 70.4924,
                },
            11:    {
                2: 46.0000,
                3: 36.5000,
                4: 48.0000,
                6: 50.1667,
                8: 53.2500,
                12: 69.5000,
                16: 72.2500,
                24: 70.1667,
                32: 72.7500,
                48: 70.5000,
                64: 73.0000,
                96: 70.6667,
                128: 72.5000,
                192: 71.3333,
                256: 72.2500,
                384: 71.6667,
                512: 72.1250,
                768: 71.8333,
                1024: 72.0625,
                1536: 71.9167,
                2048: 72.0313
                },
            12:     {
                2: 46.3110,
                3: 36.5300,
                4: 47.8700,
                6: 50.2290,
                8: 53.2890,
                12: 69.5510,
                16: 71.6000,
                24: 70.1840,
                32: 72.1380,
                48: 70.5280,
                64: 72.3480,
                96: 70.7000,
                128: 72.5240,
                192: 0.0000,
                256: 0.0000,
                384: 0.0000,
                512: 0.0000,
                768: 0.0000,
                1024:    0.0000,
                1536: 0.0000,
                2048: 0.0000
                },
            13:     {
                2: 2.75,
                3: 2.8333333333333333,
                4: 2.875,
                6: 2.9166666666666667,
                8: 2.9375,
                12: 2.9583333333333333,
                16: 2.96875,
                24: 2.9791666666666667,
                32: 2.984375,
                48: 2.9895833333333333,
                64: 2.9921875,
                96: 2.9947916666666667
                }
            }

#            # Take correction from database. Based on matNMR routine (Jacco van Beek), which is itself based
#            # on a text by W. M. Westler and F. Abildgaard.
        return grpdly_table[dspfvs][decim]#* 2 * np.pi
    if dspfvs == 0:
        return None
    if dspfvs == -1: # For FIDs gnereated by genser of genfid for example
        return None

def freqaxis(spec,unit='kHz'):
    "Generate the referenced frequency axis (in kHz or ppm) as an array"
    
    zfi = spec.size
    g=open("acqus", mode='r')
    lines=g.readlines()
    for i in range(len(lines)):
        if lines[i].split()[0] == '##$SW_h=': #SW actual index
            SW = float(lines[i].split()[1])
            
    cwd = os.getcwd()
    path = cwd + "\\pdata\\1"
    os.chdir(path)
    h=open("procs", mode='r')
    lines=h.readlines()
    for i in range(len(lines)):
        if lines[i].split()[0] == '##$OFFSET=': #Offset actual index
            OFFSET = float(lines[i].split()[1])
        
        if lines[i].split()[0] == '##$SF=': #
            SF = float(lines[i].split()[1])

    off = ((OFFSET*SF)-SW/2)*1e-3
    freq = np.linspace(-SW/2e3+off, SW/2e3+off, num=zfi)
    if unit == 'ppm':
        freq = (freq*1e3)/SF
    os.chdir(cwd)
    return freq

def freqaxis1(spec,unit='kHz'):
    """Generate the referenced F1 axis for 2D data.
    """
    
    zfi = spec.size
    cwd = os.getcwd()
    
    g=open("acqus", mode='r')
    lines=g.readlines()
    for i in range(len(lines)):
        if lines[i] == '##$IN= (0..63)\n': #Assumes in0 for DW1
            DW1 = float(lines[i+1].split()[0])
    SW1 = 1/DW1 #Hz
            
    path = cwd + "\\pdata\\1"
    os.chdir(path)
    h=open("proc2s", mode='r') ##Pulling from proc2
    lines=h.readlines()
    for i in range(len(lines)):
        if lines[i].split()[0] == '##$OFFSET=': #Offset actual index
            OFFSET = float(lines[i].split()[1])
        
        if lines[i].split()[0] == '##$SF=': #SW actual index
            SF = float(lines[i].split()[1])
    
    off = ((OFFSET*SF)-SW1/2)*1e-3  #ref off in Hz
    freq = np.linspace(-SW1/2e3+off, SW1/2e3+off, num=zfi)
    
    # freq =  np.linspace(-(SW1)/2, (SW1)/2, zfi) ##F1 in Hz 
    # fiso =  ( (freq1+off) / (1 + abs(SH)) )/1e3 ##F1iso in kHz 
    #freq1 = np.linspace(-SW1/2,SW1/2,zfi)
    # off = ((OFFSET*SF)-SW1/2)*1e-3
    # freq = np.linspace(-SW/2e3+off, SW/2e3+off, num=zfi)
    if unit == 'ppm':
        freq = (freq*1e3)/SF
    os.chdir(cwd)
    return freq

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

def contour(M, stop=True):
    """Contour |M| for a quick look while debugging.

    With stop=True (the default) the script stops here, as it always has;
    pass stop=False to plot and carry on.
    """
    plt.contour(abs(M),40)
    if stop:
        raise SystemExit("stopped after contour()")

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

def mesh(Z, x=None, y=None, cmap="viridis", max_lines=100, ax=None, stop=True):
    """3D mesh of a 2D matrix, like MATLAB's mesh.

    Draws a wireframe whose lines are coloured by height, with opaque faces so
    that lines behind the surface stay hidden (MATLAB's default 'hidden on').

    Parameters
    ----------
    Z : 2D array
        Rows run along y, columns along x, as in MATLAB. Complex data is
        plotted as its magnitude.
    x, y : 1D arrays, optional
        Axis values for the columns and rows of Z (for example ppm or kHz).
        Default: column and row indices.
    cmap : str
        Colormap for the lines.
    max_lines : int
        At most this many lines in each direction; large matrices are
        sampled down, as drawing every line of a 4096-point axis freezes
        the plot.
    ax : 3D axes, optional
        Axes to draw in; by default a new figure.
    stop : bool
        True (the default): show the plot and stop the script here, as this
        function always has. False: draw and return the axes.

    Returns
    -------
    The 3D axes, when stop is False.
    """
    Z = np.abs(Z) if np.iscomplexobj(Z) else np.asarray(Z, dtype=float)
    if Z.ndim != 2:
        raise ValueError(f"mesh needs a 2D matrix, got shape {Z.shape}")
    ny, nx = Z.shape
    x = np.arange(nx) if x is None else np.asarray(x)
    y = np.arange(ny) if y is None else np.asarray(y)
    if x.shape != (nx,) or y.shape != (ny,):
        raise ValueError(
            f"x needs {nx} values (columns of Z) and y needs {ny} (rows), got {x.shape} and {y.shape}"
        )
    X, Y = np.meshgrid(x, y)

    if ax is None:
        ax = plt.figure(figsize=(10, 7)).add_subplot(projection="3d")
    surf = ax.plot_surface(
        X, Y, Z, cmap=cmap, rcount=min(ny, max_lines), ccount=min(nx, max_lines),
        shade=False, linewidth=0.6, antialiased=True,
    )
    # Colour each line by its height, then make the faces opaque white
    edges = surf.to_rgba(surf.get_array())
    surf.set_array(None)
    surf.set_facecolor("white")
    surf.set_edgecolor(edges)

    if stop:
        plt.show()
        raise SystemExit("stopped after mesh()")
    return ax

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

def mphase(data,fine=0,ax=1,stop=True):
    """Manual phasing with matplotlib widget for 1D or 2D data
    Parameters
    ----------
    spec : numpy array
        Complex spectrum (or FID)
    fine : float
        scale the ph1 value range by some factor as (ph1/fine)
    ax : int
        For 2D phasing choose which axis to apply phases over (default = 1)
    stop : bool
        The script waits while the window is open. When it is closed:
        stop=True (the default) stops the script and shows the final phases;
        stop=False returns them, so the script can carry on with
        phase(data, mphase(data, stop=False)).

    Returns
    -------
    [ph0, ph1, ph2, offset], when stop is False.
    """
    
    if data.ndim == 1:
        fig = plt.figure()
        plt.subplots_adjust(bottom=0.35)
        ax = fig.subplots()
        p, = ax.plot(np.real(data),'k')
        z, = ax.plot(np.zeros((len(data),1)),'m--')
        
        plt.ylim([-np.max(abs(data)), 1.2*np.max(abs(data))])
        
        but = plt.axes([0.25, 0.25, 0.65, 0.03])
        off_slide = plt.axes([0.25, 0.2, 0.65, 0.03])
        ph0_slide = plt.axes([0.25, 0.15, 0.65, 0.03])
        ph1_slide = plt.axes([0.25, 0.1, 0.65, 0.03])
        ph2_slide = plt.axes([0.25, 0.05, 0.65, 0.03])
        
        off = Slider(off_slide, 'Offset', valmin= 0, valmax = len(data), 
                          valinit=0, valstep=10)
        ph0 = Slider(ph0_slide, "Zero", valmin= -180, valmax = 180, 
                          valinit=0, valstep=0.5)
        if fine == 0:
            ph1 = Slider(ph1_slide, 'First', valmin= -1e6, valmax = 1e6, 
                              valinit=0, valstep=20)
        else:
            ph1 = Slider(ph1_slide, 'First', valmin= -1e6/fine, valmax = 1e6/fine, 
                              valinit=0, valstep=20)
        ph2 = Slider(ph2_slide, 'Second', valmin= -1e4, valmax = 1e4, 
                          valinit=0, valstep=10)
        b = Button(but, 'Print Phases')
        
        def update(val):
            y = phase(data,[ph0.val,ph1.val,ph2.val,off.val])
            p.set_ydata(np.real(y))
            z.set_ydata(np.zeros((len(data),1)))
            fig.canvas.draw()
            
        def press(val):
            print('[%d, %d, %d, %d]' % (ph0.val,ph1.val,ph2.val,off.val))
        
        ph0.on_changed(update); ph1.on_changed(update)
        ph2.on_changed(update); off.on_changed(update)
        b.on_clicked(press)
        plt.show(block=True)
        plt.close('all')
        
    elif data.ndim == 2:
        fig = plt.figure()
        grid = plt.GridSpec(4, 3, hspace=0.3, wspace=0.3) #4x5 grid of subplots #spacings for h and w
        main_ax = fig.add_subplot(grid[1:3, 1:3]) 
        yplot = fig.add_subplot(grid[1:3, 0], yticklabels=[])
        xplot = fig.add_subplot(grid[0, 1:3], yticklabels=[], sharex=main_ax)
        
        main_ax.contour(np.real(data),10,cmap='jet')
        xplot.plot(np.flipud(np.sum(np.real(data),0)),'k') #sum
        yplot.plot(np.real(np.sum(data,1)),np.arange((len(np.sum(data,1)))),'k') #sum
        yplot.invert_xaxis()
        
        but = plt.axes([0.25, 0.25, 0.65, 0.03])
        off_slide = plt.axes([0.25, 0.2, 0.65, 0.03])
        ph0_slide = plt.axes([0.25, 0.15, 0.65, 0.03])
        ph1_slide = plt.axes([0.25, 0.1, 0.65, 0.03])
        ph2_slide = plt.axes([0.25, 0.05, 0.65, 0.03])
        
        off = Slider(off_slide, 'Offset', valmin= 0, valmax = len(data), 
                          valinit=0, valstep=10)
        ph0 = Slider(ph0_slide, "Zero", valmin= -180, valmax = 180, 
                          valinit=0, valstep=0.5)
        if fine == 0:
            ph1 = Slider(ph1_slide, 'First', valmin= -1e6, valmax = 1e6, 
                              valinit=0, valstep=20)
        else:
            ph1 = Slider(ph1_slide, 'First', valmin= -1e6/fine, valmax = 1e6/fine, 
                              valinit=0, valstep=20)
        ph2 = Slider(ph2_slide, 'Second', valmin= -1e4, valmax = 1e4, 
                          valinit=0, valstep=10)
        b = Button(but, 'Print Phases')
        # Updating the plot
        def update(val):
            y = phase(data,[ph0.val,ph1.val,ph2.val,off.val],ax=ax)
            main_ax.clear()
            xplot.clear()
            yplot.clear()
            main_ax.contour(np.real(y),10,cmap='jet')
            xplot.plot(np.flipud(np.sum(np.real(y),0)),'k') #sum
            yplot.plot(np.real(np.sum(y,1)),np.arange((len(np.sum(y,1)))),'k') #sum
            yplot.invert_xaxis()
            fig.canvas.draw()
            
        def press(val):
            print('[%d, %d, %d, %d]' % (ph0.val,ph1.val,ph2.val,off.val))
            
        # Calling the function "update" when the value of the slider is changed
        ph0.on_changed(update)
        ph1.on_changed(update)
        ph2.on_changed(update)
        off.on_changed(update)
        b.on_clicked(press)
        plt.show(block=True)
        plt.close('all')
    phases = [ph0.val,ph1.val,ph2.val,off.val]
    if stop:
        raise SystemExit(f"stopped after mphase(); phases = {phases}")
    return phases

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
        specq = np.roll(specq,6,axis = 0) # kept from the original ("kill"); purpose not verified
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
    
    g=open("acqus", mode='r')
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

def PCA(matrix,r):
    """Denoises m x n complex spectal matrix with PCA reconstruction using r number of components"""
    
    m,n = matrix.shape
    for j in range(n): #'center' the matrix to have mean 0 on the columns
        matrix[:,j] = matrix[:,j] - np.mean(matrix[:,j])
    
    U, s, Vh = scipy.linalg.svd(matrix) #s is a vector of singular values, not a matrix
    # plt.figure(1)
    # plt.plot(np.abs(s))
    # plt.yscale('log')
    # plt.ylabel('Singular Value Magnitude')
    # plt.xlabel('Singular Value Entry')
    sigma = scipy.linalg.diagsvd(s, m, n) #rebuilds s as sigma matrix
    b = np.dot(sigma, Vh) ##replace with np.matmul or @ 
    z = np.dot(U[:,:r], b[:r,:]) #retain 'r' principal components
    
    ##Run the orthogonal denoising
    # matrix = np.transpose(z)
    # m,n = matrix.shape
    # for j in range(n): #'center' the matrix to have mean 0 on the columns
    #     matrix[:,j] = matrix[:,j] - np.mean(matrix[:,j])
    # U, s, Vh = scipy.linalg.svd(matrix) #s is a vector of singular values, not a matrix
    # sigma = scipy.linalg.diagsvd(s, m, n) #rebuilds s as sigma matrix
    # b = np.dot(sigma, Vh) ##replace with np.matmul or @ 
    # z1 = np.dot(U[:,:r], b[:r,:]) #retain 'r' principal components
    
    return z

def cadzow(fid,p=10, plot ='no', stop=True):
    """Create Hankel matrix and use SVD to denoise fid
    
    Parameters
    ----------
    fid : 1d array
        complex NMR time-domain FID to be denoised
    p : int
        percentage of first-amount of singular values to ignore when determining how many to discard
        Default = 10 %
    plot : str
        'yes' plots the derivative of the singular values, to choose the cut-off
    stop : bool
        With plot='yes': True (the default) stops the script after the plot, as it
        always has; False plots and carries on denoising.
    """
    l = round(len(fid)/2)
    #print(l)
    a = fid[:l+1] ##Note that in hankel(c,r) r[0] is ignored*
    ##...so need to incude r[0] as the last point in c!!
    b = fid[l:]
    
    hank = scipy.linalg.hankel(a,b)
    m,n = hank.shape
    print('Hanekl Dimensions = ',m,n)
    #U, s, Vt = scipy.linalg.svd(hank) #s is a vector of singular values, not a matrix, Vt is already transposed
    U, s, Vt = np.linalg.svd(hank) #s is a vector of singular values, not a matrix, Vt is already transposed
    s = np.array(s)
    s1 = np.flipud(np.diff(np.flipud(s)))
    if plot == 'yes':
        #plt.figure(1)
        #plt.plot(s,'*')
        plt.plot(s1,'m.')
        #plt.yscale('log')
        plt.ylabel('Deriv. Singular Value Magnitude')
        plt.xlabel('Singular Value Entry')
        if stop:
            raise SystemExit("stopped after cadzow(plot='yes')")
    
    r = np.argmax(s1[round((p/100)*len(s1)):]) + round((p/100)*len(s1)) #% of SV's to not look at
    print('Ignoring first %d percent of singular values for cut-off' %p)
    print('Retaining %d singular values' % r)
    
    s[(r):] = 0
    sigma = scipy.linalg.diagsvd(s, m, n) #rebuilds s as sigma matrix
    hankrecon = np.matmul( np.matmul(U,sigma), Vt )
    
    ad = [] #anti-diagonal averaging algorithm
    for i in range(m-1):
        ad.append( np.mean( np.fliplr( hankrecon[:i+1,:i+1] ).diagonal()))
    ad = np.array(ad)

    ad2 = []
    for i in range(n):
        ad2.append( np.mean( np.fliplr( hankrecon[(m-1-i):,(n-1-i):] ).diagonal()))
    ad2 = np.flip(ad2)
    
    fidrecon = np.append( ad, ad2 ) #instead of rebuilding hank, just extract the fid
    return fidrecon

def plot2(spec, freq1, base, s, units = 'kHz', xi = None, xj = None, yi = None, yj = None):
    """Nice 2D plotting with all axes controlled together.
    
    spec : spectrum
    freq1 : provide an axis for F1, since data could be pseudo 2D
    base : baseline contour %
    
    s : switch for skyline or max projection or both (0,1,2)
    
    units : 'kHz' or 'ppm'
    
    xij, yij = limits for axes
    """
    
    if units == 'JRES':
        freq2 = freqaxis(spec[0,:],unit='ppm')
    else:
        freq2 = freqaxis(spec[0,:],unit=units)
        
        
    # freq1 = fiso(spec[:,0],unit=units)
    
    h = np.max(np.real(spec))
    lvls = np.linspace((base*1e-2)*h,h,30)
    
    # Set up the axes with gridspec 
    fig = plt.figure(figsize=(12, 8)) # figure size w x h
    grid = plt.GridSpec(4, 5, hspace=0.3, wspace=0.6) #4x5 grid of subplots #spacings for h and w
    main_ax = fig.add_subplot(grid[1:, 1:4]) 
    
    yplot = fig.add_subplot(grid[1:, 0], sharey=main_ax)
    xplot = fig.add_subplot(grid[0, 1:4], yticklabels=[], sharex=main_ax)
    
    main_ax.contour(freq2,freq1,(np.real(spec)),lvls,cmap='jet')
    if units == 'ppm':
        main_ax.set_xlabel('F$_{2}$ (ppm)')
        main_ax.set_ylabel("F$_{1}$ (ppm)", labelpad=-429)
    if units == 'kHz':
        main_ax.set_xlabel('F$_{2}$ (kHz)')
        main_ax.set_ylabel("F$_{1}$ (kHz)", labelpad=-429)
    if units == 'JRES':
        main_ax.set_xlabel('F$_{2}$ (ppm)')
        main_ax.set_ylabel("F$_{1}$ (Hz)", labelpad=-429)
    main_ax.invert_yaxis()
    main_ax.invert_xaxis()
    main_ax.tick_params(right = True,left = False,labelleft = False, 
                        labelright=True, which = 'both')
    main_ax.set_xlim(xi, xj) 
    main_ax.set_ylim(yi, yj)
    main_ax.minorticks_on()
    
    if s == 0:
        xplot.plot(freq2,(np.sum(np.real(spec),0)),'k') #sum
        yplot.plot(np.real(np.sum(spec,1)),freq1,'k')
    elif s==1:
        xplot.plot(freq2,(np.max(np.real(spec),0)),'k') #skyline
        yplot.plot(np.real(np.max(spec,1)),freq1,'k') #Skyline
    else:
        xplot.plot(freq2,(np.max(np.real(spec),0) / np.max(np.max(np.real(spec),0)) )+0.5,'k') #both
        xplot.plot(freq2,(np.sum(np.real(spec),0) / np.max(np.sum(np.real(spec),0))),'r') #
        yplot.plot(np.real(np.max(spec,1) / np.max(np.max(spec,1)))+0.5,freq1,'k') 
        yplot.plot(np.real(np.sum(spec,1) / np.max(np.sum(spec,1))),freq1,'r')
    
    # yplot.invert_xaxis()
    # yplot.axis('off')
    # xplot.axis('off')
    yplot.invert_xaxis()
    # s1.axis('off')
    yplot.axis('off')
    xplot.axis('off')
    main_ax.xaxis.grid(True, zorder=0)
    main_ax.yaxis.grid(True, zorder=0)
    
def plot2_inv(tau1, tau2, m, base, s, xi = None, xj = None, yi = None, yj = None):
    """Nice 2D plotting with all axes controlled together. Specifically for ILT data
    
    tau1: vector used in inversion kernel
    tau2: vector used in inversion kernel
    m : inverted matrix
    base : baseline contour %
    
    s : switch for skyline or max projection or both (0,1,2)
    
    xij, yij = limits for axes
    """
    
    h = np.max(np.real(m))
    lvls = np.linspace((base*1e-2)*h,h,30)
    
    # Set up the axes with gridspec 
    fig = plt.figure(figsize=(12, 8)) # figure size w x h
    grid = plt.GridSpec(4, 5, hspace=0.3, wspace=0.6) #4x5 grid of subplots #spacings for h and w
    main_ax = fig.add_subplot(grid[1:, 1:4])
    
    yplot = fig.add_subplot(grid[1:, 0], sharey=main_ax)
    xplot = fig.add_subplot(grid[0, 1:4], yticklabels=[], sharex=main_ax)
    
    main_ax.contour(tau1,tau2,m,lvls,cmap='jet')
    
    main_ax.set_xlabel('T$_{1}$ (s)')
    main_ax.set_ylabel("T$_{2}$ (s)", labelpad=-450)
    
    # main_ax.invert_yaxis()
    # main_ax.invert_xaxis()
    # main_ax.tick_params(right = True,left = False,labelleft = False, 
    #                     labelright=True, which = 'both')
    main_ax.set_xlim(xi, xj) 
    main_ax.set_ylim(yi, yj)
    main_ax.minorticks_on()
    main_ax.set_xscale('log')
    main_ax.set_yscale('log')
    
    if s == 0:
        xplot.plot(tau2,(np.sum(np.real(m),0)),'k') #sum
        yplot.plot(np.real(np.sum(m,1)),tau1,'k')
    elif s==1:
        xplot.plot(tau2,(np.max(np.real(m),0)),'k') #skyline
        yplot.plot(np.real(np.max(m,1)),tau1,'k') #Skyline
    else:
        xplot.plot(tau2,(np.max(np.real(m),0) / np.max(np.max(np.real(m),0)) )+0.5,'k') #both
        xplot.plot(tau2,(np.sum(np.real(m),0) / np.max(np.sum(np.real(m),0))),'r') #
        yplot.plot(np.real(np.max(m,1) / np.max(np.max(m,1)))+0.5,tau1,'k') 
        yplot.plot(np.real(np.sum(m,1) / np.max(np.sum(m,1))),tau1,'r')
    
    # yplot.invert_xaxis()
    yplot.invert_xaxis()
    # s1.axis('off')
    yplot.axis('off')
    xplot.axis('off')
    main_ax.xaxis.grid(True, zorder=0)
    main_ax.yaxis.grid(True, zorder=0)
    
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

# Adapted from the RMEA package (Simple MATLAB and Python Scripts for Multi-Exponential
# Analysis), (c) 2024 Technical University of Denmark, by Armin Afrough, Rasoul Mokhtari
# and Karen L. Feilberg. Distributed under the 3-Clause BSD License: see
# LICENSES/RMEA-BSD-3-Clause.txt. Cite as: A. Afrough, R. Mokhtari, K. L. Feilberg, Magn.
# Reson. Chem. 2024, doi:10.1002/mrc.5453.
def rmea1d(t,m,tau,lam):
    """RMEA1D Performs 1D regularized multi-exponential analysis.
    t: time points
    m: observations
    tau: kernel time vector
    lam: lambda regularization
    """
    
    A = np.exp(-np.outer(t, 1.0 / tau))
    C = np.vstack((A, lam * np.eye(A.shape[1])))
    p = np.hstack((m, np.zeros(A.shape[1])))
    x = nnls(C,p)[0]
    mc = A@x
    f = x
    return (f, mc)


def Lcurve(t, m, tau, lam):
    """
    Populate an L-curve for rmea1d and plot it.
    Returns the solution norms and residual norms, one per lambda.
    """
    n = []; rn = []
    for i,j in enumerate(lam):
        print(' %d , %.6f \n' % (i,j) )
        f, mc = rmea1d(t, m, tau, j)
        
        n.append( np.linalg.norm(f) )
        rn.append( np.linalg.norm(mc - m) )
        
    
    # plt.subplot(121)
    plt.plot(rn, n, 'c.--')
    plt.xlabel('Residual Norm')
    plt.ylabel('Solution Norm')
    plt.xscale('log')
    plt.yscale('log')
    plt.title('L Curve Optimization')
    
    # plt.subplot(122)
    # plt.plot(abs(np.diff(n)), 'c.--')
    # # plt.xlabel('Residual Norm')
    # # plt.ylabel('Solution Norm')
    # # plt.xscale('log')
    # # plt.yscale('log')
    # plt.title('L Curve Optimization')

    # Labeling loop
    for i,t in enumerate(n):
        plt.text(rn[i], n[i], f'{lam[i]: .3f}', fontsize=12)
    
    #Lcurve function should have a derivative finder
    return n, rn
    

def xcot_root(n, BT, rho, D):    # returns the nth root of x*cot(x) - b, starting with n = 0
    if BT <= 1:
        left = np.pi*n + 1e-12
        right = np.pi*(n + 1) - 1e-12
    else:
        left = np.pi*(n + 1) + 1e-12
        right = np.pi*(n + 2) - 1e-12
    # return brentq(lambda x: x/np.tan(x) - b, left, right)
    return brentq(lambda eps : -1*BT + ( (D*(( 1 - eps*(1/np.tan(eps)) )**2)) / ((rho**2)*(eps**2))), left, right)

def pore_sph(T2, n=0, BT=0.99, rho=200*1e-9, D=2.2*1e-9):
    
    eps = xcot_root(n, BT, rho, D) #root of xcotx
    # print(eps)
    # sys.exit()
    a = np.sqrt( T2*D*eps**2 )
    
    return a
    
# Adapted from the RMEA package (Simple MATLAB and Python Scripts for Multi-Exponential
# Analysis), (c) 2024 Technical University of Denmark, by Armin Afrough, Rasoul Mokhtari
# and Karen L. Feilberg. Distributed under the 3-Clause BSD License: see
# LICENSES/RMEA-BSD-3-Clause.txt. Cite as: A. Afrough, R. Mokhtari, K. L. Feilberg, Magn.
# Reson. Chem. 2024, doi:10.1002/mrc.5453.
# Modified: solved with scipy.optimize.nnls instead of cvxpy, and m's shape is checked.
def rmea2d(t1,t2,m,tau1,tau2,s1,s2,lambda_value):
    '''RMEA2D Performs 2D regularized multi-exponential analysis on 
    experimental data. 
    Quantities m are measured at discrete time points (t1,t2). Amplitudes f
    corresponding to time constants tau are computed using regularization
    parameter lambda_value. The computed data at discrete time points are 
    returned in mc.
    Developer: Armin Afrough

    m must have shape (len(t2), len(t1)). Solved as non-negative least squares
    (scipy.optimize.nnls), as RMEA's MATLAB rmea2d.m does with lsqnonneg.'''
    m = np.asarray(m)
    if m.shape != (len(t2), len(t1)):
        raise ValueError(f"m needs shape (len(t2), len(t1)) = ({len(t2)}, {len(t1)}), got {m.shape}")
    K1 = np.exp(-np.outer(t1, 1.0 / tau1)) # kernel of the 1st dimension
    K2 = np.exp(-np.outer(t2, 1.0 / tau2)) # kernel of the 2nd dimension
    U1, SS1, V1T = svds(K1,k=s1); S1 = np.diag(SS1); V1 = V1T.T; # singular value decomposition, 1st dimension
    U2, SS2, V2T = svds(K2,k=s2); S2 = np.diag(SS2); V2 = V2T.T; # singular value decomposition, 2st dimension
    U=np.kron(U1,U2)
    S=np.kron(S1,S2)
    V=np.kron(V1,V2)
    A=S@V.T # forward mapping matrix
    b=U.T@m.T.flatten() # compressing the rhs vector
    
    # Regularised problem [A; lambda*I] x = [b; 0], x >= 0
    C = np.vstack((A, lambda_value * np.eye(A.shape[1])))
    p = np.hstack((b, np.zeros(A.shape[1])))
    x = nnls(C, p, maxiter=50*C.shape[1])[0]
    f= np.reshape(x,[tau1.shape[0], tau2.shape[0]]).T
    mc=V.T@x; mc=S@mc; mc=U@mc;
    mc = np.reshape(mc,[m.shape[1], m.shape[0]]).T;
    return (f, mc)


# print('Finished!')
