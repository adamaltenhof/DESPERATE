"""Plots and interactive tools: contour and mesh views, 2D plots, manual phasing."""

from matplotlib.widgets import Slider, Button
import matplotlib.pyplot as plt
import numpy as np
from .io import freq_axis_f2 as freqaxis
from .processing import phase


def contour(M, stop=True):
    """Contour |M| for a quick look while debugging.

    With stop=True (the default) the script stops here, as it always has;
    pass stop=False to plot and carry on.
    """
    plt.contour(abs(M),40)
    if stop:
        raise SystemExit("stopped after contour()")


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
