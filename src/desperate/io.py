"""Reading TopSpin (Bruker) data and building frequency axes."""

import matplotlib.pyplot as plt
import numpy as np
import os


def read_acqus(name="acqus"):
    """Return the single-value parameters of a TopSpin acqus file as a dict.

    Keys without the ##$ prefix, e.g. read_acqus()['SW_h']. Numbers become floats,
    <text> values strings; array parameters (D, P, L, ...) are not included.
    """
    params = {}
    with open(name, mode='r') as g:
        for line in g:
            if line.startswith('##$') and '=' in line:
                key, value = line[3:].split('=', 1)
                value = value.strip()
                if value.startswith('('):
                    continue
                if value.startswith('<') and value.endswith('>'):
                    params[key] = value[1:-1]
                else:
                    try:
                        params[key] = float(value)
                    except ValueError:
                        params[key] = value
    return params


def load_fid(name,plot='no'):
    """loads Topspin FID with optional plotting"""
    
    with open("acqus", mode='r') as g:
        lines=g.readlines()
    for i in range(len(lines)):
        if lines[i].split()[0] == '##$SW_h=': #SW actual index
            SW = float(lines[i].split()[1])
        if lines[i].split()[0] == '##$DTYPA=': #TD actual index
            dt = int(lines[i].split()[1])
    DW = 1/SW
    
    with open(name, mode='rb') as f:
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


def load_ser(name,plot='no'):
    """loads Topspin 2D SER"""

    with open("acqus", mode='r') as g:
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
            
    with open("acqu2s", mode='r') as h:
        lines=h.readlines()
    for i in range(len(lines)):
        if lines[i].split()[0] == '##$TD=': #TD actual index
            td1 = int(lines[i].split()[1])
            
    with open(name, mode='rb') as f:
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


def freq_axis_f2(spec,unit='kHz'):
    "Generate the referenced frequency axis (in kHz or ppm) as an array"
    
    zfi = spec.size
    with open("acqus", mode='r') as g:
        lines = g.readlines()
    for i in range(len(lines)):
        if lines[i].startswith('##$SW_h='): #SW actual index
            SW = float(lines[i].split()[1])

    with open(os.path.join("pdata", "1", "procs"), mode='r') as h:
        lines = h.readlines()
    for i in range(len(lines)):
        if lines[i].startswith('##$OFFSET='): #Offset actual index
            OFFSET = float(lines[i].split()[1])
        if lines[i].startswith('##$SF='):
            SF = float(lines[i].split()[1])

    off = ((OFFSET*SF)-SW/2)*1e-3
    freq = np.linspace(-SW/2e3+off, SW/2e3+off, num=zfi)
    if unit == 'ppm':
        freq = (freq*1e3)/SF
    return freq


def freq_axis_f1(spec,unit='kHz'):
    """Generate the referenced F1 axis for 2D data.
    """
    
    zfi = spec.size
    with open("acqus", mode='r') as g:
        lines = g.readlines()
    for i in range(len(lines)):
        if lines[i] == '##$IN= (0..63)\n': #Assumes in0 for DW1
            DW1 = float(lines[i+1].split()[0])
    SW1 = 1/DW1 #Hz

    with open(os.path.join("pdata", "1", "proc2s"), mode='r') as h: ##Pulling from proc2
        lines = h.readlines()
    for i in range(len(lines)):
        if lines[i].startswith('##$OFFSET='): #Offset actual index
            OFFSET = float(lines[i].split()[1])
        if lines[i].startswith('##$SF='): #SW actual index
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
    return freq
