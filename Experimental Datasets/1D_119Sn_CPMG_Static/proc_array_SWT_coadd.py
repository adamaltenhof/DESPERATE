import sys
import os
sys.path.insert(0, os.path.join((os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()), '..', '..', 'functions'))
import numpy as np
import functions as proc
import simpson as simproc
import wavelet_denoise as wave
import time
import matplotlib.pyplot as plt
import matplotlib as mpl
start_time = time.time()

##Get High SNR ref spectrum for SSIM:
zf = 2048
gb = 16 #global gaussian broaden
os.chdir(os.path.join((os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()), '10')) #1k scan EXP
fid = proc.loadfid('fid',plot='no')  
cpmg, fidcoadd = proc.coadd(fid, plot='no')
#freq = proc.freqaxis(fidcoadd,SW)
fidcoadd = proc.gauss(fidcoadd,gb)
#ph = [371.283066651318, 44952.976, -1690.231670275709, 99.559]
ph = [368, 45314, -1636, 199]
spec = proc.phase(proc.fft(fidcoadd,zf),ph)
spec = np.real(spec)/np.max(np.real(spec))  ##UNCOMMENT
#plt.plot(np.real(spec))
#sys.exit()
freq = proc.freqaxis(spec)
a = simproc.nearest(freq,23.38) ##Allows me to change ZF and retain peak indices
b = simproc.nearest(freq,-175.94)

##Move on to main loop

path = (os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd())
m = 8

SSIMin =  np.zeros(m)
SSIMout =  np.zeros(m)
specrecon = np.zeros((len(spec),m),dtype='complex64')
specin = np.zeros((len(spec),m),dtype='complex64')
snrpin = np.zeros(m)
snrpout =  np.zeros(m)
for i in range(m):
    kk = 10 + i
    print(kk)
    os.chdir( os.path.join(path, str(kk)) )
    fid = proc.loadfid('fid',plot='no')  

    cpmg, fidcoadd = proc.coadd(fid, plot='no') #save lb for cadzow
    
    specintemp = proc.phase(proc.fft(proc.gauss(fidcoadd,gb),zf),ph)
    specin[:,i] = np.real(specintemp)/np.max(np.real(specintemp))
    
    SSIMin[i] = simproc.ssim(spec,specin[:,i]) #SSIM of raw spec
    snrpin[i] = simproc.snrp(specin[:,i] ,a,b)

    #Denoise
    specrecont, coeffin, coeffs = wave.wavelet_denoise(7, np.real(specintemp), 0, wave = 'bior2.2', threshold = 'mod', alpha = 0)
    
    specrecon[:,i] = np.real(specrecont)/np.max(np.real(specrecont))
    SSIMout[i] = simproc.ssim(spec,specrecon[:,i])
    snrpout[i] = simproc.snrp(specrecon[:,i],a,b)

c = 0.0004889999999999617 #SSIMin of 1024 against itself has this difference from 1.0000
SSIMin = SSIMin - c
SSIMout = SSIMout - c

##Plotting
mpl.rcParams['font.family'] = "arial"
mpl.rcParams['font.size'] = 14
mpl.rcParams['pdf.fonttype'] = 42

plt.figure(1)
for i in range(len(snrpin)):
    plt.plot(freq,np.real(specin[:,i]) - i*np.max(np.real(specin[:,i])), label = 'SNRpp_in = %.1f , SSIM_in = %.4f' % (snrpin[i],SSIMin[i]))
plt.legend(loc='upper right')
plt.title('Noisy Spectra')
plt.xlabel('Frequency (kHz)')
plt.gca().invert_xaxis()
plt.yticks([])
plt.minorticks_on()

plt.figure(2)
for i in range(len(snrpin)):
    plt.plot(freq,np.real(specrecon[:,i]) - i*np.max(np.real(specrecon[:,i])), label = 'SNRpp_out = %.1f , SSIM_out = %.4f' % (snrpout[i],SSIMout[i]))
plt.legend(loc='upper right')
plt.title('Denoised Spectra')
plt.xlabel('Frequency (kHz)')
plt.gca().invert_xaxis()
plt.yticks([])
plt.minorticks_on()

##Table SNR peak-peak
ns = [1024, 512, 256, 128, 64, 32, 16, 8]
data=[]
for i in range(len(snrpin)):
    data.append( ["%d"%ns[i],  "%.1f"%snrpin[i], "%.4f"%SSIMin[i], "%.1f"%snrpout[i], "%.4f"%SSIMout[i]] )
# create header
head = ['ns', 'SNRpp_in', 'SSIM_in', 'SNRpp_out', 'SSIM_out']
# display table
cells = [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in row] for row in data]
widths = [max([len(str(h))] + [len(r[c]) for r in cells if c < len(r)]) for c, h in enumerate(head)]
print("  ".join(str(h).rjust(w) for h, w in zip(head, widths)))
for r in cells:
    print("  ".join(v.rjust(w) for v, w in zip(r, widths)))
#generate ns counter at end

os.chdir(path)
print('Finished!')
print("-- %5.5f s Run Time --" % (time.time() - start_time))