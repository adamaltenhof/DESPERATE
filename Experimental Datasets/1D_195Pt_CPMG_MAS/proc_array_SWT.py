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

##Script will loop over array of Pt spectra
##Also used highest signal avg as SSIM 

##Get High SNR ref spectrum for SSIM:
gb = 5 #global gaussian broaden
p = 15 # global cadzow % cut off
zf = 2**14
q = 3 #levels to use
path = (os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()) 
os.chdir( path ) #1k scan EXP
fidcoadd = np.load('fid2k.npy')  ##Load the pre-processed 2k scan FID
fidcoadd = proc.gauss(fidcoadd,gb)
#ph = [326, 680344, -9343, 455]
ph = [326, 680344, -9343, 910]
spec = proc.phase(proc.fft(fidcoadd,zf),ph)
spec = np.real(spec)/np.max(np.real(spec))

specout, coeffin, coeffs = wave.wavelet_denoise(q, np.real(spec), 0, wave = 'bior2.2', threshold = 'mod', alpha = 0)
specout = np.real(specout)/np.max(np.real(specout))
##Move on to main loop
m = 6

os.chdir( os.path.join(path, '50') )
freq = proc.freqaxis(spec)
os.chdir( path )
#sys.exit()
l= simproc.nearest(freq,232.657) ##Allows me to change ZF and retain peak indices
k = simproc.nearest(freq,-617.789)

SSIMin =  np.zeros(m)
SSIMout =  np.zeros(m)
specrecon = np.zeros((len(spec),m),dtype='complex64')
specin = np.zeros((len(spec),m),dtype='complex64')
snrpin = np.zeros(m)
snrpout =  np.zeros(m)

#Entries for 2K scan:
SSIMin[0] = simproc.ssim(spec,spec)
snrpin[0] = simproc.snrp(spec,k,l)
specin[:,0] = spec
SSIMout[0] = simproc.ssim(spec,specout)
snrpout[0] = simproc.snrp(specout,k,l)
specrecon[:,0] = specout

for i in range(m-1):
    if i == 4:
        i = 5
    kk = 50 + i
    print(kk)
    os.chdir( os.path.join(path, str(kk)) )
    fid = proc.loadfid('fid',plot='no') 
    if i == 5:
        i = 4
    # Coadded as in proc_array_Cadzow.py, so both denoise the same inputs (the paper's Table 5 has
    # one input column). The 2021 proc.coaddg stripped the 2*DECIM-1 filter points and aligned the
    # echoes on their real-part maximum, which is coaddgen on the stripped fid; the later
    # coadd(fid, MAS='yes') gives spectra that no longer match the reference phase.
    decim = int(round(proc.read_acqus()['DECIM']))
    cpmg, fidcoadd = proc.coaddgen(fid[2*decim-1:], al='yes') #save lb for cadzow
    
    specintemp = proc.phase(proc.fft(proc.gauss(fidcoadd,gb),zf),ph)
    specin[:,i+1] = np.real(specintemp)/np.max(np.real(specintemp))
    SSIMin[i+1] = simproc.ssim(spec,specin[:,i+1]) #SSIM of raw spec
    snrpin[i+1] = simproc.snrp(specin[:,i+1] ,k,l)

    #Denoise
    specrecont, coeffin, coeffs = wave.wavelet_denoise(q, np.real(specin[:,i+1]), 0, wave = 'bior2.2', threshold = 'mod', alpha = 0)

    specrecon[:,i+1] = np.real(specrecont)/np.max(np.real(specrecont))
    SSIMout[i+1] = simproc.ssim(spec,specrecon[:,i+1])
    snrpout[i+1] = simproc.snrp(specrecon[:,i+1],k,l)

##Plotting
mpl.rcParams['font.family'] = "arial"
mpl.rcParams['font.size'] = 14

c = 1 - SSIMin[0]#0.000061038881768 #SSIMin of 2048 against itself has this difference from 1.0000
SSIMin = SSIMin + c
SSIMout = SSIMout + c

#plt.figure(1)
plt.subplot(121)
for i in range(len(snrpin)):
    plt.plot(freq,np.real(specin[:,i]) - i*np.max(np.real(specin[:,i])), label = 'SNRpp_in = %.1f , SSIM_in = %.4f' % (snrpin[i],SSIMin[i]))
plt.legend(loc='upper right')
plt.title('Noisey Spectra')
plt.xlabel('Frequency (kHz)')
plt.xlim((-900,500))
plt.gca().invert_xaxis()
plt.yticks([])
plt.minorticks_on()

#plt.figure(2)
plt.subplot(122)
for i in range(len(snrpin)):
    plt.plot(freq,np.real(specrecon[:,i]) - i*np.max(np.real(specrecon[:,i])), label = 'SNRpp_out = %.1f , SSIM_out = %.4f' % (snrpout[i],SSIMout[i]))
plt.legend(loc='upper right')
plt.title('Denoised Spectra')
plt.xlabel('Frequency (kHz)')
plt.xlim((-900,500))
plt.gca().invert_xaxis()
plt.yticks([])
plt.minorticks_on()

##Table SNR peak-peak
ns = [2048, 1024, 512, 256, 128, 64]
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
os.chdir( path )
print('Finished!')
print("-- %5.5f s Run Time --" % (time.time() - start_time))