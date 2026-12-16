"""Relaxation analysis: regularised multi-exponential inversion (RMEA), L-curve, pore size."""

from scipy.optimize import brentq
from scipy.optimize import nnls
from scipy.sparse.linalg import svds
import matplotlib.pyplot as plt
import numpy as np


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
