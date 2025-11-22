"""
Created on Fri Apr 28 16:37:38 2023
@author: adamf

Defining functions based on 'chaos',
to plot the e-folds of inflation 
against initial conditions a 2d input space
Throughout {x, y, z, La, fp} denote {Φ, dΦ/dt, d^Φ/dt^2, log(a), f(tp)} respectively
Vs is a sympy-defined version of a potential V(m, Φ)
"""
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.integrate   import odeint
from Project_chaos     import chaos, Hubble, dVdΦ
from Project_helper_functions import phidotp, phip, Vm

#rename a common constant c=sqrt(8π/3Mp^2)
c  = np.sqrt(np.pi*8/3)
#standard mass
m0 = 10**-5 
#the positive value of dΦ/dtp such that H(Φp=1, dΦ/dtp)=Mp
#used for testing against the 1988 graphs
y0 = phidotp(m=m0, Vs=Vm, xp=1.0, hp=1.0)
#R1 is the radius of the 'circle' of solutions {Φp, dΦ/dtp}
#such that Hp=Mp
R1 = ( (3/4) * (1/np.pi) )**0.5


def graph_3d_Vm(m, hp, T, dt, dr, dtheta):
    """
    ----------
    m      : constant associated with V
    hp     : >0, initial value of the Hubble Parameter
    T      : >1 Simulation end time, in tp
    dt     : >0 Timestep increment,  in tp
    dr     : >0 increment of r
    dtheta : >0 increment of theta
    ----------
    Assumes V(m, Φ) = Vm(m, Φ) = 1/2 m^2 Φ^2
    Returns a 3-d graph of the e-fold number
    over the initial conditons [Φp, dΦ/dtp]
    such that H(tp) <= hp,
    a circle in the input space [mΦp, dΦ/dtp]
    ----------
    """
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # Create a mesh in polar coordinates
    r = np.arange(0, hp*(3/(4*np.pi))**0.5 + dr, dr)
    p = np.arange(0, 2*np.pi+ dtheta, dtheta)
    R, P = np.meshgrid(r, p)
    
    # Express the mesh in the cartesian system.
    X, Y = R*np.cos(P)/m, R*np.sin(P)
    
    #now for each choice of x, y
    #compute the e-folds of inflation acheived in T
    z = np.zeros( len(r)*len(p))
    Z = z.reshape( len(p), len(r) )
    for i in range(len(r)):
        for j in range(len(p)):
            x = r[i]*np.cos(p[j])/m
            y = r[i]*np.sin(p[j])
            Z[j][i] = chaos(m, Vm, x, y, T, dt)[-1][2]
            
    #plot the surface of e-folds over the cartesian coordinates
    ax.plot_surface(X, Y, Z, cmap="plasma", linewidth=0, alpha=0.7)
    
    #planar contours, subject to removal
    #because they clutter the plot
    #ax.contourf(X, Y, Z, zdir='z', offset=0*Z.max(), cmap='coolwarm')
    #ax.contourf(X, Y, Z, zdir='x', offset=-1.2*(hp*(3/(4*np.pi))**0.5)/m, cmap='coolwarm')
    #ax.contourf(X, Y, Z, zdir='y', offset= 1.2*(hp*(3/(4*np.pi))**0.5),   cmap='coolwarm')
    
    ax.set_xlabel('Φ(tp)')
    ax.set_ylabel('dΦ/dt (tp)')
    ax.set_zlabel('e-folds of inflation')
    ax.view_init(elev=20., azim=-35, roll=0)
    plt.show()
    return
        

def Graph_3d(m, Vs, xmin, xmax, dx, ymin, ymax, dy, T, dt):
    """
    ----------
    m    : constant associated with potential V
    Vs   : non-negative, sympy-defined function
    xmin :        minimum value of Φp to be tested
    xmax : >xmin  maximum value of Φp to be tested
    dx   : >0     increment between Φ values
    ymin :        minimum value of dΦ/dtp to be tested
    ymax : >ymin  maximum value of dΦ/dtp to be tested
    dy   : >0     increment between dΦ/dtp values
    T    : >1 Simulation end time, in tp
    dt   : >0 Timestep increment,  in tp
    ----------
    Returns a 3-d plot of the e-fold number
    over the initial a rectangular region
    in the input space [Φp, dΦ/dtp]
    ----------
    """
    #create a meshgrid of inputs x,y
    x = np.arange(xmin, xmax+dx, dx)
    y = np.arange(ymin, ymax+dy, dy)
    X, Y = np.meshgrid(x, y)
    
    #for each pair of inputs x,y
    #calculate the e-folds of inflation acheived
    z = np.zeros( len(x)*len(y) )
    Z = z.reshape( (len(y), len(x)) )
    for i in range(len(y)):
        for j in range(len(x)):
            Z[i][j] = chaos(m, Vs, x[j], y[i], T, dt)[-1][2]
            
    fig = plt.figure()
    ax = plt.axes(projection='3d')
    
    #plot the surface of e-folds over the cartesian coordinates
    ax.plot_surface(X, Y, Z, cmap="plasma", linewidth=0, alpha=0.7)
    ax.set_xlabel('Φ(tp)')
    ax.set_ylabel('dΦ/dt (tp)')
    
    
    
    #planar contours, subject to removal
    #because they clutter the plot
    #ax.contourf(X, Y, Z, zdir='z', offset=1*Z.min(), cmap='coolwarm')
    #ax.contourf(X, Y, Z, zdir='x', offset=-1.2*xmax, cmap='coolwarm')
    #ax.contourf(X, Y, Z, zdir='y', offset= 1.2*ymax, cmap='coolwarm')
    plt.show()
    return