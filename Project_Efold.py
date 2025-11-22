"""
Created on Wed Apr 26 12:29:37 2023
@author: adamf

Defining functions based on 'chaos',
to plot e-folds of inflation against initial conditions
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


def BP1(m, Vs, yp, xmin, xmax, dx, T, dt):
    """
    ----------
    m    : constant associated with V
    Vs   : V(m, Φ),   a non-negative sympy-defined function
    yp   : dΦ/dt(tp), the intial value of the derivative of the scalar field
    xmin : minimum value of Φ(tp) to be tested
    xmax : maximum value of Φ(tp) to be tested
    dx   : increment between test values of Φ(tp)
    T    : >0 Simulation end time, in tp
    dt   : >0 Timestep increment,  in tp
    ----------
    Runs 'chaos' for each Φ(tp) in arange[xmin, xmax+dx, dx]
    Plots the e-fold number as a function of Φ(tp)
    ----------
    """
    #define the choices of Φ(tp) to test
    X = np.arange(xmin, xmax+dx, dx)
    
    #for each initial condition, solve the ODE with 'chaos'
    Z = np.zeros(len(X))
    for i in range(len(X)):
        Z[i] = chaos(m, Vs, X[i], yp, T, dt)[-1][2]
    
    #graph e-folds, over time
    plt.figure()
    plt.xlabel('Φ(tp)')
    plt.ylabel('e-folds of inflation')
    plt.plot(X, Z)
    
    #define the sufficient inflation to graph
    si= np.zeros(len(X))
    si= si+60
    plt.plot(X, si, label=str('sufficient inflation'))
    plt.legend(loc=2)
    return


def AntiBP1(m, Vs, xp, ymin, ymax, dy, T, dt):
    """
    ----------
    m    : constant associated with V
    Vs   : V(m, Φ),   a non-negative sympy function
    xp   : dΦ/dt(tp), the intial value of the derivative of the scalar field
    ymin : minimum value of dΦ/dt(tp) to be tested
    ymax : maximum value of dΦ/dt(tp) to be tested
    dy   : increment between test values of dΦ/dt(tp)
    T    : >0 Simulation end time, in tp
    dt   : >0 Timestep increment,  in tp
    ----------
    Runs 'chaos' for each dΦ/dt(tp) in arange[ymin, ymax, dy]
    Plots the inflation as a function of dΦ/dt(tp)
    ----------
    """
    #define the choices of dΦ/dt (tp) to test
    Y = np.arange(ymin, ymax+dy, dy)
    
    #for each initial condition, solve the ODE with 'chaos'
    Z = np.zeros(len(Y))
    for i in range(len(Y)):
        Z[i] = chaos(m, Vs, xp, Y[i], T, dt)[-1][2]
    
    #graph e-folds, over time
    plt.figure()
    plt.xlabel('dΦ/dt(tp)')
    plt.ylabel('e-folds of inflation')
    plt.plot(Y, Z)
    
    #define the sufficient inflation to graph
    si= np.zeros(len(Y))
    si= si+60
    plt.plot(Y, si, label=str('sufficient inflation'))
    plt.legend(loc=2)
    return


def circumference(m, hp, dtheta, T, dt):
    """
    ----------
    m      : constant associated with V
    hp     : H(tp), >0  the initial value of the Hubble parameter
    dtheta : >0 increment of Theta along the circle
    T      : >1 Simulation end time, in tp
    dt     : >0 Timestep increment,  in tp
    ----------
    Assumes the standard massive potential Vm(m, Φ)= 0.5 m^2 Φ^2
    Runs chaos on pairs of inputs (Φ(tp) ,dΦ/dt(tp))
    that lie on the circular solution curve to:
        hp = H(xp, yp) = sqrt(8π/3Mp^2)*sqrt(0.5*y^2 + V(m, xp))
    which is the circle:
        ( dΦ/dt(tp) )^2 + ( m*Φ(tp) )^2 = ( hp/ sqrt(2)*c )^2
    Graphs the e-folds underwent in T, 
    over the circumference of this circle
    """
    #define the choices of Theta
    Theta  = np.arange(0.0, 2*np.pi + dtheta, dtheta)
    
    #radius of this 'circle'
    R      = (2**0.5)*hp/c
    
    #for each initial condition, solve the ODE with 'chaos'
    E     = np.zeros(len(Theta))
    for i in range(len(Theta)):
        x = R*np.cos( Theta[i] )/m
        y = R*np.sin( Theta[i] )
        E[i] = chaos(m, Vm, x, y, T, dt)[-1][2]
    
    #graph e-folds, over time
    plt.figure()
    plt.xlabel('Angle ')
    plt.ylabel('e-folds of inflation')
    plt.plot(Theta, E)
    
    #define the sufficient inflation to graph
    si = np.zeros(len(Theta))
    si = si + 60
    plt.plot(Theta, si, label=str('sufficient inflation'))
    plt.legend(loc=8)
    return



def BP1_M(M, Vs, yp, xmin, xmax, dx, T, dt):
    """
    ----------
    M    : array of constants associated with V
    Vs   : V(m, Φ),   a non-negative sympy-defined function
    yp   : dΦ/dt(tp), the intial value of the derivative of the scalar field
    xmin : minimum value of Φ(tp) to be tested
    xmax : maximum value of Φ(tp) to be tested
    dx   : increment between test values of Φ(tp)
    T    : >1 Simulation end time, in tp
    dt   : >0 Timestep increment,  in tp
    ----------
    Runs 'chaos' for each Φ(tp) in arange[xmin, xmax+dx, dx]
    and for each m in M, witu dΦ/dt(tp) fixed
    Plots the inflation as a function of Φ(tp)
    ----------
    """
    #define the choices of Φ(tp) to test
    X = np.arange(xmin, xmax+dx, dx)
    
    #set up graph
    plt.figure()
    plt.xlabel('Φ(tp)')
    plt.ylabel('e-folds of inflation')
    
    #for each choice of m,
    #for each choice of Φ(tp),
    #evaluate the number of e-folds acheived
    #then plot against the choice of Φ(tp), 
    #labelled with the choice of m
    Z = np.zeros(len(X))
    for i in range(len(M)):                     
        for j in range(len(X)):                 
            Z[j] = chaos(M[i], Vs, X[j], yp, T, dt)[-1][2]                   
        plt.plot(X, Z, label=str('m='+str(M[i])))
    
    #now define the sufficient inflation to graph
    si = np.zeros(len(X))
    si = si + 60
    plt.plot(X, si, label=str('sufficient inflation'))
    plt.legend(loc=1)                            
    #loc=best is slow with large data volume
    return


def AntiBP1_M(M, Vs, xp, ymin, ymax, dy, T, dt):
    """
    ----------
    M    : array of constants associated with V
    Vs   : V(m, Φ),   a non-negative sympy-defined function
    xp   : Φ(tp), the intial value of the scalar field
    ymin : minimum value of dΦ/dt(tp) to be tested
    ymax : maximum value of dΦ/dt(tp) to be tested
    dy   : increment between test values of dΦ/dt(tp)
    T    : >1 Simulation end time, in tp
    dt   : >0 Timestep increment,  in tp
    ----------
    Runs 'chaos' for each dΦ/dt(tp) in arange[ymin, ymax+dy, dy]
    and for each m in M, with Φ(tp) fixed
    Plots the inflation as a function of dΦ/dt(tp)
    ----------
    """
    #define the choices of dΦ/dt(tp) to test
    Y = np.arange(ymin, ymax+dy, dy)
    
    #set up graph
    plt.figure()
    plt.xlabel('Φ(tp)')
    plt.ylabel('e-folds of inflation')
    
    #for each choice of m,
    #for each choice of dΦ/dt(tp),
    #evaluate the number of e-folds acheived
    #then plot against the choice of dΦ/dt(tp), 
    #labelled with the choice of m
    Z = np.zeros(len(Y))
    for i in range(len(M)):                     
        for j in range(len(Y)):                 
            Z[j] = chaos(M[i], Vs, xp, Y[j], T, dt)[-1][2]                
        plt.plot(Y, Z, label=str('m='+str(M[i])))
    
    #now define the sufficient inflation to graph
    si = np.zeros(len(Y))
    si = si + 60
    #plt.plot(Y, si, label=str('sufficient inflation'))
    plt.legend(loc=1)                            
    #loc=best is slow with large data volume
    return


def circumference_M(M, hp, dtheta, T, dt):
    """
    ----------
    M      : an array of constants associated with V
    hp     : H(tp), >0  the initial value of the Hubble parameter
    dtheta : the increment of Theta along the circle
    T      : >1 Simulation end time, in tp
    dt     : >0 Timestep increment,  in tp
    ----------
    Assumes the standard massive potential Vm(m, Φ)= 0.5 m^2 Φ^2
    For each m in M
    Runs chaos on pairs of inputs (Φ(tp) ,dΦ/dt(tp))
    that lie on the circular solution curve to:
        hp = H(xp, yp) = sqrt(8π/3Mp^2)*sqrt(0.5*y^2 + V(m, xp))
    which is the circle:
        ( dΦ/dt(tp) )^2 + ( m*Φ(tp) )^2 = ( hp/ sqrt(2)*c )^2
    For each m in M, graphs the inflation underwent in T, 
    over the circumference of this circle
    """
    #define the choices of Theta
    Theta  = np.arange(0.0, 2*np.pi + dtheta, dtheta)
    
    #radius of this 'circle'
    R  = (2**0.5)*hp/c
    
    #set up graph
    plt.figure()
    plt.xlabel('Angle')
    plt.ylabel('e-folds of inflation')
    
    #for each choice of m,
    #for each choice of Theta,
    #evaluate the number of e-folds acheived
    #then plot against the choice of Theta, 
    #labelled with the choice of m
    E  = np.zeros(len(Theta))
    for j in range(len(M)):
        for i in range(len(Theta)):
            x = R*np.cos( Theta[i] )/M[j]
            y = R*np.sin( Theta[i] )
            E[i] = chaos(M[j], Vm, x, y, T, dt)[-1][2]
        plt.plot(Theta, E, label=str('m=')+str(M[j]))
    
    #define the sufficient inflation to graph
    si = np.zeros(len(Theta))
    si = si + 60
    #plt.plot(Theta, si, label=str('sufficient inflation'))
    plt.legend(loc=8)
    return
