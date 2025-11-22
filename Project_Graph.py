"""
Created on Thu Apr 27 14:58:47 2023
@author: adamf

Creating graphs of values associated with a solution
of an IVP of the Klein-Gordon/Friedman ODE;
the scalar field, its first and second derivatives, 
the cosmic scale factor,its second derivative
the Hubble parameter, its first derivative
and the logs of all the above
Most importantly recreates graphs of the style of the 1988 tests
"""
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.integrate import odeint
from Project_chaos     import chaos, Hubble, dVdΦ
from Project_helper_functions import phidotp, phip, Vm

#rename a common constant c=sqrt(8π/3Mp^2)
c  = np.sqrt(np.pi*8/3)
#standard mass
m0 = 10**-5 
#the positive value of dΦ/dtp such that H(Φp=1, dΦ/dtp)=Mp
#used for testing against the 1988 graphs
y0 = phidotp(m=m0, Vs=Vm, xp=1.0, hp=1.0)


def Graph_1988(m, Vs, xp, yp, T, dt):
    """
    ----------
    m   : constant associated with V
    Vs  : V(m, Φ),   a non-negative sympy-defined function
    xp  : Φ(tp),     the initial value of the scalar field
    yp  : dΦ/dt(tp), the intial value of the derivative of the scalar field
    T   : >1 Simulation end time, in tp
    dt  : >0 Timestep increment,  in tp
    ----------
    Graphs of the natural logs of
    the terms of the Klein-Gordon equation and the cosmic scale factor,
    as graphed in the 1988 Coles/Madsen paper
    """
    #use 'chaos' to solve the IVP
    U   = chaos(m, Vs, xp, yp, T, dt)    
    
        
    #extract x=Φ, y=dΦ/dt, La=log(a) from above solution
    x  = U[:, 0]
    y  = U[:, 1]
    La = U[:, 2]
    
    t  = np.arange(1, T+dt, dt)
    h = Hubble(m, Vs, x, y)
    
    kg1 = -3*h*y
    kg2 = -dVdΦ(Vs, m, x)
    z   = kg1 + kg2
    #the remainder of 'graph1988' is dedicated to plotting
        
    #the first 1988 graphs
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Log of Terms of Klein-Gordon')
    plt.plot(t, np.log(abs(z)),   label=str('d^2Φ/dt^2'))
    plt.plot(t, np.log(abs(kg1)), label=str('3HdΦ/dt'))
    plt.plot(t, np.log(abs(kg2)), label=str('dV/dΦ'))
    plt.legend(loc=1)                   
    #loc=best is slow with large data
    plt.show()
    #note that we graph the log of the absolute value of each term,
    #so that if a term changes sign, we can still tell its magnitude
    #the event of changing signs is easily identifiable
    #on a graph with a 'crease'/'spike'
    
    #the second of the 1988 graphs
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Log of Cosmic Scale Factor')
    plt.plot(t, La)
    return
    
    
def Graph_phi_wdots(m, Vs, xp, yp, T, dt):
    """
    ----------
    m   : constant associated with V
    Vs  : V(m, Φ),   a non-negative sympy-defined function
    xp  : Φ(tp),     the initial value of the scalar field
    yp  : dΦ/dt(tp), the intial value of the derivative of the scalar field
    T   : >1 Simulation end time, in tp
    dt  : >0 Timestep increment,  in tp
    ----------
    Uses 'chaos' to solve the IVP
    Graphs the acceleration of the cosmic scale factor 
    and its log, over time
    """
    #use 'chaos' to solve the IVP
    U   = chaos(m, Vm, xp, yp, T, dt)    
    
    #extract x=Φ, y=dΦ/dt, E=e-fold number, from above solution
    x  = U[:, 0]
    y  = U[:, 1]
    
    t  = np.arange(1, T+dt, dt)
    
    #define H, d^2Φ/dt^2 over time
    h = Hubble(m, Vs, x, y)
    z = -3*h*y - dVdΦ(Vs, m, x)       
    
    
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Scalar Field Φ')
    plt.plot(t, x)
    
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('First Derivative Scalar Field Φ')
    plt.plot(t, y)
    
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Second Derivative Scalar Field Φ')
    plt.plot(t, z)
    plt.show()
    return
    

def Graph_log_phi_wdots(m, Vs, xp, yp, T, dt):
    """
    ----------
    m   : constant associated with V
    Vs  : V(m, Φ),   a non-negative sympy-defined function
    xp  : Φ(tp),     the initial value of the scalar field
    yp  : dΦ/dt(tp), the intial value of the derivative of the scalar field
    T   : >1 Simulation end time, in tp
    dt  : >0 Timestep increment,  in tp
    ----------
    Uses 'chaos' to solve the IVP
    Graphs the  logs of thescalar field 
    and its first and second derivatives over time
    ----------
    """
    #use 'chaos' to solve the IVP
    U   = chaos(m, Vm, xp, yp, T, dt)  
    
    #extract x=Φ, y=dΦ/dt from above solution
    x  = U[:, 0]
    y  = U[:, 1]
    
    
    t  = np.arange(1, T+dt, dt)
    
    #define d^2Φ/dt^2 over time
    h = Hubble(m, Vs, x, y)
    z = -3*h*y - dVdΦ(Vs, m, x) 
    
    #define the logs of Φ and its first two derivatives over time
    Lx = np.log( abs( x ) )
    Ly = np.log( abs( y ) )
    Lz = np.log( abs( z ) )
        
    #now graph these against time
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Logs of Scalar Field and its Derivatives')
    plt.plot(t, Lx, label=str('Φ') )
    plt.plot(t, Ly, label=str('dΦ/dt') )
    plt.plot(t, Lz, label=str('d^2Φ/dt^2') )
    plt.legend()
    return

    
def Graph_a_wlog(m, Vs, xp, yp, T, dt):
    """
    ----------
    m   : constant associated with V
    Vs  : V(m, Φ),   a non-negative sympy-defined function
    xp  : Φ(tp),     the initial value of the scalar field
    yp  : dΦ/dt(tp), the intial value of the derivative of the scalar field
    T   : >1 Simulation end time, in tp
    dt  : >0 Timestep increment,  in tp
    ----------
    Uses 'chaos' to solve the IVP
    Graphs the acceleration of the cosmic scale factor 
    and its log, over time
    ----------
    """
    #use 'chaos' to solve the IVP
    U   = chaos(m, Vm, xp, yp, T, dt)
    
    #extract La=log(a), E = e-fold number from above solution
    La = U[:, 2] 
    
    t  = np.arange(1, T+dt, dt)
    
    #a = exp(log(a))
    a  = np.exp(La)
        
    #graph a
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Cosmic Scale Factor')
    plt.plot(t, a)
    
    #graph log(a)
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Log of Cosmic Scale Factor')
    plt.plot(t, La)
    return
        

def Graph_adotdot_wlog(m, Vs, xp, yp, T, dt):
    """
    ----------
    m   : constant associated with V
    Vs  : V(m, Φ),   a non-negative sympy-defined function
    xp  : Φ(tp),     the initial value of the scalar field
    yp  : dΦ/dt(tp), the intial value of the derivative of the scalar field
    T   : >1 Simulation end time, in tp
    dt  : >0 Timestep increment,  in tp)
    ----------
    Uses 'chaos' to solve the IVP
    Graphs the acceleration of the cosmic scale factor 
    and its log, over time
    ----------
    """
    #use 'chaos' to solve the IVP
    U   = chaos(m, Vm, xp, yp, T, dt) 
    
    #extract x=Φ, y=dΦ/dt, La=log(a) from above solution
    x  = U[:, 0]
    y  = U[:, 1]
    La = U[:, 2]    
    
    t  = np.arange(1, T+dt, dt)
   
    A  = ( np.exp( La ) )*( c**2 )*( Vs(m, x) - y**2 ) 
    LA = La+ 2.0*np.log(c)+ np.log( abs( Vs(m, x)- y**2 ) )
    #see derivation in document for derivation of these 
    
    #graph d^2a/dt^2
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Acceleration of Cosmic Scale Factor')
    plt.plot(t, A)
   
    #graph log( d^2a/dt^2 )
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Log of Acceleration of Cosmic Scale Factor')
    plt.plot(t, LA)
    return
    

def Graph_Hubble_wdot_wlogs(m, Vs, xp, yp, T, dt):
    """
    ----------
    m   : constant associated with V
    Vs  : V(m, Φ),   a non-negative sympy-defined function
    xp  : Φ(tp),     the initial value of the scalar field
    yp  : dΦ/dt(tp), the intial value of the derivative of the scalar field
    T   : >1 Simulation end time, in tp
    dt  : >0 Timestep increment,  in tp
    ----------
    Uses 'chaos' to solve the IVP
    Graphs the Hubble Parameter, and its first derivative,
    and their logs over time
    ----------
    """
    U   = chaos(m, Vm, xp, yp, T, dt)    #use 'chaos' to solve the IVP
        
    #extract x=Φ, y=dΦ/dt, La=log(a) from above solution
    x  = U[:, 0]
    y  = U[:, 1]

    t  = np.arange(1, T+dt, dt)
    
    #define H, dH/dt over time
    h  = Hubble(m, Vs, x, y)
    dh = -1.5*( c**2 )*( y**2 )       
    #see derivation in document
        
    #graph H
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('Hubble Parameter')
    plt.plot(t, h)
    
    #graph dH/dt
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('First Derivative of Hubble Parameter')
    plt.plot(t, dh)
    
    #graph their logs
    plt.figure()
    plt.xlabel('Tp')
    plt.ylabel('logs of Hubble Parameter and its First Derivative')
    plt.plot(t, np.log( abs (h) ),  label=str('H(t)'))
    plt.plot(t, np.log( abs (dh) ), label=str('dH/dt'))
    plt.legend()
    return