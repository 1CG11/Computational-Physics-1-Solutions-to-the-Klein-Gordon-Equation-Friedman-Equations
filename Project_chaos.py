"""
Created on Wed Apr 26 12:07:52 2023
@author: adamf

Defining the 'chaos' function and its pre-requisites
Throughout {x, y, z, La, fp} denote {Φ, dΦ/dt, d^Φ/dt^2, log(a), f(tp)}
Vs is a sympy-defined version of a potential V(m, Φ)
"""
import numpy as np
import sympy as sp
from scipy.integrate import odeint

#rename a common constant c=sqrt(8π/3Mp^2)
c  = np.sqrt(np.pi*8/3)
#standard mass
m0 = 10**-5 

def chaos(m, Vs, xp, yp, T, dt):
    """
    ----------
    m  : constant associated with V
    Vs : V(m, Φ),   a non-negative sympy function
    xp : Φ(tp),     the initial value of the scalar field
    yp : dΦ/dt(tp), the intial value of the derivative of the scalar field
    T  : >1  Simulation end time, in tp
    dt : >0  Timestep increment,  in tp
    ----------
    Uses odeint to solve the ODE IVP
    given by xp, yp, and the Friedmann and Klein-Gordon equations
    and returns an array of [Φ, dΦ/dt, log(a)] over time.
    The log( a(T) ) is referred to as the e-fold number,
    the number of times the Cosmic Scale Factor 
    increased by a factor of e.
    It is the entry [-1][2] of the chaos output.
    ----------
    """
    def deriv(u, t):
        return DERIV(Vs, m, u, t) 
    
    t   = np.arange(1, T+dt, dt)    
    #time axis over which to evaluate
    Lap = 0.0                       
    #ap=1, so Lap=log(ap)=0
    up  = [xp, yp, Lap]             
    #initial vector u = [Φ, dΦ/dt, log(a)]
    
    U   = odeint(deriv, up, t)      
    #solve the IVP
    return U

   



def DERIV(Vs, m, u, t):
    """
    ----------
    m  : constant associated with V
    Vs : V(m, Φ),   a non-negative sympy function
    u  : [Φ, dΦ/dt, log(a)]
    t  : time axis over which to evaluate
    ----------
    Returns [dΦ/dt, d^2Φ/dt^2, d(log(a))/dt]
    Calculated according to the Friedman and Klein-Gordon equations
    ----------
    """
    def V(m, x):                    
        return float( Vs(m, x) ) 
    #returns a float answer of Vs
    #behaves better inside other functions
    
    h   = Hubble(m, V, u[0], u[1])              
    #Friedmann
    y   = u[1]                                  
    #simply the derivative
    z   = -3.0*h*(u[1]) - dVdΦ(Vs, m, u[0])     
    #Klein-Gordon
    return [y, z, h]



def Hubble(m, V, x, y):
    """
    ----------
    m  : m          constant associated with V
    V  : V(m, Φ)    a non-negative function, the potential
    x  : Φ          the value of the scalar field
    y  : dΦ/dt      the value of the derivative of the scalar field
    ----------
    Returns the Hubble parameter
    Defined as sqrt( (8π/3Mp^2)*(1/2 *(dΦ/dt)^2  + V(m, Φ)))
    """
    h = c*( ( 0.5*(y**2) + V(m, x) )**0.5 )
    #from Friedmann
    return h



def dVdΦ(Vs, m, x):
    """
    ----------
    m  : m          constant associated with V
    Vs : V(m, Φ)    a non-negative sympy function
    x  : Φ          the value of the scalar field
    ----------
    Returns the derivative of V(m, Φ) with respect to Φ
    Calculated symbolically using sympy
    This is the reason that we request a sympy-defined V
    ----------
    """
    pot  = Vs(m, sp.symbols('Φ'))               
    #creates a symbolic version of the functionV(m, Φ)
    dpot = sp.diff(pot, sp.symbols('Φ'))        
    #differenciate this symbolic function wrt Φ
    f    = sp.lambdify(sp.symbols('Φ'), dpot)   
    #turn the derivative into a numeric function
    #now return evaluated at x
    return f(x)
