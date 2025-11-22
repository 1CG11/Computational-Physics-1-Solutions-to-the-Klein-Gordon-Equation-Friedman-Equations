"""
Created on Wed Apr 26 12:18:37 2023
@author: adamf

Defining functions to aid the use of 'chaos'
Throughout {x, y, z, La, fp} denote {Φ, dΦ/dt, d^Φ/dt^2, log(a), f(tp)}
Vs is a sympy-defined version of a potential V(m, Φ)
"""
import numpy as np
import sympy as sp

#rename a common constant c=sqrt(8π/3Mp^2)
c  = np.sqrt(np.pi*8/3)
#standard mass
m0 = 10**-5               


def phidotp(m, Vs, xp, hp):
    """
    ----------
    m  : constant associated with V
    Vs : V(m, Φ),   a non-negative sympy-defined function
    xp : Φ(tp),     the initial value of the scalar field
    hp : H(tp), >0  the initial value of the Hubble parameter
    ----------
    Returns the positive value of yp such that:
        hp = H(xp, yp) = sqrt(8π/3Mp^2)*sqrt(0.5*y^2 + V(m, xp))
    ----------
    Designed to be used as the input 'yp' in 'chaos', 
    when we wish to fix xp and hp,
    as was done in the 1988 paper.
    ----------
    """
    if Vs(m, xp) < 0:
        print(str('Negative potentials are not supported'))
        return

    elif Vs(m, xp) > (hp/c)**2:
         print(str('xp outside of allowable range; H(xp, yp=0)>hp'))
         return

    else:
        yp = (2.0*((hp/c)**2 - float(Vs(m, xp))))**0.5
        return yp

def phip(m, yp, hp):
    """
    ----------
    m  : constant associated with Vm
    yp : dΦ/dt(tp), the initial value of the scalar field's derivative
    hp : H(tp), >0  the initial value of the Hubble parameter
    ----------
    Assumes V(m, Φ) = Vm(m, Φ) = 0.5 m^2 Φ^2
    since in general we cannot easily get the inverse of the potential
    
    Returns the positive value of xp such that:
        hp = H(xp, yp) = sqrt(8π/3Mp^2)*sqrt(0.5*y^2 + Vm(m, xp))
    ----------
    Designed to be used as the input 'xp' in 'chaos', 
    when we wish to fix yp and hp, assuming V = Vm
    ----------
    """
    if (0.5*( yp**2 ) )**0.5 > hp/c:
        print(str('yp outside of allowbale range; H(xp, yp=0)>hp'))
        return
    
    else:
        x = ( ( 2*( hp/c )**2 - yp**2 )**0.5 )/m
        return x


def Vm(m, x):
    """
    ----------
    m : constant associated with V
    x : Φ, the scalar field
    ----------
    the standard massive potential Vm(m, Φ)= 0.5 m^2 Φ^2
    ----------
    """
    return 0.5*(m**2)*(x**2)

#the second potential in the 1988 paper
def V4(m, x):
    return 0.25*(m**2)*(x**4)

#a cos function that approximates the standard quadratic
#for small x
def Vcos(m, x):
    return (m**2)*(1-sp.cos(x))

#a double-welled quartic that approximates the V4 potential
#for large x
def V44(m, x):
    return 0.25*(m**2)*((x-1)**2)*((x+1)**2)
