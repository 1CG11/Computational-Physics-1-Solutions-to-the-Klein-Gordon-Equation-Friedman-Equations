#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May  5 16:45:33 2023

@author: cgrall
"""

from mpl_toolkits.mplot3d import Axes3D 

import numpy as np 

import matplotlib.pyplot as plt 

from scipy.integrate import solve_ivp 

  

"Below are three funcions mass , circlerad and circleflat which each produce 5 3D graphs " 

"These graphs are created by generating many smaller 2D in a specific range and then combining them" 

"mass(m,n,r,t) plots the change for a particular mass interval" 

"circlerad(m,s,t) plots the change for H_0 = M_p for different inital phi values in polar coordinates" 

"circleflat(m,s,t) plots the change for H_0 = M_p for different inital phi values in cartesian coordinates" 

  

  

def mass(m,n,r,t): 

    "m is the lowest value of the mass interval being investigated" 

    "n is the upper value of the mass interval" 

    "r is resolution or number of subplots generated for each image" 

    "t is the final time in plank times" 

     

    #defines the relevant graphs and sets them to be 3D-projections 

    fig = plt.figure() 

    ax = fig.add_subplot(111, projection='3d') #  projection='3d' of expansion  

    fig2 = plt.figure() 

    axx = fig2.add_subplot(111, projection='3d') #  projection='3d' of phi 

    fig3 = plt.figure() 

    axxx = fig3.add_subplot(111, projection='3d') #  projection='3d' of the deritive of phi 

    fig4 = plt.figure() 

    bx = fig4.add_subplot(111, projection='3d') # projection='3d' of the hubble constant  

    fig5 = plt.figure() 

    cx = fig5.add_subplot(111, projection='3d') # projection='3d' of the expansion (different colour) 

     

    "important constants and parameters including relevant interval of m defined in np.linspace" 

    c = (8.0/3.0)*np.pi 

    m= np.linspace(m,n,r) 

    T = t 

  

"define the ode that describes the freidman and klien-gordan equations" 

        def ode(t,x,m): 

        a = x[0] #log(a) 

        p = x[1] #phi 

        q = x[2] #derivative of phi 

       #hubble constant  

        h = np.sqrt(c*(0.5*q*q + 0.5*p*p*m*m)) 

        #system of ODEs 

        dldt = h 

        dpdt = q 

        dqdt = -3*(h*q + p*m*m) 

         

        return np.array([dldt,dpdt,dqdt]) 

  

"produces 3D graph by combining a 2D graph for each element in mass interval " 

    for y in range(np.size(m)): 

         

        "sets up an array of time steps " 

        t_span = np.array([0,T]) 

        t = np.linspace(t_span[0], t_span[-1], int(1e5)) 

         

        "inital conditions" 

        x0 = np.array([0,1,1]) 

         

        "passes inital conditions and ode through solve_ivp" 

        soln = solve_ivp(ode, t_span, x0, t_eval=t, args=(m[y],)) 

         

        "solutions generated" 

        p = soln.y[ 1] #phi 

        q = soln.y[ 2] #deritive of phi 

        h = np.sqrt(c*(0.5*q**2 + 0.5*(m[y]*p)**2)) #hubble constant  

         

        "assigns each of the 3D graphs to a particular output" 

        ax.plot(t,(abs(soln.y[0])),zs=[m[y]],zdir="y" ,color=plt.cm.viridis(y/np.size(m))) 

        cx.plot(t,dq,zs=[m[y]],zdir="y" ,color=plt.cm.viridis(y/np.size(m))) 

        axx.plot(t,p,zs=[m[y]],zdir="y" ,color=plt.cm.viridis(y/np.size(m))) 

        axxx.plot(t,q,zs=[m[y]],zdir="y" ,color=plt.cm.viridis(y/np.size(m))) 

        bx.plot(t,np.log(h),zs=[m[y]],zdir="y" ,color=plt.cm.coolwarm(y/np.size(m))) 

         

         

    ax.view_init(elev=30, azim=210) 

  

    ax.set_xlabel("time") 

    ax.set_ylabel("mass") 

    ax.set_zlabel("e-folds of inflation ") 

    plt.show() 

  

    cx.view_init(elev=30, azim=30) 

    #cx.title("second deritive of phi") 

    cx.set_xlabel("time") 

    cx.set_ylabel("mass") 

    cx.set_zlabel(" inflation ") 

    plt.show() 

  

    axx.view_init(elev=30, azim=210) 

    #plt.title("phi") 

    axx.set_xlabel("time") 

    axx.set_ylabel("mass") 

    axx.set_zlabel("inflation ") 

    plt.show() 

  

    axxx.view_init(elev=30, azim=210) 

    #axxx.title("deritive of phi") 

    axxx.set_xlabel("time") 

    axxx.set_ylabel("mass") 

    axxx.set_zlabel(" inflation ") 

    plt.show() 

  

    bx.view_init(elev=30, azim=210) 

    #bx.title("Hubble constant") 

    bx.set_xlabel("time") 

    bx.set_ylabel("mass") 

    bx.set_zlabel("inflation ") 

    plt.show() 

    return 

  

  

  

  

  

  

  

def circlerad(M,s,t):  

    "M sets the mass of the scalar field" 

    "s defines the number of slices we divide the interval from (-pi,pi)." 

    "t determines the final plank time the programe runs to" 

    "the graphs are plotted radially , the angle k determines the postion of a particular slice" 

     

    #defines the relavent graphs and sets them to be 3D projections. 

    fig = plt.figure() 

    ax = fig.add_subplot(111, projection='3d') #  projection='3d' of expansion 

    fig2 = plt.figure() 

    axx = fig2.add_subplot(111, projection='3d') # projection='3d' of phi 

    fig3 = plt.figure() 

    axxx = fig3.add_subplot(111, projection='3d') # projection='3d' of derivative of phi 

    fig4 = plt.figure() 

    bx = fig4.add_subplot(111, projection='3d') #  projection='3d' of hubble constant  

    fig5 = plt.figure() 

    cx = fig5.add_subplot(111, projection='3d') #  projection='3d' of expansion 

    c = (8.0/3.0)*np.pi 

    k= np.linspace(-np.pi, np.pi, s) 

    m=M 

    r = np.sqrt(4*np.pi/3) 

    T =t 

     

"produces 3D graph by combining a 2D graph for each element in mass interval " 

    def ode(t,x): 

        a = x[0] #log(a) 

        p = x[1] #phi 

        q = x[2] #derivative of phi 

       #hubble constant  

        h = np.sqrt(c*(0.5*q*q + 0.5*p*p*m*m)) 

        #system of ODEs 

        dldt = h 

        dpdt = q 

        dqdt = -3*(h*q + p*m*m) 

         

        return np.array([dldt,dpdt,dqdt]) 

     

"produces 3D graph by combining a 2D graph for each element in angle interval " 

    for y in range(np.size(k)): 

         

        "sets up an array of time steps " 

        t_span = np.array([0,T]) 

        t = np.linspace(t_span[0], t_span[-1], int(1e4)) 

         

        "sets inital conditions in terms of angle k and passes inital conditions and ode through solve_ivp" 

        x0 = np.array([0,r*np.sin(k[y])/m,r*np.cos(k[y])]) 

        soln = solve_ivp(ode, t_span, x0, t_eval=t) 

         

        "assigns the relevent solutions of the ode"  

        p = soln.y[ 1] #phi 

        q = soln.y[ 2] #deritive of phi 

        h = np.sqrt(c*(0.5*q**2 + 0.5*(m*p)**2)) #hubble constant  

        dq = -(3*h*q + p*m*m) #second deritive of phi 

         

         

        "assigns each of the 3D graphs to a particular output" 

        ax.plot(t*np.sin(k[y]),(abs(soln.y[0])),t*np.cos(k[y]),zdir="y" ,color=plt.cm.viridis(y/np.size(k))) 

        cx.plot(t*np.sin(k[y]),(abs(soln.y[0])),t*np.cos(k[y]),zdir="y" ,color=plt.cm.coolwarm(y/np.size(k))) 

        axx.plot(t*np.sin(k[y]),dq,t*np.cos(k[y]),zdir="y" ,color=plt.cm.coolwarm(y/np.size(k))) 

        axxx.plot(t*np.sin(k[y]),q,t*np.cos(k[y]),zdir="y" ,color=plt.cm.coolwarm(y/np.size(k))) 

        bx.plot(t*np.sin(k[y]),np.log(h),t*np.cos(k[y]),zdir="y" ,color=plt.cm.coolwarm(y/np.size(k))) 

         

         

    ax.view_init(elev=30, azim=210) 

  

    ax.set_xlabel("time") 

    ax.set_ylabel("angle") 

    ax.set_zlabel("e-folds of inflation ") 

    plt.show() 

  

    cx.view_init(elev=30, azim=30) 

    #cx.title("expansion") 

    cx.set_xlabel("time") 

    cx.set_ylabel("angle") 

    cx.set_zlabel("e-folds of inflation ") 

    plt.show() 

  

    axx.view_init(elev=30, azim=210) 

    #axx.title("phi") 

    axx.set_xlabel("time") 

    axx.set_ylabel("angle") 

    axx.set_zlabel("e-folds of inflation ") 

    plt.show() 

  

    axxx.view_init(elev=30, azim=210) 

    #axxx.title("deritive of phi") 

    axxx.set_xlabel("time") 

    axxx.set_ylabel("angle") 

    axxx.set_zlabel("e-folds of inflation ") 

    plt.show() 

  

    bx.view_init(elev=30, azim=210) 

    #bx.title("Hubble constant") 

    bx.set_xlabel("time") 

    bx.set_ylabel("angle") 

    bx.set_zlabel("e-folds of inflation ") 

    plt.show() 

    return 

  

  

  

  

  

  

def circleflat(M,s,t): 

     

    "M sets the mass of the scalar field" 

    "s defines the number of slices we divide the interval from (-pi,pi)." 

    "t determines the final plank time the programe runs to" 

    "the 3D graphs are plotted with angle k as x-axis,time as y-axis, expansion as z-axis" 

    fig = plt.figure() 

    ax = fig.add_subplot(111, projection='3d') #  projection='3d' of expansion 

    fig2 = plt.figure() 

    axx = fig2.add_subplot(111, projection='3d') # Add projection='3d' of phi 

    axxx =fig3.plot.figure() 

    axxx = fig3.add_subplot(111, projection='3d') # Add projection='3d' of deritive of phi 

    fig4 = plt.figure() 

    bx = fig4.add_subplot(111, projection='3d') # Add projection='3d' of hubble constant  

    fig5 = plt.figure() 

    cx = fig5.add_subplot(111, projection='3d') # Add projection='3d' of second deritive of phi 

    c = (8.0/3.0)*np.pi 

    k= np.linspace(-np.pi, np.pi, s) 

    m=M 

    r = np.sqrt(4*np.pi/3) 

    T = t 

  

    def ode(t,x): 

        a = x[0] #log(a) 

        p = x[1] #phi 

        q = x[2] #derivative of phi 

       #hubble constant  

        h = np.sqrt(c*(0.5*q*q + 0.5*p*p*m*m)) 

        #system of ODEs 

        dldt = h 

        dpdt = q 

        dqdt = -3*(h*q + p*m*m) 

         

        return np.array([dldt,dpdt,dqdt]) 

     

"produces 3D graph by combining a 2D graph for each element in angle interval " 

    for y in range(np.size(k)): 

         

        "sets up an array of time steps" 

        t_span = np.array([0,T]) 

        t = np.linspace(t_span[0], t_span[-1], int(1e6)) 

         

        "sets the inital conditions with respect to the angle k, H_0 fixed as M_p" 

        x0 = np.array([0,r*np.sin(k[y])/m,r*np.cos(k[y])]) 

        "passes inital conditions and ode through solve_ivp to produce a solution to the ode" 

        soln = solve_ivp(ode, t_span, x0, t_eval=t) 

         

        p = soln.y[ 1] # phi 

        q = soln.y[ 2] #deritive of phi 

        h = np.sqrt(c*(0.5*q**2 + 0.5*(m*p)**2)) #hubble constant 

        dq = -(3*h*q + p*m*m) # second deritive of phi 

         

        "assigns each of the 3D graphs to a particular output" 

        ax.plot(t,(abs(soln.y[0])),zs=[k[y]],zdir="y" ,color=plt.cm.viridis(y/np.size(k))) 

        cx.plot(t,dq,zs=[k[y]],zdir="y" ,color=plt.cm.coolwarm(y/np.size(k))) 

        axx.plot(t,p,zs=[k[y]],zdir="y" ,color=plt.cm.viridis(y/np.size(k))) 

        axxx.plot(t,q,zs=[k[y]],zdir="y" ,color=plt.cm.viridis(y/np.size(k))) 

        bx.plot(t,np.log(h),zs=[k[y]],zdir="y" ,color=plt.cm.coolwarm(y/np.size(k))) 

         

         

    ax.view_init(elev=30, azim=210) 

  

    ax.set_xlabel("time") 

    ax.set_ylabel("angle") 

    ax.set_zlabel("e-folds of inflation ") 

    plt.show() 

  

    cx.view_init(elev=30, azim=30) 

    #cx.title("second d 