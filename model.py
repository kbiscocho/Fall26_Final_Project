"""Supplied model and derivatives; coordinates q=(log a,log b,c)."""
import numpy as np
TRUTH=np.array([np.log(2.),np.log(.8),.5])
START=np.array([np.log(1.5),np.log(.6),.4])

def model(q,t):
    a,b=np.exp(q[:2]); return a*np.exp(-b*np.asarray(t))+q[2]

def jacobian(q,t):
    t=np.asarray(t); a,b=np.exp(q[:2]); e=np.exp(-b*t)
    return np.column_stack((a*e,-a*b*t*e,np.ones_like(t)))

def data(T=4.,seed=589,sigma=.001,n=40):
    t=np.linspace(0,T,n)
    return t,model(TRUTH,t)+np.random.default_rng(seed).normal(0,sigma,n)

def objective(q,t,z):
    r=model(q,t)-z
    return float(.5*r@r)

def gradient(q,t,z):
    return jacobian(q,t).T@(model(q,t)-z)

def exact_data():
    t=np.array([0.,1.,2.]); return t,model(TRUTH,t)

def physical(q):
    return np.r_[np.exp(q[:2]),q[2]]

def closed_form(t,z):
    """Independent noiseless check; equally spaced times starting at zero."""
    h=t[1]-t[0]; ratio=(z[1]-z[2])/(z[0]-z[1])
    b=-np.log(ratio)/h; a=(z[0]-z[1])/(1-ratio); c=z[0]-a
    return np.array([np.log(a),np.log(b),c])
