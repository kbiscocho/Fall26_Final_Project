# Reproducible data

No download is needed. `model.data(T,seed,sigma,n)` generates measurements with
NumPy `default_rng(seed)` (PCG64). The model uses (a,b,c)=(2,0.8,0.5), 40 equally
spaced samples by default, and Gaussian noise with standard deviation 0.001.
The core study uses T=0.2,1,4 and seeds 589,590,591,592. The HPC batch uses 180
cases, cycling through these three T values and using seeds 589+i.
`data/core-data.npz` also stores the twelve core data sets for direct inspection.
The 3-point exact data use t=0,1,2 and no noise.
