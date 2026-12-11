import time, numpy as np
def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
def loop(polygon):
    for i in range(len(polygon)):
        a,b=polygon[i],polygon[(i+1)%len(polygon)];direction=b-a
        indices=np.arange(i+2,len(polygon)-(1 if i==0 else 0))
        c=polygon[indices];d=polygon[(indices+1)%len(polygon)]
        if np.any((cross(direction,c-a)*cross(direction,d-a)<-1e-7)&(cross(d-c,a-c)*cross(d-c,b-c)<-1e-7)):return True
    return False
def vec(polygon):
    n=len(polygon);a=polygon;b=np.roll(polygon,-1,axis=0)
    i,j=np.triu_indices(n,2)
    keep=~((i==0)&(j==n-1));i,j=i[keep],j[keep]
    A,B,C,D=a[i],b[i],a[j],b[j];dr=B-A
    return bool(np.any((cross(dr,C-A)*cross(dr,D-A)<-1e-7)&(cross(D-C,A-C)*cross(D-C,B-C)<-1e-7)))
rng=np.random.default_rng(0);bad=0
for k in range(3000):
    n=rng.integers(6,200)
    t=np.sort(rng.uniform(0,2*np.pi,n));r=1+rng.uniform(0,.3 if k%2 else 1.5,n)
    p=np.c_[r*np.cos(t),r*np.sin(t)]*300
    if k%3==0:p=rng.uniform(0,600,(n,2))
    bad+=loop(p)!=vec(p)
print('mismatches',bad,'of 3000')
t=np.linspace(0,1,96);L=np.c_[300+200*t,700-400*t];R=np.c_[700-100*t,700-400*t]
p=np.vstack([L,R[::-1]])
for f in (loop,vec):
    t0=time.perf_counter()
    for _ in range(50):f(p)
    print(f.__name__,'ms',round((time.perf_counter()-t0)/50*1e3,2),f(p))
