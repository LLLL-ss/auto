# R4c-2 复核：自交检测循环版 vs 向量化版，等价性与耗时（合成输入，不加载项目）
import numpy as np,time
def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
def loop(polygon):
    for i in range(len(polygon)):
        a,b=polygon[i],polygon[(i+1)%len(polygon)];direction=b-a
        indices=np.arange(i+2,len(polygon)-(1 if i==0 else 0))
        c=polygon[indices];d=polygon[(indices+1)%len(polygon)]
        if np.any((cross(direction,c-a)*cross(direction,d-a)<-1e-7)
                &(cross(d-c,a-c)*cross(d-c,b-c)<-1e-7)):return True
    return False
def vec(P):
    n=len(P);i,j=np.triu_indices(n,2);k=~((i==0)&(j==n-1));i,j=i[k],j[k]
    a=P[i];b=P[(i+1)%n];c=P[j];d=P[(j+1)%n];dr=b-a
    return bool(np.any((cross(dr,c-a)*cross(dr,d-a)<-1e-7)&(cross(d-c,a-c)*cross(d-c,b-c)<-1e-7)))
rng=np.random.default_rng(0)
def corridor(m,noise):
    t=np.linspace(0,1,m);x=640+200*np.sin(2*t)+rng.normal(0,noise,m);y=700-400*t
    w=80*(1-.8*t);L=np.c_[x-w,y];R=np.c_[x+w,y]
    return np.vstack([L,R[::-1]])
bad=0;hits=0;N=0
for m in (3,4,8,32,64,96):
    for noise in (0,5,40,200):
        for _ in range(150):
            P=corridor(m,noise)
            if rng.random()<.3:P=np.round(P)  # 像素整数化，含共线/重合
            a=loop(P);b=vec(P);bad+=a!=b;hits+=a;N+=1
for _ in range(1000):
    n=int(rng.integers(3,200));P=rng.uniform(0,50,(n,2));P=np.round(P) if rng.random()<.5 else P
    a=loop(P);b=vec(P);bad+=a!=b;hits+=a;N+=1
print('cases',N,'self-intersect',hits,'mismatch',bad)
for m in (32,64,96):
    P=corridor(m,0);assert not loop(P)
    r=50
    t=time.perf_counter()
    for _ in range(r):loop(P)
    t1=(time.perf_counter()-t)/r*1e3
    t=time.perf_counter()
    for _ in range(r):vec(P)
    t2=(time.perf_counter()-t)/r*1e3
    print(f'n={2*m} 无自交(完整循环) loop {t1:.2f} ms vec {t2:.2f} ms')
