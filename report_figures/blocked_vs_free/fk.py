import numpy as np
A=[0,0,0,0.0825,-0.0825,0,0.088]; D=[0.333,0,0.316,0,0.384,0,0]
AL=[0,-np.pi/2,np.pi/2,np.pi/2,-np.pi/2,np.pi/2,np.pi/2]
def T(a,d,al,th):
    ca,sa,ct,st=np.cos(al),np.sin(al),np.cos(th),np.sin(th)
    return np.array([[ct,-st,0,a],[st*ca,ct*ca,-sa,-d*sa],[st*sa,ct*sa,ca,d*ca],[0,0,0,1]])
def fk(q,tcp=0.1034):
    M=np.eye(4)
    for i in range(7): M=M@T(A[i],D[i],AL[i],q[i])
    M=M@T(0,0.107+tcp,0,0)
    return M[:3,3]
