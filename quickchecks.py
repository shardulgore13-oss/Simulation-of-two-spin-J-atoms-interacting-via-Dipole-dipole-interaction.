import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import matplotlib.pyplot as plt


J=1/2

T=10*np.pi
niter=1000
dt=T/niter

m_j=np.arange(-J,J+1,1)  # 2J+1 sublevels.
#print(m_j)


dim_atom=len(m_j)
Omega=1# energy gaps between each motional levels.
Bz=50 # magnetic field in z direction      
n=100

num=np.arange(0,n+1,1)
dim_phonon=len(num)

Jx=np.zeros((dim_atom,dim_atom),dtype=complex)
Jy=np.zeros((dim_atom,dim_atom),dtype=complex)



def operators(J,n):
    m_j=np.arange(-J,J+1,1)
    num=np.arange(0,n+1,1)
    dim_atom=len(m_j)
    dim_phonon=len(num)

    Jz=np.diag(m_j)
    N=np.diag(num)  # Phonon number operator

    Jp=np.zeros((dim_atom,dim_atom),dtype=complex)
    Jm=np.zeros((dim_atom,dim_atom),dtype=complex)
    Ap=np.zeros((dim_phonon,dim_phonon),dtype=float)
    Am=np.zeros((dim_phonon,dim_phonon),dtype=float)

    #J+ and J-
    for i in range(dim_atom):
        for j in range (dim_atom):
            if i==j+1:
                Jp[i,j]=np.sqrt((J-m_j[j])*(J+m_j[j]+1))
            if i==j-1:
                Jm[i,j]=np.sqrt((J+m_j[j])*(J-m_j[j]+1))
    
    Jx=0.5*(Jp+Jm)
    Jy=-0.5j*(Jp-Jm)

    # ladder operators
    for i in range(dim_phonon):
        for j in range(dim_phonon):
            if i==j+1:
                Ap[i,j]=np.sqrt(num[j]+1)
            if i==j-1:
                Am[i,j]=np.sqrt(num[j])
    

    return m_j,dim_atom,dim_phonon,N,Jz,Jp,Jm,Jx,Jy,Ap,Am

m_j,dim_atom,dim_phonon,N,Jz,Jp,Jm,Jx,Jy,Ap,Am=operators(J,n)
print('1')
#print(Ap)
J_sq=np.zeros((dim_atom,dim_atom),dtype=complex)
J_sq=(Jx@Jx) + (Jy@Jy) + (Jz@Jz)


# single trapped atom hamiltonan.
def Single_trapping(N):
    return (N+0.5*np.eye(dim_phonon))*Omega  

def Single_zeeman(Jz):
    return Bz*Jz
    

I_atom=np.eye(dim_atom)
I_phonon=np.eye(dim_phonon)

# combined identities
I_both=np.kron(I_atom,I_phonon)

#Individual system operators

Jz1=np.kron(Jz,I_phonon)
Ap1=np.kron(I_atom,Ap)
Am1=np.kron(I_atom,Am)

Jz2=np.kron(Jz,I_phonon)
Ap2=np.kron(I_atom,Ap)
Am2=np.kron(I_atom,Am)

Jx1=np.kron(Jx,I_phonon)
Jy1=np.kron(Jy,I_phonon)

x=(Ap+Am)/np.sqrt(2*Omega)
p=1j*(Ap-Am)*np.sqrt(Omega)/np.sqrt(2)


_,eigenvector_atom= la.eigh(Jz)                                                   
ini_state_atom2=eigenvector_atom[:,0]
#print(ini_state_atom2,ini_state_atom1)

_,eigenvector_phonon=la.eigh(N)
ini_state_phonon1=eigenvector_phonon[:,2]
ini_state_phonon2=eigenvector_phonon[:,1] 



pos,vec= la.eigh(x)

psi_x=[]

## check for quantum harmonic oscillator 
v=len(pos)
for i in range(v):
    b=vec[:,i]
    a=np.vdot(b,ini_state_phonon1)
    prob=np.abs(a)**2
    psi_x.append(prob)

plt.plot(pos,psi_x,'-ko',label='Probability ground state')
plt.xlabel('x')
plt.ylabel(r'$|\psi_2(x)|^2$')
plt.show()

num_op= Ap@Am

print(num_op)

# check for standard commutation relations
comm=J_sq@Jz-Jz@J_sq  
print(comm)

comm1=Am@Ap-Ap@Am
print(comm1)







