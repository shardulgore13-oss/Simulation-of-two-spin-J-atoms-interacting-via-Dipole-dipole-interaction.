import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import matplotlib.pyplot as plt


J=1/2

T=400*np.pi
niter=2000
dt=T/niter

m_j=np.arange(-J,J+1,1)  # 2J+1 sublevels.
#print(m_j)


dim_atom=len(m_j)
Omega1=1# energy gaps between each motional levels.
Omega2=1
Bz1=1# magnetic field in z direction 
Bz2=1     
n=1  

num=np.arange(0,n+1,1)
dim_phonon=len(num)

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




# single trapped atom hamiltonan.
def Single_trapping1(N,Omega1):
    return (N+0.5*np.eye(dim_phonon))*Omega1  


def Single_trapping2(N,Omega2):
    return (N+0.5*np.eye(dim_phonon))*Omega2  

def Single_zeeman1(Jz,Bz1):
    return Bz1*Jz

def Single_zeeman2(Jz,Bz2):
    return Bz2*Jz
    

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

Jz_full=np.kron(Jz1,I_both) + np.kron(I_both,Jz2)   ## Total Jz operator

Jx1=np.kron(Jx,I_phonon)  ####

Jx1=np.kron(Jx,I_phonon)
Jy1=np.kron(Jy,I_phonon)

x=(Ap+Am)/np.sqrt(2*Omega1)
J1x_x1=np.kron(Jz,x)  # Jx1 tensor x1 operator

d=2.8## after 2 approximation that the state only evolves in the degenerate subspace becomes increasingly valid 

x2=(Ap+Am)/np.sqrt(2*Omega2) + d*I_phonon  ## 2nd trap at a distance d from trap at origin
x1=np.kron(I_atom,x)
x_2=np.kron(I_atom,x2)  # single trapping position operator

x1_full=np.kron(x1,I_both)
x_2_full=np.kron(I_both,x_2)
Jz1_full=np.kron(Jz1,I_both)
Jz2_full=np.kron(I_both,Jz1)

Jx1_full=np.kron(Jx1,I_both)
Jx2_full=np.kron(I_both,Jx1)

x1_min_x2=(x1_full-x_2_full)/np.sqrt(1/(2*Omega1) + 1/(2*Omega2)+d**2)   ## maybe add d**2

J2x_x2=np.kron(Jz,x2)

H_trap1=np.kron(I_atom,Single_trapping1(N,Omega1))
H_trap2=np.kron(I_atom,Single_trapping2(N,Omega2))
H_zeeman1=np.kron(Single_zeeman1(Jz,Bz1),I_phonon)
H_zeeman2=np.kron(Single_zeeman2(Jz,Bz2),I_phonon)

print('2')
H0=np.kron(H_trap1,I_both)+np.kron(I_both,H_trap2)+np.kron(H_zeeman1,I_both)+np.kron(I_both,H_zeeman2)  # hamiltonian without DDI 

# print(H0)

H1=(np.kron(Jx1,Jx1)+np.kron(Jy1,Jy1)+np.kron(Jz1,Jz1)) -3*((Jz1_full@x1_min_x2)@(Jz2_full@x1_min_x2)) #DDI

#print(H1)
print('3')
## Eigenvectors
# initial state

_,eigenvector_atom= la.eigh(Jz)                                                   # ignores the first output of the function and stores the second one
ini_state_atom1=eigenvector_atom[:,0]
ini_state_atom2=eigenvector_atom[:,1]
#print(ini_state_atom2,ini_state_atom1)

_,eigenvector_phonon=la.eigh(N)
ini_state_phonon1=eigenvector_phonon[:,0]
ini_state_phonon2=eigenvector_phonon[:,1] 

#print(ini_state_phonon1)

ini_state1= np.kron(ini_state_atom1,ini_state_phonon1)   # initial state of subsystem 1 
ini_state2= np.kron(ini_state_atom2,ini_state_phonon2)   # initial state of subsytem 2
total_ini_state=np.kron(ini_state1,ini_state2) 

B=1/d**3# DDI coupling strength 

### entering the degenerate subspace

H0_diag=np.diag(H0)
# print(H0_diag)

tol=1e-12
E_0=2 

idx=np.where(np.abs(H0_diag-E_0) <=tol)[0]  ### extract the positions at which we have the degenerate state ## its a list

# print(idx) 
deg=len(idx)
h=len(H0_diag) 

U_d=np.eye(h)[:,idx]   ## N X D MATRIX WITH column as d- degenerate vectors  ## selects particular rows from the identity matrix to form our basis vectors
# print(U_d)

H_eff= U_d@U_d.conj().T @ H0 @U_d@U_d.conj().T + U_d@U_d.conj().T @ (B*H1) @ U_d@U_d.conj().T
# print(H_eff)

# deg_tot_ini_state= U_d.conj().T @ total_ini_state





#print(total_ini_state)

#print(H0@total_ini_state)  just for verfying whether its following the eigenvalue equation.


H_total =H0+B*H1

#E,eigenvectors=la.eigh(H_total)


N_sys1=np.kron(I_atom,N)
N1=np.kron(N_sys1,I_both)
N2=np.kron(I_both,N_sys1)
N_Total=N1+N2

N1_deg= U_d @U_d.conj().T @ (N1) @ U_d @  U_d.conj().T 
N2_deg= U_d @U_d.conj().T @ (N2) @ U_d@  U_d.conj().T 
N_deg_tot=N1_deg+N2_deg 
exp=[]
time=[]


## avg phonon no. wrt time
for i in range(niter+1):
  
    t=i*dt
    U=la.expm(-1j*H_total*t)
 
    ini_state_t=U@total_ini_state
    exp_N=np.vdot(ini_state_t,N1@ini_state_t)
    exp.append(exp_N.real)
    time.append(t)
    print(i)

plt.plot(time,exp,'-ko',label='Motional state of Atom 1')
plt.xlabel('Time')
plt.ylabel(r'$\langle N_{1}(t) \rangle$')
time_avg_number1=sum(exp)/niter
plt.show()

exp2=[]
for i in range(niter+1):

    t=i*dt
    U=la.expm(-1j*H_total*t)
    ini_state_t=U@total_ini_state
    exp_N=np.vdot(ini_state_t,N2@ini_state_t) 
    exp2.append(exp_N.real)
    print(i)
    
time_avg_number2=sum(exp2)/niter



print('4')
 #Demagnetization

tim=[]
expJz=[]

Jz_total1=np.kron(Jz1,I_both)
Jz_total2=np.kron(I_both,Jz1)
#for i in range(niter+1):
    #t=i*dt
    #U=la.expm(-1j*H_total*t)
    #ini_state_t=U@total_ini_state

    #exp_Jz1=np.vdot(ini_state_t,Jz_total1@ini_state_t)

    #expJz.append(exp_Jz1.real)
    #tim.append(t)

#time_avg_Jz=sum(expJz)/niter
print('2')

#plt.plot(tim,expJz,'-o')
#plt.xlabel('Time')
#plt.ylabel('Jz2(t)')
#plt.title(
    #f"J1z operator expectation in time, time avg Jz(atom 1)={time_avg_Jz}"
    #)
#plt.show()

#print(expJz)
H0_norm=np.linalg.norm(H0)
H1_norm=np.linalg.norm(B*H1)
print("‖H0‖ =", H0_norm)
print("‖H1‖ =", H1_norm)

#print(sp.csr_matrix(la.expm(H_total)@total_ini_state))
#Jz_total = Jz_total1 + Jz_total2
comm = H0 @ H_total - H_total @ H0 
comm_norm = np.linalg.norm(comm)
#print("Norm of [ H_total, N_total] =", comm_norm)
#print (sp.csr_matrix(comm))

# print(sp.csr_matrix(H0))
print(H0@total_ini_state)


###### Transistion probability with time ##################################################################################################################

 


Proj_mj={}

for i in m_j:
    index=int(i+J)
    psi_atom_mj=eigenvector_atom[:,[index]]
    psi_atom_mj_dagger=psi_atom_mj.T.conj()
    Pro=psi_atom_mj@psi_atom_mj_dagger
    Pro=np.kron(Pro,I_phonon)
    Pro=np.kron(Pro,I_both)
    # Pro= U_d @U_d.conj().T @ Pro @ U_d @U_d.conj().T
    Proj_mj[i]=Pro


Tame={}
Prob={}

fig,ax1=plt.subplots()

for key,value in Proj_mj.items():
    Tame[key]=[]
    Prob[key]=[]
   
    for i in range(niter+1):
        t=i*dt
        U=la.expm(-1j*H_total*t)
        ini_state_t=U@total_ini_state

        P=np.vdot(ini_state_t,Proj_mj[key]@ini_state_t)

        Tame[key].append(t)
        Prob[key].append(P.real)
    print(key) #
    ax1.plot(Tame[key],Prob[key],marker='o', linestyle='-',label=f"Mj = {key}")


ax1.set_xlabel('Time')
ax1.set_ylabel('Probability')
ax1.set_ylim(0,1.05)
ax1.grid(True)

# right y-axis
ax2=ax1.twinx() # this function creates another y-axis
ax2.plot(time,exp,'-k^',label='<n>(atom 1)',linewidth=2)
ax2.set_ylabel('Average motional state (atom 1)')
ax2.set_ylim(min(exp)-0.5,max(exp)+0.5)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

plt.title(
    f"Time Evolution of Motional States and Magnetic Sublevels in atom 1 \nfreq1={Omega1} freq2={Omega2} DDi={B}, mag field1={Bz1}, mag field2={Bz2} norm H0={H0_norm}, norm H1={H1_norm}, time avg <n>={time_avg_number1}"
)

plt.show()



Proj_mj={}

for i in m_j:
    index=int(i+J)
    psi_atom_mj=eigenvector_atom[:,[index]]
    psi_atom_mj_dagger=psi_atom_mj.T.conj()
    Pro=psi_atom_mj@psi_atom_mj_dagger
    Pro=np.kron(Pro,I_phonon)
    Pro=np.kron(I_both,Pro)  ## projector on atom 2
    # Pro= U_d @ U_d.conj().T @ Pro @ U_d @U_d.conj().T
    Proj_mj[i]=Pro


Tame={}
Prob={}

fig,ax1=plt.subplots()

for key,value in Proj_mj.items():
    Tame[key]=[]
    Prob[key]=[]
   
    for i in range(niter+1):
        t=i*dt
        U=la.expm(-1j*H_total*t)
        ini_state_t=U@total_ini_state

        P=np.vdot(ini_state_t,Proj_mj[key]@ini_state_t)

        Tame[key].append(t)
        Prob[key].append(P.real)
    print(key) #
    ax1.plot(Tame[key],Prob[key],marker='o', linestyle='-',label=f"Mj = {key}")


ax1.set_xlabel('Time')
ax1.set_ylabel('Probability')
ax1.set_ylim(0,1.05)
ax1.grid(True)

# right y-axis
ax2=ax1.twinx() # this function creates another y-axis
ax2.plot(time,exp2,'-k^',label='<n>(atom 2)',linewidth=2)
ax2.set_ylabel('Average motional state (atom 2)')
ax2.set_ylim(min(exp2)-0.5,max(exp2)+0.5)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left') 

plt.title(
    f"Time Evolution of Motional States and Magnetic Sublevels in atom 2\nfreq1={Omega1} freq1={Omega2} DDi={B}, mag field1={Bz1}, mag field2={Bz2}, norm H0={H0_norm}, norm H1={H1_norm}, time avg <n>={time_avg_number2}"
)

plt.show()


# print(dim_atom)

# tot_vec=[]

# for j in range(dim_atom):
#     for k in range(dim_atom):
#         for r in range(dim_phonon):
#             for rr in range(dim_phonon):
#                 ini_state_atom1=eigenvector_atom[:,j]
#                 ini_state_atom2=eigenvector_atom[:,k]
#                 ini_state_phonon1=eigenvector_phonon[:,r]
#                 ini_state_phonon2=eigenvector_phonon[:,rr] 

#                 ini_state1= np.kron(ini_state_atom1,ini_state_phonon1)   # initial state of subsystem 1 
#                 ini_state2= np.kron(ini_state_atom2,ini_state_phonon2)   # initial state of subsytem 2
#                 total_ini_state=np.kron(ini_state1,ini_state2) 

#                 tot_vec.append(total_ini_state)   ## contains all the possible eigenvectors of H0


# print(tot_vec[1])
_,tot_vec=la.eigh(H0)
kk=len(tot_vec)

exp_H_tot=[]
time=[]
for i in range(niter+1):
    t = i*dt
    U = la.expm(-1j * H_total * t)
    exp_H = 0
    for psi0 in tot_vec:
        psi_t = U @ psi0
        exp_H += np.vdot(psi_t, H_total@psi_t).real
    exp_H /= kk   # average
    exp_H_tot.append(exp_H)
    time.append(t)


plt.plot(time,exp_H_tot,'-ko',label='Total energy')
plt.xlabel('Time')
plt.ylabel(r'$\langle E_{Total}(t) \rangle$')
plt.show()

# print(sum(H0_diag)/kk)  ## explains it 

print(np.trace(H0).real/kk)             ## both w to have same trace 
print(np.trace(H_total).real/kk)

### exp H0 also turns out to be constant becasue you are effectively computing trace(U dagger H0 U)  which is same as trace(H0)


# Just for checking evolution of individual vectors

# ps=tot_vec[1]
# exp=[]
# time=[]
# for i in range(niter+1):
#     t = i*dt
#     U = la.expm(-1j * H0 * t)
#     pst=U@ps
#     e=np.vdot(pst,H_total@pst).real
#     exp.append(e)
#     time.append(t)    

# plt.plot(time,exp,'-ko')
# plt.xlabel('Time')
# plt.ylabel(r'E')
# plt.show()





























