""""
###################################### Fourier Transform ##################################################################################################
v_1=eigenvector_atom[:,[1]]
v_1_star=v_1.T.conj()
proj_1=v_1@v_1_star
proj_1=np.kron(proj_1,I_phonon)
proj_1=np.kron(proj_1,I_both)   # projector on +1/2



p=eigenvector_phonon[:,[1]]
p_star=p.T.conj()
p_p_star=p@p_star


# print(p_p_star)
p_p_star=np.kron(I_atom,p_p_star)
p_p_star=np.kron(p_p_star,I_both)

ddi_range=np.arange(2,5.01,1)
max_freq=[]
max_freq1=[]
DDI_strength=[]

for j in ddi_range:
    d=j 
    x2=(Ap+Am)/np.sqrt(2*Omega2) + d*I_phonon  ## 2nd trap at a distance d from trap at origin
    x1=np.kron(I_atom,x)
    x_2=np.kron(I_atom,x2)  # single trapping position operator

    x1_full=np.kron(x1,I_both)
    x_2_full=np.kron(I_both,x_2)
    Jz1_full=np.kron(Jz1,I_both)
    Jz2_full=np.kron(I_both,Jz1)

    x1_min_x2=(x1_full-x_2_full)/np.sqrt(1/(2*Omega1) + 1/(2*Omega2)+d**2)   ## maybe add d**2

    J2x_x2=np.kron(Jz,x2)

    H_trap1=np.kron(I_atom,Single_trapping1(N,Omega1))
    H_trap2=np.kron(I_atom,Single_trapping2(N,Omega2))
    H_zeeman1=np.kron(Single_zeeman1(Jz,Bz1),I_phonon)
    H_zeeman2=np.kron(Single_zeeman2(Jz,Bz2),I_phonon)


    H0=np.kron(H_trap1,I_both)+np.kron(I_both,H_trap2)+np.kron(H_zeeman1,I_both)+np.kron(I_both,H_zeeman2)  # hamiltonian without DDI 

# print(H0)

    H1=(np.kron(Jx1,Jx1)+np.kron(Jy1,Jy1)+np.kron(Jz1,Jz1)) -3*((Jz1_full@x1_min_x2)@(Jz2_full@x1_min_x2)) #DDI

    B=1/d**3# DDI coupling strength 

    H_total =H0+B*H1


    ex=[]
    time=[]

    for i in range(niter+1):
        t=i*dt 
        U=la.expm(-1j*H_total*t)
        ini_state_t=U@total_ini_state
        e=np.vdot(ini_state_t,proj_1@ini_state_t).real
        ex.append(e)
        time.append(t)

    ex1=[]
    time=[]
    for i in range(niter+1):
        t=i*dt
        U=la.expm(-1j*H_total*t)
        ini_state_t=U@total_ini_state
        e1=np.vdot(ini_state_t,p_p_star@ini_state_t).real
        ex1.append(e1)
        time.append(t)

    nn1=len(ex1)
    ex1=ex1-np.mean(ex1) ## remiving dc offset

    Fourier1=np.fft.fft(ex1)
    freqs1=np.fft.fftfreq(nn1, d=dt)

    amplitude1=np.abs(Fourier1)/nn1

    half1=nn1//2
    freqs_half1=freqs1[:half1]
    amplitude_half1=amplitude1[:half1]

    max_index1=np.argmax(amplitude_half1)
    max_freq1.append(freqs_half1[max_index1])


    fs=1/dt  ## sampling rate
    nn=len(ex) ## total no of samples

    ex=ex-np.mean(ex)  ## removing the dc offset 

    Fourier=np.fft.fft(ex)
    freqs=np.fft.fftfreq(nn, d=dt)

    amplitude=np.abs(Fourier)/nn

    half = nn // 2
    freqs_half = freqs[:half]
    amplitude_half = amplitude[:half]

# Step 5: plot
# plt.plot(freqs_half, amplitude_half)
# plt.xlabel('Frequency [Hz]')
# plt.ylabel('Amplitude')
# plt.title('FFT Spectrum')
# plt.show()

    max_index=np.argmax(amplitude_half)
    max_freq.append(freqs_half[max_index])
    DDI_strength.append(B) 
    print(j) 
# print(freqs_half[max_index])

plt.plot(DDI_strength, max_freq, '-ko', label='Spin projection (+1/2)')
plt.plot(DDI_strength, max_freq1, '-ro', label='Number state projection (1)')

plt.xlabel('DDI Strength')
plt.ylabel('Oscillation frequency')
plt.title(f"Rabi Oscillation Frequencies vs DDI Strength \nfreq1={Omega1} freq2={Omega2} Magnetic Field1 ={Bz1} Magnetic Field2 ={Bz2}")
plt.legend()
plt.grid(True)
plt.show()

"""
###########################################################################################################################################################################
"""
d=2.3


vary_w2=np.arange(0.005,2.005,0.005)

ex=[]
d_omega=[]
tt=220

for i in vary_w2:
    Omega1=1
    Omega2=i
    delta_omega=Omega1-Omega2

    x=(Ap+Am)/np.sqrt(2*Omega1)
    J1x_x1=np.kron(Jz,x)  # Jx1 tensor x1 operator


    x2=(Ap+Am)/np.sqrt(2*Omega2) + d*I_phonon  ## 2nd trap at a distance d from trap at origin
    x1=np.kron(I_atom,x)
    x_2=np.kron(I_atom,x2)  # single trapping position operator

    x1_full=np.kron(x1,I_both)
    x_2_full=np.kron(I_both,x_2)
    Jz1_full=np.kron(Jz1,I_both)
    Jz2_full=np.kron(I_both,Jz1)

    x1_min_x2=(x1_full-x_2_full)/np.sqrt(1/(2*Omega1) + 1/(2*Omega2)+d**2)   ## maybe add d**2

    J2x_x2=np.kron(Jz,x2)

    H_trap1=np.kron(I_atom,Single_trapping1(N,Omega1))
    H_trap2=np.kron(I_atom,Single_trapping2(N,Omega2))
    H_zeeman1=np.kron(Single_zeeman1(Jz,Bz1),I_phonon)
    H_zeeman2=np.kron(Single_zeeman2(Jz,Bz2),I_phonon)
  
    H0=np.kron(H_trap1,I_both)+np.kron(I_both,H_trap2)+np.kron(H_zeeman1,I_both)+np.kron(I_both,H_zeeman2)  # hamiltonian without DDI 

    # print(H0)

    H1=(np.kron(Jx1,Jx1)+np.kron(Jy1,Jy1)+np.kron(Jz1,Jz1)) -3*((Jz1_full@x1_min_x2)@(Jz2_full@x1_min_x2)) #DDI

    H_total =H0+B*H1

    U=la.expm(-1j*H_total*tt)

    p=eigenvector_phonon[:,[1]]
    p_star=p.T.conj()
    p_p_star=p@p_star


# print(p_p_star)
    p_p_star=np.kron(I_atom,p_p_star)
    p_p_star=np.kron(p_p_star,I_both)

    ini_state_t=U@total_ini_state

    ee=np.vdot(ini_state_t,p_p_star@ini_state_t).real
    ex.append(ee)
    d_omega.append(delta_omega)


plt.plot(d_omega, ex, '-ko')
plt.xlabel(r'Detuning $(\omega_1 - \omega_2)$')
plt.ylabel(r'$P_{|1\rangle}$ Atom 1')
plt.show()
"""

#################################################################################################################################################################
"""
M=[]
field=[]
ddi=[]

vary_Bz=np.arange(0.05,2.05,0.005714)
vary_ddi=np.arange(0.5,4,0.01)  

for i in vary_Bz:
    for j in vary_ddi:
        Bz1=i 
        Bz2=Bz1
        d=j 
        x=(Ap+Am)/np.sqrt(2*Omega1)
        J1x_x1=np.kron(Jz,x)  # Jx1 tensor x1 operator 

        x2=(Ap+Am)/np.sqrt(2*Omega2) + d*I_phonon  ## 2nd trap at a distance d from trap at origin
        x1=np.kron(I_atom,x)
        x_2=np.kron(I_atom,x2)  # single trapping position operator

        x1_full=np.kron(x1,I_both)
        x_2_full=np.kron(I_both,x_2)
        Jz1_full=np.kron(Jz1,I_both)
        Jz2_full=np.kron(I_both,Jz1)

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
        B=1/d**3# DDI coupling strength 

        
        H_total =H0+B*H1

        _,eigenvector_H_total=la.eigh(H_total)

        psi_gs_total=eigenvector_H_total[:,0]

        Mag=np.vdot(psi_gs_total,Jz_full@psi_gs_total)

        M.append(Mag)
        ddi.append(B)
        field.append(i)
        print(i,j)


fig, ax1 = plt.subplots(figsize=(8, 6))

# Plot ddi vs field (left axis)
ax1.plot(ddi, field, '-o', markersize=3, linewidth=1, color='tab:blue', label="Field vs DDI")
ax1.set_xlabel("DDI coupling (B)", fontsize=12)
ax1.set_ylabel("Magnetic Field (Bz)", color='tab:blue', fontsize=12)
ax1.tick_params(axis='y', labelcolor='tab:blue')

# Create a secondary y-axis for M
ax2 = ax1.twinx()
ax2.plot(ddi, M, '-o', markersize=3, linewidth=1, color='tab:red', label="Magnetization")
ax2.set_ylabel("Magnetization (M)", color='tab:red', fontsize=12)
ax2.tick_params(axis='y', labelcolor='tab:red')

# Optional: grid, title, legend
ax1.grid(True, linestyle='--', alpha=0.6)
plt.title("Magnetic Field and Magnetization vs DDI Coupling", fontsize=14)

fig.tight_layout()
plt.show()
"""

#######################################################################################################################################################################
"""
vary_w2=np.arange(0.005,2.005,0.005)

ex=[]
d_omega=[]
tt=100

for i in vary_w2:
    
    Bz2=i
    delta_omega=Bz1-Bz2

    x=(Ap+Am)/np.sqrt(2*Omega1)
    J1x_x1=np.kron(Jz,x)  # Jx1 tensor x1 operator


    x2=(Ap+Am)/np.sqrt(2*Omega2) + d*I_phonon  ## 2nd trap at a distance d from trap at origin
    x1=np.kron(I_atom,x)
    x_2=np.kron(I_atom,x2)  # single trapping position operator

    x1_full=np.kron(x1,I_both)
    x_2_full=np.kron(I_both,x_2)
    Jz1_full=np.kron(Jz1,I_both)
    Jz2_full=np.kron(I_both,Jz1)

    x1_min_x2=(x1_full-x_2_full)/np.sqrt(1/(2*Omega1) + 1/(2*Omega2)+d**2)   ## maybe add d**2

    J2x_x2=np.kron(Jz,x2)

    H_trap1=np.kron(I_atom,Single_trapping1(N,Omega1))
    H_trap2=np.kron(I_atom,Single_trapping2(N,Omega2))
    H_zeeman1=np.kron(Single_zeeman1(Jz,Bz1),I_phonon)
    H_zeeman2=np.kron(Single_zeeman2(Jz,Bz2),I_phonon)
  
    H0=np.kron(H_trap1,I_both)+np.kron(I_both,H_trap2)+np.kron(H_zeeman1,I_both)+np.kron(I_both,H_zeeman2)  # hamiltonian without DDI 

    # print(H0)

    H1=(np.kron(Jx1,Jx1)+np.kron(Jy1,Jy1)+np.kron(Jz1,Jz1)) -3*((Jz1_full@x1_min_x2)@(Jz2_full@x1_min_x2)) #DDI

    H_total =H0+B*H1

    U=la.expm(-1j*H_total*tt)

    p=eigenvector_atom[:,[1]]
    p_star=p.T.conj()
    p_p_star=p@p_star


# print(p_p_star)
    p_p_star=np.kron(p_p_star,I_phonon)
    p_p_star=np.kron(p_p_star,I_both)

    ini_state_t=U@total_ini_state

    ee=np.vdot(ini_state_t,p_p_star@ini_state_t).real
    ex.append(ee)
    d_omega.append(delta_omega)


plt.plot(d_omega, ex, '-ko')
plt.xlabel(r'Detuning $(B_{z1}-B_{z2})$', fontsize=14)
plt.ylabel(r'$P_{|1/2\rangle}$ Atom 1', fontsize=14)
plt.show()
"""

############################################## Coeffiecnts of general superpostion state verus time ######################################################################

"""
proj_deg_space=[]

for i in range(0,2):
    for j in range(0,2):
        for k in range(0,2):
            for kk in range(0,2):
                if i != j and k !=kk:
                    v1=eigenvector_atom[:,[i]]
                    v2=eigenvector_atom[:,[j]]
                    v3=eigenvector_phonon[:,[k]]
                    v4=eigenvector_phonon[:,[kk]]

                    pp1=np.kron(v1,v3)
                    pp2=np.kron(v2,v4)
                    pp=np.kron(pp1,pp2)
                    pp_star=pp.T.conj()
                    pp=pp@pp_star

                    proj_deg_space.append(pp)


# print(proj_deg_space[1])     

# z=np.vdot(total_ini_state,proj_deg_space[1]@total_ini_state)
# print(z) 
          
lenght=len(proj_deg_space)
print(lenght)

for ii in range(lenght):
    proj=proj_deg_space[ii]

    coeff=[]
    tttime=[]
    for jj in range(niter+1):
        t=jj*dt 
        U=la.expm(-1j*H_total*t)
        ini_state_t=U@total_ini_state
        c=np.vdot(ini_state_t,proj@ini_state_t).real
        coeff.append(c)
        tttime.append(t)
    
    if ii == 0:
        label_state = r'$|{\frac{-1}{2},0,\frac{1}{2},1}\rangle$'
    elif ii == 1:
        label_state = r'$|{\frac{-1}{2},1,\frac{1}{2},0}\rangle$'
    elif ii == 2:
        label_state = r'$|{\frac{1}{2},0,\frac{-1}{2},1}\rangle$'
    else:
        label_state = r'$|{\frac{1}{2},1,\frac{-1}{2},0}\rangle$'

    plt.plot(tttime, coeff, '-o', lw=0.8, markersize=3, label=label_state)

plt.xlabel('Time (t)', fontsize=14)
plt.ylabel(r'$\langle \psi(t) | P_i | \psi(t) \rangle$', fontsize=14)
plt.title(f'Projection vs Time for Different States \n Omega1={Omega1} Omega2={Omega2}', fontsize=15)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()

"""

################################################# Energy spectrum Of H_total ########################################################################################
"""
energies=[]
ddi_strength=[]

ddi_range=np.arange(2,6.01,0.01)

for ii in ddi_range:
    d=ii

    x=(Ap+Am)/np.sqrt(2*Omega1)
    J1x_x1=np.kron(Jz,x)  # Jx1 tensor x1 operator 

    x2=(Ap+Am)/np.sqrt(2*Omega2) + d*I_phonon  ## 2nd trap at a distance d from trap at origin
    x1=np.kron(I_atom,x)
    x_2=np.kron(I_atom,x2)  # single trapping position operator

    x1_full=np.kron(x1,I_both)
    x_2_full=np.kron(I_both,x_2)
    Jz1_full=np.kron(Jz1,I_both)
    Jz2_full=np.kron(I_both,Jz1)

    x1_min_x2=(x1_full-x_2_full)/np.sqrt(1/(2*Omega1) + 1/(2*Omega2)+d**2)   ## maybe add d**2

    J2x_x2=np.kron(Jz,x2)

    H_trap1=np.kron(I_atom,Single_trapping1(N,Omega1))
    H_trap2=np.kron(I_atom,Single_trapping2(N,Omega2))
    H_zeeman1=np.kron(Single_zeeman1(Jz,Bz1),I_phonon)
    H_zeeman2=np.kron(Single_zeeman2(Jz,Bz2),I_phonon)

    
    H0=np.kron(H_trap1,I_both)+np.kron(I_both,H_trap2)+np.kron(H_zeeman1,I_both)+np.kron(I_both,H_zeeman2)  # hamiltonian without DDI 

    # print(H0)

    H1=(np.kron(Jx1,Jx1)+np.kron(Jy1,Jy1)+np.kron(Jz1,Jz1)) -3*((Jz1_full@x1_min_x2)@(Jz2_full@x1_min_x2)) #DDI
    B=1/d**3# DDI coupling strength 

    H_total =H0+B*H1

    energy,eigenvector_tot=la.eigh(H_total)

    ddi_strength.append(B)

    energies.append(energy)

energies=np.array(energies)

# print(energies.shape)

plt.figure(figsize=(8,6))

for nn in range(energies.shape[1]):
    plt.plot(ddi_strength, energies[:, nn], '-o', lw=1.0)

plt.xlabel(r'DDI strength ', fontsize=14)
plt.ylabel(r'Energy eigenvalues $E_n$', fontsize=14)
plt.title('Energy Spectrum vs DDI Hamiltonian Strength', fontsize=15)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
"""