import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

N = 800
L = 200.0
dx = L / N
dt = 0.5 * dx**2
x = np.linspace(0, L, N)

#Barrier stuff
barrier_center = 120.0
barrier_width  = 15.0
V0 = 0.5     
V = np.where(np.abs(x - barrier_center) < barrier_width/2, V0, 0.0)

x0, sigma, k0 = 50.0, 8.0, 1.0   
psi = np.exp(-((x - x0)**2) / (4*sigma**2)) * np.exp(1j*k0*x)
psi /= np.sqrt(np.sum(np.abs(psi)**2) * dx)

#crank shit
r = 1j * dt / (4 * dx**2)
main_diag = 1 + 2*r + 1j*dt*V/2
off_diag  = -r * np.ones(N - 1)

def thomas_solve(a, b, c, d):
    n = len(d)
    c_ = np.zeros(n-1, dtype=complex)
    d_ = np.zeros(n,   dtype=complex)
    c_[0] = c[0] / b[0]
    d_[0] = d[0] / b[0]
    for i in range(1, n):
        w = b[i] - a[i-1]*c_[i-1]
        if i < n-1:
            c_[i] = c[i] / w
        d_[i] = (d[i] - a[i-1]*d_[i-1]) / w
    x = np.zeros(n, dtype=complex)
    x[-1] = d_[-1]
    for i in range(n-2, -1, -1):
        x[i] = d_[i] - c_[i] * x[i+1]
    return x

def step(psi):
    b_rhs = (1 - 2*r - 1j*dt*V/2) * psi
    b_rhs[:-1] += r * psi[1:]
    b_rhs[1:]  += r * psi[:-1]
    return thomas_solve(off_diag, main_diag, off_diag, b_rhs)

#plot
fig, ax = plt.subplots(figsize=(12, 5))
ax.set_xlim(0, L)
ax.set_ylim(-0.15, 0.35)
ax.set_xlabel('x')

barrier_mask = np.abs(x - barrier_center) < barrier_width / 2
ax.fill_between(x, 0, np.where(barrier_mask, 0.3, 0),
                color='orange', alpha=0.35, label='Barrier')
ax.plot(x, np.where(barrier_mask, 0.3, 0), color='black', lw=1)

line_prob, = ax.plot([], [], color='black', lw=2,   label='|Ψ|²')
line_real, = ax.plot([], [], color='blue',  lw=0.9, label='Re(Ψ)', alpha=0.75)
ax.axhline(0, color='gray', lw=0.5, ls='--')
ax.legend(loc='upper right', fontsize=9)

def animate(frame):
    global psi
    for _ in range(28):   # speed
        psi = step(psi)
    prob = np.abs(psi)**2
    line_prob.set_data(x, prob)
    line_real.set_data(x, psi.real * 0.25)
    return line_prob, line_real

ani = FuncAnimation(fig, animate, frames=300, interval=16, blit=True)
plt.tight_layout()
plt.show()