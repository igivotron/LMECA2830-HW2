import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import fsolve

pi = np.pi
g = 9.81

### DATA ###
rho_air = 1.225 # kg/m3
b = 9.8
S_wb = 15.7
S_t = 4.67
b_t = 3.91
S_n = 1.5
D = 7.6
A_rotor = pi * (D/2)**2
rotor_rig = 0.089
rotor_speed = 550 #rpm
blade_lock = 3.83
e_wb = 0.96
CD0_wb = 0.05
Cm0_wb = -0.04
e_t = 0.6
CD0_t = 0.01
CD0_n0 = 0.05
CD0_n1 = 1.5
eps_0 = np.deg2rad(2) # Downwash at alpha_wb = 0 (degrees)
eps_sensi= 0.2 # Downwash sensitivity
l_wb = 0.16 # Distance from datum to wb neutral point (m)
l_t = 6.83
l_nac = 0.24
l_c = None
z_c = -0.4 # CG height above reference axis without nacelles (m)
l_hub = 2.4 # Distance from tilt articulation to rotor hub
l2 = 0.8 # Distance from tilt articulation to nacelle CG
m_tot = 6800 # Maximum take-off mass
m_n = 650 # Mass of each nacelle
m_b = m_tot - 2*m_n # Mass of the rest of the aircraft
W_tot = m_tot * g
W_n = m_n * g
W_b = m_b * g
Iyy_a = 17900 # Mass moment of inertia in pitch in airplane mode (kg/m3)
Iyy_h = 19400 # Mass moment of inertia in pitch in helicopter mode (kg/m3)
P_max = 1160e3 # Maximum power per engine (kW)
AR_wb = b**2 / S_wb
AR_t = b_t**2 / S_t

omega = rotor_speed * 2 * pi / 60 # rad/s


### DATA from DATASET ###
# Interpolation on a 3D Grid (Done by Claude)
df = pd.read_csv('xv15_hub_loads_dimensionless.csv')
# Grid en 3D (theta0, V, shaft_pitch)
theta0 = np.sort(df["theta0_deg"].unique())
V      = np.sort(df["V_mps"].unique())
shaft_pitch  = np.sort(df["shaft_pitch_deg"].unique())
df = df.sort_values(["theta0_deg", "V_mps", "shaft_pitch_deg"])
shape = (len(theta0), len(V), len(shaft_pitch))

outputs = ["CHx", "CT", "CQ"]
interp = {name: RegularGridInterpolator((theta0, V, shaft_pitch), df[name].to_numpy().reshape(shape), method="linear", bounds_error=False, fill_value=None,) for name in outputs} #Thx Claude


def CL_function(alpha, CL0, a, alpha1, alpha2, alpha3, alphas):
    if np.abs(alpha) <= alpha1: return CL0 + a * alpha
    if alpha1 < alpha and alpha <= alpha3:
        return CL0 + (a*alpha1/np.sin(alpha2)) * np.sin((0.5*pi*(alpha - alpha1) - alpha2*(alpha - alphas))/(alphas - alpha1))
    CL3 = CL_function(alpha3, CL0, a, alpha1, alpha2, alpha3, alphas)
    alpha_tild = (alpha - alpha3) / (0.5 * pi - alpha3)
    return CL3 * (np.pow(1-alpha_tild, 3/2) - np.sin(2*pi*alpha_tild)/6)

def get_CL(alpha, type):
    if type == "wb":
        CL0 = 0.1
        a = 2 * pi / (1 + (2/AR_wb))
        alpha1 = np.deg2rad(8)
        alpha2 = np.deg2rad(36)
        alpha3 = np.deg2rad(24)
        alphas = np.deg2rad(18)
        sym = False
    elif type == "t":
        CL0 = 0
        a = 2 * pi / (1 + (2/AR_t))
        alpha1 = np.deg2rad(8)
        alpha2 = np.deg2rad(40)
        alpha3 = np.deg2rad(20)
        alphas = np.deg2rad(16)
        sym = True  
    else: return

    if sym: return np.sign(alpha) * CL_function(np.abs(alpha), CL0, a, alpha1, alpha2, alpha3, alphas)
    return CL_function(alpha, CL0, a, alpha1, alpha2, alpha3, alphas)
    
 
def elevator(de, alpha):
    eps = eps_0 + eps_sensi * alpha
    return alpha - eps + de

def get_CD(alpha, type):
    CDmax = 1.3
    if type == "wb":
        a = 2 * pi / (1 + (2/AR_wb))
        k = (pi * e_wb * AR_wb)**(-1)
        CD0 = CD0_wb

    elif type == "t":
        a = 2 * pi / (1 + (2/AR_t))
        k = (pi * e_t * AR_t)**(-1)
        CD0 = CD0_t

    elif type == "n": return CD0_n0 + CD0_n1 * (1 - np.cos(alpha))**2
    
    else: return
    return CD0 + k * (a*alpha)**2 * np.cos(alpha) + (CDmax - CD0) * (1 - np.cos(alpha))**2

def compute_inertia(theta_nac):
    x = theta_nac / 90
    return x * Iyy_h + (1-x) * Iyy_a

def stabilator(de, V):
    de = np.clip(de, np.deg2rad(-20), np.deg2rad(10))
    kc = -2.5
    Vc = 50
    return kc * max(0, 1 - V/Vc)*de

def compute_CT0(theta_0, V, shaft_pitch):
    theta_0 = np.rad2deg(theta_0)
    shaft_pitch = np.rad2deg(shaft_pitch)
    pos = np.array([theta_0, V, shaft_pitch])
    return interp["CT"](pos)[0]

def compute_CHx0(theta_0, V, shaft_pitch):
    theta_0 = np.rad2deg(theta_0)
    shaft_pitch = np.rad2deg(shaft_pitch)
    pos = np.array([theta_0, V, shaft_pitch])
    return interp["CHx"](pos)[0]

def compute_CQ(theta_0, V, shaft_pitch):
    theta_0 = np.rad2deg(theta_0)
    shaft_pitch = np.rad2deg(shaft_pitch)
    pos = np.array([theta_0, V, shaft_pitch])
    return interp["CQ"](pos)[0]


### Q2 ###
l_c = 0.16
def compute_pitch_hover():
    def func(theta): return (l_c - l_nac) * np.cos(theta) + z_c * np.sin(theta)
    theta_hover = fsolve(func, 0)[0]
    theta_n_hover = pi/2 + theta_hover
    return theta_hover, theta_n_hover

def compute_trim_hover(shaft_pitch, V=0):
    def func(theta): 
        CT = compute_CT0(theta[0], V, shaft_pitch)
        return CT - (m_tot * g) / (2*rho_air * A_rotor * omega**2 * (D/2)**2)
    return np.deg2rad(fsolve(func, [0.1])[0])

def check_hover(theta, shaft_pitch):
    CT = compute_CT0(theta, 0, shaft_pitch)
    return CT - (m_tot * g) / (2*rho_air * A_rotor * omega**2 * (D/2)**2)

def compute_CT(theta_0, V, shaft_pitch, theta1s):
    CT0 = compute_CT0(theta_0, V, shaft_pitch)
    CHx0 = compute_CHx0(theta_0, V, shaft_pitch)
    return CT0 + CHx0 * theta1s

def compute_CHx(theta_0, V, shaft_pitch, theta1s):
    CT0 = compute_CT0(theta_0, V, shaft_pitch)
    CHx0 = compute_CHx0(theta_0, V, shaft_pitch)
    return CHx0 - CT0 * theta1s

def forces_x(alpha, theta_0, mu, shaft_pitch, de):
    V = mu * omega * D / 2
    theta1s = stabilator(de, V)
    CT = compute_CT(theta_0, V, shaft_pitch, theta1s)
    CHx = compute_CHx(theta_0, V, shaft_pitch, theta1s)
    alpha_n = alpha + shaft_pitch
    eps = eps_0 + eps_sensi * alpha
    alpha_t = alpha - eps + de
    CD_n = get_CD(alpha_n, "n")
    CL_t = get_CL(alpha_t, "t")
    CD_t = get_CD(alpha_t, "t")
    CL_wb = get_CL(alpha, "wb")
    CD_wb = get_CD(alpha, "wb")

    
    Frotor = 2 * (CT * np.cos(shaft_pitch) - CHx * np.sin(shaft_pitch))
    Fn = -mu**2 * (S_n / A_rotor) * CD_n * np.cos(alpha) - 2 * W_n * np.sin(alpha) / (rho_air * A_rotor * omega**2 * (D/2)**2)
    Ft = mu**2 * 0.5 * (S_t / A_rotor) * (CL_t * np.sin(alpha) - CD_t * np.cos(alpha))
    Fwb = mu**2 * 0.5 * (S_wb / A_rotor) * (CL_wb * np.sin(alpha) - CD_wb * np.cos(alpha))
    Fb = -W_b * np.sin(alpha) / (rho_air * A_rotor * omega**2 * (D/2)**2)

    return Frotor + Fn + Ft + Fwb + Fb

def forces_z(alpha, theta_0, mu, shaft_pitch, de):
    V = mu * omega * D / 2
    theta1s = stabilator(de, V)
    CT = compute_CT(theta_0, V, shaft_pitch, theta1s)
    CHx = compute_CHx(theta_0, V, shaft_pitch, theta1s)
    alpha_n = alpha + shaft_pitch
    eps = eps_0 + eps_sensi * alpha
    alpha_t = alpha - eps + de
    CD_n = get_CD(alpha_n, "n")
    CL_t = get_CL(alpha_t, "t")
    CD_t = get_CD(alpha_t, "t")
    CL_wb = get_CL(alpha, "wb")
    CD_wb = get_CD(alpha, "wb")

    Frotor = 2 * (CT * np.sin(shaft_pitch) + CHx * np.cos(shaft_pitch))
    Fn = mu**2 * (S_n / A_rotor) * CD_n * np.sin(alpha) - 2 * W_n * np.cos(alpha) / (rho_air * A_rotor * omega**2 * (D/2)**2)
    Ft = mu**2 * 0.5 * (S_t / A_rotor) * (CL_t * np.cos(alpha) + CD_t * np.sin(alpha))
    Fwb = mu**2 * 0.5 * (S_wb / A_rotor) * (CL_wb * np.cos(alpha) + CD_wb * np.sin(alpha))
    Fb = -W_b * np.cos(alpha) / (rho_air * A_rotor * omega**2 * (D/2)**2) 

    return Frotor + Fn + Ft + Fwb + Fb

def moment(alpha, theta_0, mu, shaft_pitch, de):
    V = mu * omega * D / 2
    theta1s = stabilator(de, V)
    CT = compute_CT(theta_0, V, shaft_pitch, theta1s)
    CHx = compute_CHx(theta_0, V, shaft_pitch, theta1s)
    alpha_n = alpha + shaft_pitch
    eps = eps_0 + eps_sensi * alpha
    alpha_t = alpha - eps + de
    CD_n = get_CD(alpha_n, "n")
    CL_t = get_CL(alpha_t, "t")
    CD_t = get_CD(alpha_t, "t")
    CL_wb = get_CL(alpha, "wb")
    CD_wb = get_CD(alpha, "wb")

    Xr = 2 * (CT * np.cos(shaft_pitch) - CHx * np.sin(shaft_pitch))
    Zr = 2 * (CT * np.sin(shaft_pitch) + CHx * np.cos(shaft_pitch))
    Fr = np.array([Xr, Zr])
    Fn = np.array([-mu**2 * (S_n / A_rotor) * CD_n * np.cos(alpha) - 2 * W_n * np.sin(alpha) / (rho_air * A_rotor * omega**2 * (D/2)**2), 
          mu**2 * (S_n / A_rotor) * CD_n * np.sin(alpha) - 2 * W_n * np.cos(alpha) / (rho_air * A_rotor * omega**2 * (D/2)**2)])
    Ft = np.array([mu**2 * 0.5 * (S_t / A_rotor) * (CL_t * np.sin(alpha) - CD_t * np.cos(alpha)),
          mu**2 * 0.5 * (S_t / A_rotor) * (CL_t * np.cos(alpha) + CD_t * np.sin(alpha))])
    Fwb = np.array([mu**2 * 0.5 * (S_wb / A_rotor) * (CL_wb * np.sin(alpha) - CD_wb * np.cos(alpha)),
           mu**2 * 0.5 * (S_wb / A_rotor) * (CL_wb * np.cos(alpha) + CD_wb * np.sin(alpha))])
    Fb = np.array([-W_b * np.sin(alpha) / (rho_air * A_rotor * omega**2 * (D/2)**2), 
          -W_b * np.cos(alpha) / (rho_air * A_rotor * omega**2 * (D/2)**2)])

    dr = np.array([-l_nac + l_hub * np.cos(shaft_pitch),
                    l_hub * np.sin(shaft_pitch)])

    d_t = np.array([-l_t, 0])
    d_b = np.array([-l_c, z_c])
    d_n = np.array([-l_nac + l2 * np.cos(shaft_pitch),
                    l2 * np.sin(shaft_pitch)])
    d_wb = np.array([-l_wb, 0])

    M_wing = mu**2 * 0.5 * (S_wb / A_rotor) * Cm0_wb

    Mr = np.cross(Fr, dr)
    Mn = np.cross(Fn, d_n)
    Mt = np.cross(Ft, d_t)
    Mb = np.cross(Fb, d_b)
    return Mr + Mn + Mt + Mb + M_wing

    

theta_hover, theta_n_hover = compute_pitch_hover()
trim_hover = compute_trim_hover(theta_n_hover)

print(f"Pitch angle for hover: {np.rad2deg(theta_hover):.2f} degrees")
print(f"Pitch angle for hover nacelle: {np.rad2deg(theta_n_hover):.2f} degrees")
print(f"Trim pitch angle for hover: {np.rad2deg(trim_hover):.2f} degrees")
