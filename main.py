import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

### DATA ###
rho_air = 1.225 # kg/m3
b = 9.8
S = 15.7
S_t = 4.67
b_t = 3.91
Sn = 1.5
D = 7.6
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
eps_0 = 2 # Downwash at alpha_wb = 0 (degrees)
eps_sensi= 0.2 # Downwash sensitivity
l_wb = 0.16 # Distance from datum to wb neutral point (m)
l_t = 6.83
l_nac = 0.24
l_cg = None
z_c = 2.4 # CG height above reference axis without nacelles (m)
l_hub = 2.4 # Distance from tilt articulation to rotor hub
l2 = 0.8 # Distance from tilt articulation to nacelle CG
M_tot = 6800 # Maximum take-off mass
M_nac = 650 # Mass of each nacelle
Iyy_a = 17900 # Mass moment of inertia in pitch in airplane mode (kg/m3)
Iyy_h = 19400 # Mass moment of inertia in pitch in helicopter mode (kg/m3)
P_max = 1160e3 # Maximum power per engine (kW)
AR_wb = b**2 / S
AR_t = b_t**2 / S_t
pi = np.pi

data = pd.read_csv('xv15_hub_loads_dimensionless.csv')
CT = data["CT"] # Rotor thrust coefficient
CHx = data["CHx"] # Hub force coefficient
CQ = data["CQ"] # Torque coefficient
theta_0 = data["theta0_deg"] # Collective pitch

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

def compute_drag_coef(alpha, type):
    CDmax = 1.3
    if type == "wb":
        a = 2 * pi / (1 + (2/AR_wb))
        k = (pi * e_wb * AR_wb)**(-1)
        CD0 = CD0_wb

    elif type == "t":
        a = 2 * pi / (1 + (2/AR_t))
        k = (pi * e_t * AR_t)**(-1)
        CD0 = CD0_t

    elif type == "nacelle": return CD0_n0 + CD0_n1 * (1 - np.cos(alpha))
    
    else: return
    return CD0 + k * (a*alpha)**2 * np.cos(alpha) + (CDmax - CD0) * (1 - np.cos(alpha))**2

def compute_inertia(theta_nac):
    x = theta_nac / 90
    return x * Iyy_h + (1-x) * Iyy_a

def stabilator(de, V):
    if de < -20 or de > 10: return
    kc = -2.5
    Vc = 50
    return kc * max(0, 1 - V/Vc)*de


