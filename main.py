import numpy as np
from numpy.linalg import eig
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
c_wb = S_wb / b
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
P_max = 1160e3 # Maximum power per engine (W)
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
    return CL3 * (np.power(1-alpha_tild, 3/2) - np.sin(2*pi*alpha_tild)/6)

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

def get_a():
    a_wb = 2 * pi /(1 + 2/AR_wb)
    a_t = 2 * pi /(1 + 2/AR_t)
    return a_wb + (S_t/S_wb) * a_t * (1 - eps_sensi)

 
def get_alpha_t(de, alpha):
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
    x = theta_nac / (0.5*np.pi)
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
    theta_n_hover = pi/2 - theta_hover
    return theta_hover, theta_n_hover

def compute_trim_hover(shaft_pitch, V=0):
    def func(theta): 
        CT = compute_CT0(theta[0], V, shaft_pitch)
        return CT - (m_tot * g) / (2*rho_air * A_rotor * omega**2 * (D/2)**2)
    return fsolve(func, [0.1])[0]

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

def forces(alpha, theta_0, mu, shaft_pitch, de):
    V = mu * omega * D / 2
    theta1s = stabilator(de, V)
    alpha_n = alpha + shaft_pitch

    # CT = compute_CT(theta_0, V, shaft_pitch, theta1s)
    # CHx = compute_CHx(theta_0, V, shaft_pitch, theta1s)
    CT = compute_CT(theta_0, V, alpha_n, theta1s)
    CHx = compute_CHx(theta_0, V, alpha_n, theta1s)

    eps = eps_0 + eps_sensi * alpha
    alpha_t = alpha - eps + de
    CD_n = get_CD(alpha_n, "n")
    CL_t = get_CL(alpha_t, "t")
    CD_t = get_CD(alpha_t, "t")
    CL_wb = get_CL(alpha, "wb")
    CD_wb = get_CD(alpha, "wb")

    Ft = 0.5 * (S_t/A_rotor) * mu**2 * np.array([CL_t * np.sin(alpha - eps) - CD_t * np.cos(alpha - eps),
                                                 CL_t * np.cos(alpha - eps) + CD_t * np.sin(alpha - eps)])

    Fwb = 0.5 * (S_wb/A_rotor) * mu**2 * np.array([CL_wb * np.sin(alpha) - CD_wb * np.cos(alpha),
                                                 CL_wb * np.cos(alpha) + CD_wb * np.sin(alpha)])

    Fr = 2*np.array([-CHx * np.sin(shaft_pitch) + CT * np.cos(shaft_pitch), 
                    CHx * np.cos(shaft_pitch) + CT * np.sin(shaft_pitch)])

    Fn = (S_n/A_rotor) * mu**2 * np.array([-CD_n * np.cos(alpha),
                                           CD_n * np.sin(alpha)])

    W = - ((W_b + 2*W_n) / (rho_air * A_rotor * (0.5 * D * omega)**2)) * np.array([np.sin(alpha),
                                                                                   np.cos(alpha)])
    
    return Ft + Fr + Fn + W + Fwb

def moment(alpha, theta_0, mu, shaft_pitch, de):
    V = mu * omega * D / 2
    theta1s = stabilator(de, V)
    alpha_n = alpha + shaft_pitch

    CT = compute_CT(theta_0, V, alpha_n, theta1s)
    CHx = compute_CHx(theta_0, V, alpha_n, theta1s)
    alpha_n = alpha + shaft_pitch
    eps = eps_0 + eps_sensi * alpha
    alpha_t = alpha - eps + de
    CD_n = get_CD(alpha_n, "n")
    CL_t = get_CL(alpha_t, "t")
    CD_t = get_CD(alpha_t, "t")
    CL_wb = get_CL(alpha, "wb")
    CD_wb = get_CD(alpha, "wb")


    Ft = 0.5 * (S_t/A_rotor) * mu**2 * np.array([CL_t * np.sin(alpha - eps) - CD_t * np.cos(alpha - eps),
                                                    CL_t * np.cos(alpha - eps) + CD_t * np.sin(alpha - eps)])

    Fwb = 0.5 * (S_wb/A_rotor) * mu**2 * np.array([CL_wb * np.sin(alpha) - CD_wb * np.cos(alpha),
                                                    CL_wb * np.cos(alpha) + CD_wb * np.sin(alpha)])

    Fr = 2*np.array([-CHx * np.sin(shaft_pitch) + CT * np.cos(shaft_pitch), 
                        CHx * np.cos(shaft_pitch) + CT * np.sin(shaft_pitch)])

    Fn = (S_n/A_rotor) * mu**2 * np.array([-CD_n * np.cos(alpha),
                                            CD_n * np.sin(alpha)])

    Wb = - ((W_b) / (rho_air * A_rotor * (0.5 * D * omega)**2)) * np.array([np.sin(alpha),
                                                                            np.cos(alpha)])

    Wn = - (2*W_n / (rho_air * A_rotor * (0.5 * D * omega)**2)) * np.array([np.sin(alpha),
                                                                            np.cos(alpha)])

    d_t = np.array([-l_t + l_wb, 0]) / c_wb
    d_b = np.array([-l_c + l_wb, z_c]) / c_wb
    d_wb = np.array([0, 0]) / c_wb
    d_n = np.array([-l_nac + l2 * np.cos(shaft_pitch) + l_wb, l2 * np.sin(shaft_pitch)]) / c_wb
    d_r = np.array([-l_nac + l_hub * np.cos(shaft_pitch) + l_wb, l_hub * np.sin(shaft_pitch)]) / c_wb

    M_wing = 0.5 * (S_wb / A_rotor) * mu**2 * Cm0_wb *(c_wb/c_wb)

    return M_wing - np.cross(Ft, d_t) - np.cross(Fwb, d_wb) - np.cross(Fr, d_r) - np.cross(Fn + Wn, d_n) - np.cross(Wb, d_b)


def trim(mu, shaft_pitch, x0=[0,0,0]):
    # Interogation: Theta_0 c'est bien le blade pitch *débile*
    def func(x):
        alpha, theta_0, de = x
        F = forces(alpha, theta_0, mu, shaft_pitch, de)
        M = moment(alpha, theta_0, mu, shaft_pitch, de)
        return [F[0], F[1], M]
    sol = fsolve(func, x0)
    return sol


theta_hover, theta_n_hover = compute_pitch_hover()
trim_hover = compute_trim_hover(theta_n_hover)

print(f"Pitch angle for hover: {np.rad2deg(theta_hover):.2f} degrees")
print(f"Pitch angle for hover nacelle: {np.rad2deg(theta_n_hover):.2f} degrees")
print(f"Trim pitch angle for hover: {np.rad2deg(trim_hover):.2f} degrees")



#################
##### PART2 #####
#################

def get_Iyy(theta_n):
    x = theta_n / (0.5*pi)
    return x * Iyy_h + (1-x)*Iyy_a

def get_CG(theta_n):
    # x_cg: Distance du datum, positive vers l'arrière
    # y_cg: distance de l'axe de ref de l'appareil, positif vers le haut
    x_cg = (2*m_n * (l_nac - l2 * np.cos(theta_n)) + m_b * (l_c))/m_tot
    y_cg = (2*m_n*l2*np.sin(theta_n) + m_b * z_c) / m_tot
    return x_cg, y_cg

def get_VH(theta_n):
    x_cg, y_cg = get_CG(theta_n)
    return (S_t / S_wb) * ((l_t-x_cg) / c_wb)

def get_hn(alpha_eq, de_eq):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    a_wb = get_dCL(alpha_eq, 'wb')
    a_t_eff = (S_t / S_wb) * get_dCL(alpha_t, 't') * (1 - eps_sensi)
    a = a_wb + a_t_eff

    x_n = (a_wb * l_wb + a_t_eff * l_t) / a
    return x_n / c_wb

Vin = 35
Vout = 90

def get_theta_n(V):
    if V < Vin: return np.pi/2
    if V > Vout: return 0
    return 0.5 * np.pi * (Vout - V)/(Vout - Vin)

def get_dCL(alpha, type, h=1e-3):
    ### Différence centrée parce que même les fénéants ont des standards
    f1 = get_CL(alpha - h, type)
    f2 = get_CL(alpha + h, type)
    return (f2 - f1) / (2*h)

def get_dCD(alpha, type, h=1e-3):
    f1 = get_CD(alpha - h, type)
    f2 = get_CD(alpha + h, type)
    return (f2 - f1) / (2*h)


def get_CW(V, alpha_eq, de_eq, theta_n, theta_0):
    # CW = -Cz sinon en utilisant la masse on prend le rotor avec 
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    CLwb = get_CL(alpha_eq, 'wb')
    eps = eps_0 + eps_sensi * alpha_eq
    Clt = get_CL(alpha_t, 't')
    Cz = - CLwb - (S_t/S_wb) * Clt * np.cos(eps)
    return - Cz * np.cos(theta_0)
    ### c'est pas bon, faut utiliser Cx
    return 2*W_tot / (rho_air * S_wb * V**2) 

def get_Cx_alpha(alpha_eq, de_eq, theta_nac):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    alpha_n = alpha_eq + theta_nac
    CLwb0 = get_CL(alpha_eq, 'wb')
    CLt0 = get_CL(alpha_t, 't')

    dCDwb = get_dCD(alpha_eq, 'wb')
    dCDn = get_dCD(alpha_n, 'n')
    dCDt = get_dCD(alpha_t, 't')
    return CLwb0 + (S_t/S_wb) * CLt0 * (1 - eps_sensi) - (dCDwb + (S_t/S_wb)*dCDt + 2*(S_n/S_wb)*dCDn)

def get_Cx_u(): return 0

def get_Cm_u(): return 0

def get_Cz_alpha(alpha_eq, de_eq, theta_nac_eq):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    alpha_n = alpha_eq + theta_nac_eq
    CDwb0 = get_CD(alpha_eq, 'wb')
    CDn0 = get_CD(alpha_n, 'n')
    CDt0 = get_CD(alpha_t, 't')

    dCLwb = get_dCL(alpha_eq, 'wb')
    dCLt = get_dCL(alpha_t, 't')
    return -(dCLwb + (S_t/S_wb)*dCLt) - (CDwb0 + 2*(S_n/S_wb)*CDn0 + (S_t/S_wb)*CDt0*(1 - eps_sensi))

def get_Cz_u(): return 0

def get_Cz_q(alpha_eq, de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    dCLt = get_dCL(alpha_t, 't')
    VH = get_VH(theta_n)
    return -2 * dCLt * VH

def get_Cz_alpha_dot(alpha_eq, de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    dCLt = get_dCL(alpha_t, 't')
    VH = get_VH(theta_n)
    return -2 * dCLt * VH * eps_sensi

def get_Cm_alpha_dot(alpha_eq, de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    dCLt = get_dCL(alpha_t, 't')
    VH = get_VH(theta_n)
    x_cg, y_cg = get_CG(theta_n)
    return -2 * dCLt * VH * eps_sensi * ((l_t-x_cg)/c_wb)

def get_Cm_alpha(alpha_eq,  de_eq, theta_n):
    a = get_a()
    x_cg, y_cg = get_CG(theta_n)
    h = x_cg / c_wb
    hn = get_hn(alpha_eq, de_eq)
    return a * (h - hn)

def get_Cm_q(alpha_eq,  de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    dCLt = get_dCL(alpha_t, 't')
    VH = get_VH(theta_n)
    x_cg, y_cg = get_CG(theta_n)
    return -2 * dCLt * VH * ((l_t-x_cg)/c_wb)

def get_Xu(V, alpha_eq, de_eq, theta_n, theta_0):
    Cxu = get_Cx_u()
    CW = get_CW(V, alpha_eq, de_eq, theta_n, theta_0)
    return rho_air * V * S_wb * (CW * np.sin(theta_0) + 0.5 * Cxu) # Normalement c'est û mais ici c'est nul dans tous les cas

def get_Xw(V, alpha_eq, de_eq, theta_n):
    Cx_alpha = get_Cx_alpha(alpha_eq, de_eq, theta_n)
    return 0.5 * rho_air * V * S_wb * Cx_alpha

def get_Zu(V, alpha_eq, de_eq, theta_n, theta_0):
    Czu = get_Cz_u()
    CW = get_CW(V, alpha_eq, de_eq, theta_n, theta_0)
    return rho_air * V * S_wb * (-CW * np.cos(theta_0) + 0.5 * Czu) # Normalement c'est û mais ici c'est nul dans tous les cas

def get_Zw(V, alpha_eq, de_eq, theta_n):
    CZ_alpha = get_Cz_alpha(alpha_eq, de_eq, theta_n)
    return 0.5 *rho_air*V*S_wb*CZ_alpha

def get_Zq(V, alpha_eq, de_eq, theta_n):
    Cz_q = get_Cz_q(alpha_eq, de_eq, theta_n)
    return 0.25 * rho_air * V * c_wb * S_wb* Cz_q

def get_Z_w_dot(V, alpha_eq, de_eq, theta_n):
    Cz_alpha_dot = get_Cz_alpha_dot(alpha_eq, de_eq, theta_n)
    return 0.25 * rho_air * c_wb * S_wb * Cz_alpha_dot

def get_Mu(V):
    Cm_u = get_Cm_u()
    return 0.5 * rho_air * V * c_wb * S_wb * Cm_u

def get_Mw(V, alpha_eq, de_eq, theta_n):
    Cm_alpha = get_Cm_alpha(alpha_eq, de_eq, theta_n)
    return 0.5 * rho_air * V * c_wb * S_wb * Cm_alpha

def get_Mw_dot(alpha_eq, de_eq, theta_n):
    Cm_alpha_dot = get_Cm_alpha_dot(alpha_eq, de_eq, theta_n)
    return 0.25 * rho_air * c_wb**2 * S_wb * Cm_alpha_dot

def get_Mq(V, alpha_eq, de_eq, theta_n):
    Cm_q = get_Cm_q(alpha_eq, de_eq, theta_n)
    return 0.25 * rho_air * V * c_wb**2 * S_wb * Cm_q

def build_A(V):
    theta_n = get_theta_n(V)
    mu = V / (0.5 * D * omega)
    alpha_eq, blade_pitch, de_eq = trim(mu, theta_n)
    Xu = get_Xu(V, alpha_eq, de_eq, theta_n, 0)
    Xw = get_Xw(V, alpha_eq, de_eq, theta_n)
    Zu = get_Zu(V, alpha_eq, de_eq, theta_n, 0)
    Zw = get_Zw(V, alpha_eq, de_eq, theta_n)
    Zwdot = get_Z_w_dot(V, alpha_eq, de_eq, theta_n)
    Zq = get_Zq(V, alpha_eq, de_eq, theta_n)
    Mu = get_Mu(V)
    Mw = get_Mw(V, alpha_eq, de_eq, theta_n)
    Mwdot = get_Mw_dot(alpha_eq, de_eq, theta_n)
    Mq = get_Mq(V, alpha_eq ,de_eq, theta_n)
    Iyy = get_Iyy(theta_n)

    A = np.zeros((4,4))
    A[0,0] = Xu/m_tot
    A[0, 1] = Xw/m_tot
    A[0, 3] = -g
    A[1, 0] = Zu / (m_tot - Zwdot)
    A[1, 1] = Zw / (m_tot - Zwdot)
    A[1, 2] = (Zq + m_tot * V) / (m_tot - Zwdot)
    A[2, 0] = (Mu + (Zu*Mwdot)/(m_tot - Zwdot))/Iyy
    A[2, 1] = (Mw + (Zw*Mwdot)/(m_tot - Zwdot))/Iyy
    A[2, 2] = (Mq + ((Zq + m_tot * V)*Mwdot)/(m_tot - Zwdot))/Iyy
    A[3, 2] = 1

    return A

def get_modes(A):
    vals, vecs = eig(A)
    for val in vals: plt.scatter(val.real, val.imag)
    plt.grid()
    plt.axhline(0)
    plt.axvline(0)
    plt.show()
    

A = build_A(95)
get_modes(A)




