import numpy as np
from numpy.linalg import eig, solve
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

V_grid = V.copy()
shaft_pitch_grid = shaft_pitch.copy()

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

#TODO: pas sur que les pas soient suffisemment grand
def get_dCTdV(V, theta0, alpha_r, de, h=0.5):
    f1 = compute_CT(theta0, V-h, alpha_r, stabilator(de, V-h))
    f2 = compute_CT(theta0, V+h, alpha_r, stabilator(de, V+h))
    return (f2 - f1)/(2*h)

def get_dCTdalpha(V, theta0, alpha_r, de, h=np.radians(0.5)):
    f1 = compute_CT(theta0, V, alpha_r-h, stabilator(de, V))
    f2 = compute_CT(theta0, V, alpha_r+h, stabilator(de, V))
    return (f2 - f1)/(2*h)

def get_dCHxdV(V, theta0, alpha_r, de, h=0.5):
    f1 = compute_CHx(theta0, V-h, alpha_r, stabilator(de, V-h))
    f2 = compute_CHx(theta0, V+h, alpha_r, stabilator(de, V+h))
    return (f2 - f1)/(2*h)

def get_dCHxdalpha(V, theta0, alpha_r, de, h=np.radians(0.5)):
    f1 = compute_CHx(theta0, V, alpha_r-h, stabilator(de, V))
    f2 = compute_CHx(theta0, V, alpha_r+h, stabilator(de, V))
    return (f2 - f1)/(2*h)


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


def test_sol(mu, shaft_pitch, sol, info, ier):
    alpha, th0, de = sol
    Vtrim = mu * omega * D * 0.5
    return (ier == 1
          and np.max(np.abs(info['fvec'])) < 1e-8
          and np.deg2rad(-20) <= de <= np.deg2rad(10)
          and theta0.min() <= np.rad2deg(th0) <= theta0.max()
          and shaft_pitch_grid.min() <= np.rad2deg(alpha + shaft_pitch) <= shaft_pitch_grid.max()
          and V_grid.min() <= Vtrim <= V_grid.max())


def trim(mu, shaft_pitch, x0=[0,0,0]):
    # Interogation: Theta_0 c'est bien le blade pitch *débile*
    def func(x):
        alpha, theta_0, de = x
        F = forces(alpha, theta_0, mu, shaft_pitch, de)
        M = moment(alpha, theta_0, mu, shaft_pitch, de)
        return [F[0], F[1], M]

    try: sol, info, ier, _ = fsolve(func, x0, full_output=True)
    except Exception: return np.array([np.nan, np.nan, np.nan]), False
    return sol, test_sol(mu, shaft_pitch, sol, info, ier)

def Q5():
    mus = np.linspace(0, 0.5, 100)
    print(mus)
    thetans = np.linspace(0, 0.5*np.pi, 100)
    res = np.full((3, len(thetans), len(mus)), np.nan)
    default = [[-0.2, 0.08, 0.0], [0.05, 0.2, 0.0], [0.0, 0.0, 0.0], [-0.1, 0.3, -0.1]]
    prev_col = [None] * len(mus)    
    for j in reversed(range(len(thetans))):          # theta_nac de 90 vers 0
        last = None                                  # voisin en mu (meme theta_nac)
        for i, mu in enumerate(mus):
            guesses = [g for g in (last, prev_col[i]) if g is not None] + default
            for g0 in guesses:                       # plusieurs essais
                sol, ok = trim(mu, thetans[j], g0)
                if ok:
                    res[:, j, i] = sol
                    last = sol
                    prev_col[i] = sol                # voisin en theta_nac (meme mu)
                    break

    np.savez("trim_maps.npz", mus=mus, thn=thetans, res=res)

def Q6():
    data = np.load("trim_maps.npz")
    mus, thn, res = data["mus"], data["thn"], data["res"]
    Rr = 0.5 * D
    K = rho_air * A_rotor * (omega * Rr)**2
    ratio = np.full((len(thn), len(mus)), np.nan)
    eta   = np.full((len(thn), len(mus)), np.nan)

    for j in range(len(thn)):
        for i in range(len(mus)):
            alpha, th0, de = res[:, j, i]
            if np.isnan(alpha): continue
            Vt = mus[i] * omega * Rr
            alpha_r = alpha + thn[j]
            theta1s = stabilator(de, Vt)
            T = compute_CT(th0, Vt, alpha_r, theta1s) * K
            H = compute_CHx(th0, Vt, alpha_r, theta1s) * K
            P = 2 * compute_CQ(th0, Vt, alpha_r) * K * Rr * omega
            ratio[j, i] = P / (2 * P_max)
            if Vt > 5:                                  # eta n'a pas de sens en hover
                eta[j, i] = 2 * (T*np.cos(alpha_r) - H*np.sin(alpha_r)) * Vt / P

    np.savez("power_ratio.npz", mus=mus, thn=thn, ratio=ratio, eta=eta)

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
    a_wb = get_dCLdalpha(alpha_eq, 'wb')
    a_t_eff = (S_t / S_wb) * get_dCLdalpha(alpha_t, 't') * (1 - eps_sensi)
    a = a_wb + a_t_eff

    x_n = (a_wb * l_wb + a_t_eff * l_t) / a
    return x_n / c_wb

Vin = 35
Vout = 90

def get_theta_n(V):
    if V < Vin: return np.pi/2
    if V > Vout: return 0
    return 0.5 * np.pi * (Vout - V)/(Vout - Vin)

def get_dCLdalpha(alpha, type, h=1e-3):
    ### Différence centrée parce que même les fénéants ont des standards
    f1 = get_CL(alpha - h, type)
    f2 = get_CL(alpha + h, type)
    return (f2 - f1) / (2*h)

def get_dCDdalpha(alpha, type, h=1e-3):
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
    # return - Cz * np.cos(theta_0)
    ### c'est pas bon, faut utiliser Cx ?
    return 2*W_tot / (rho_air * S_wb * V**2) 

def get_Cx_alpha(alpha_eq, de_eq, theta_nac):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    alpha_n = alpha_eq + theta_nac
    CLwb0 = get_CL(alpha_eq, 'wb')
    CLt0 = get_CL(alpha_t, 't')
    CDt0 = get_CD(alpha_t, 't')
    eps = alpha_eq * eps_sensi + eps_0

    dCDwb = get_dCDdalpha(alpha_eq, 'wb')
    dCDn = get_dCDdalpha(alpha_n, 'n')
    dCDt = get_dCDdalpha(alpha_t, 't')
    dCLt = get_dCLdalpha(alpha_t, 't')

    k = 1 - eps_sensi

    L = CLwb0 + (S_t/S_wb) * (CLt0 * np.cos(eps) * k - dCLt * np.sin(eps) * k)
    D = dCDwb + 2*(S_n/S_wb) * dCDn + (S_t/S_wb) * (dCDt * np.cos(eps) * k + CDt0 * np.sin(eps) * k)
    return L - D
    # return CLwb0 + (S_t/S_wb) * CLt0 * (1 - eps_sensi) - (dCDwb + (S_t/S_wb)*dCDt + 2*(S_n/S_wb)*dCDn)

def get_Cx_u(): return 0

def get_Cm0(V, alpha_eq, de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    alpha_n = alpha_eq + theta_n
    eps =  alpha_eq * eps_sensi + eps_0

    CDwb, CLwb = get_CD(alpha_eq, 'wb'), get_CL(alpha_eq, 'wb')
    CDt, CLt = get_CD(alpha_t, 't'), get_CL(alpha_t, 't')
    CDn = get_CD(alpha_n, 'n')
    Fwb = np.array([-CDwb, -CLwb])
    Ft = -(S_t/S_wb) * np.array([CDt * np.cos(eps) + CLt * np.sin(eps), CLt * np.cos(eps) - CDt * np.sin(eps)])
    Fn = -2*(S_n/S_wb) * np.array([CDn, 0])
    x_cg, y_cg = get_CG(theta_n)
    d_wb = np.array([x_cg - l_wb, y_cg])
    d_t = np.array([x_cg-l_t, y_cg])
    d_n = np.array([x_cg - l_nac + l2 * np.cos(theta_n) , y_cg-l2 * np.sin(theta_n)])

    ca, sa = np.cos(alpha_eq), np.sin(alpha_eq)
    R = np.array([[ca, sa], [-sa, ca]]) # Matrice de rotation pour passer de l'axe de ref à X
    d_wb, d_t, d_n = R @ d_wb, R @ d_t, R @ d_n

    Cm = Cm0_wb + (np.cross(Fwb, d_wb) + np.cross(Ft, d_t) + np.cross(Fn, d_n))/ c_wb
    return Cm

def get_Cz_alpha(alpha_eq, de_eq, theta_nac_eq):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    alpha_n = alpha_eq + theta_nac_eq
    eps = alpha_eq * eps_sensi + eps_0
    CDwb0 = get_CD(alpha_eq, 'wb')
    CDn0 = get_CD(alpha_n, 'n')
    CDt0 = get_CD(alpha_t, 't')
    CLt0 = get_CL(alpha_t, 't')

    dCLwb = get_dCLdalpha(alpha_eq, 'wb')
    dCLt = get_dCLdalpha(alpha_t, 't')
    dCDt = get_dCDdalpha(alpha_t, 't')
    
    k = 1 - eps_sensi

    L = dCLwb + (S_t/S_wb) * (dCLt * np.cos(eps)*k + CLt0 * np.sin(eps) * (1 - eps_sensi))
    D = CDwb0 + 2*(S_n/S_wb) * CDn0  + (S_t/S_wb) * (-dCDt*np.sin(eps)*k + CDt0 * np.cos(eps)*(1-eps_sensi))
    return -L - D
    
    return -(dCLwb + (S_t/S_wb)*dCLt*(1 - eps_sensi)) - (CDwb0 + 2*(S_n/S_wb)*CDn0 + (S_t/S_wb)*CDt0)

def get_Cz_u(): return 0

def get_Cz_q(alpha_eq, de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    dCLt = get_dCLdalpha(alpha_t, 't')
    VH = get_VH(theta_n)
    return -2 * dCLt * VH

def get_Cz_alpha_dot(alpha_eq, de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    dCLt = get_dCLdalpha(alpha_t, 't')
    VH = get_VH(theta_n)
    return -2 * dCLt * VH * eps_sensi

def get_Cm_alpha_dot(alpha_eq, de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    dCLt = get_dCLdalpha(alpha_t, 't')
    VH = get_VH(theta_n)
    x_cg, y_cg = get_CG(theta_n)
    return -2 * dCLt * VH * eps_sensi * ((l_t-x_cg)/c_wb)

def get_Cm_alpha(alpha_eq,  de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    a = get_dCLdalpha(alpha_eq, 'wb') + (S_t / S_wb) * get_dCLdalpha(alpha_t, 't') * (1 - eps_sensi)
    x_cg, y_cg = get_CG(theta_n)
    h = x_cg / c_wb
    hn = get_hn(alpha_eq, de_eq)
    return a * (h - hn)

def get_Cm_q(alpha_eq,  de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    dCLt = get_dCLdalpha(alpha_t, 't')
    VH = get_VH(theta_n)
    x_cg, y_cg = get_CG(theta_n)
    return -2 * dCLt * VH * ((l_t-x_cg)/c_wb)

def get_Xu(V, alpha_eq, de_eq, theta_n):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    alpha_n = alpha_eq + theta_n
    eps = eps_0 + eps_sensi * alpha_eq
    CDwb = get_CD(alpha_eq, 'wb')
    CDn = get_CD(alpha_n, 'n')
    CDt = get_CD(alpha_t, 't')
    CLt = get_CL(alpha_t, 't')
    Cx0 = -CDwb - 2*(S_n/S_wb)*CDn - (S_t/S_wb)*(CDt * np.cos(eps)+CLt*np.sin(eps))
    return rho_air * V * S_wb * Cx0
    # Cxu = get_Cx_u()
    # CW = get_CW(V, alpha_eq, de_eq, theta_n, theta_0)
    # return rho_air * V * S_wb * (CW * np.sin(theta_0) + 0.5 * Cxu) # Normalement c'est û mais ici c'est nul dans tous les cas

def get_Xw(V, alpha_eq, de_eq, theta_n):
    Cx_alpha = get_Cx_alpha(alpha_eq, de_eq, theta_n)
    return 0.5 * rho_air * V * S_wb * Cx_alpha

def get_Zu(V, alpha_eq, de_eq, theta_n, theta_0):
    alpha_t = get_alpha_t(de_eq, alpha_eq)
    alpha_n = alpha_eq + theta_n
    eps = eps_0 + eps_sensi * alpha_eq
    CLwb = get_CL(alpha_eq, 'wb')
    CDt = get_CD(alpha_t, 't')
    CLt = get_CL(alpha_t, 't')
    Cz0 = - CLwb - (S_t/S_wb) * (CLt*np.cos(eps) - CDt * np.sin(eps))
    return rho_air * V * S_wb * Cz0

    # Czu = get_Cz_u()
    # CW = get_CW(V, alpha_eq, de_eq, theta_n, theta_0)
    # return rho_air * V * S_wb * (-CW * np.cos(theta_0) + 0.5 * Czu) # Normalement c'est û mais ici c'est nul dans tous les cas

def get_Zw(V, alpha_eq, de_eq, theta_n):
    CZ_alpha = get_Cz_alpha(alpha_eq, de_eq, theta_n)
    return 0.5 *rho_air*V*S_wb*CZ_alpha

def get_Zq(V, alpha_eq, de_eq, theta_n):
    Cz_q = get_Cz_q(alpha_eq, de_eq, theta_n)
    return 0.25 * rho_air * V * c_wb * S_wb* Cz_q

def get_Z_w_dot(V, alpha_eq, de_eq, theta_n):
    Cz_alpha_dot = get_Cz_alpha_dot(alpha_eq, de_eq, theta_n)
    return 0.25 * rho_air * c_wb * S_wb * Cz_alpha_dot

def get_Mu(V, alpha_eq, de_eq, theta_n):
    Cm0 = get_Cm0(V, alpha_eq, de_eq, theta_n)
    return rho_air * V * c_wb * S_wb * Cm0

def get_Mw(V, alpha_eq, de_eq, theta_n):
    Cm_alpha = get_Cm_alpha(alpha_eq, de_eq, theta_n)
    return 0.5 * rho_air * V * c_wb * S_wb * Cm_alpha

def get_Mw_dot(alpha_eq, de_eq, theta_n):
    Cm_alpha_dot = get_Cm_alpha_dot(alpha_eq, de_eq, theta_n)
    return 0.25 * rho_air * c_wb**2 * S_wb * Cm_alpha_dot

def get_Mq(V, alpha_eq, de_eq, theta_n):
    Cm_q = get_Cm_q(alpha_eq, de_eq, theta_n)
    return 0.25 * rho_air * V * c_wb**2 * S_wb * Cm_q

def get_Xu_rotor(V, alpha_eq, de_eq, theta_n, theta_0):
    alpha_r = alpha_eq + theta_n
    dCTdV = get_dCTdV(V, theta_0, alpha_r, de_eq)
    dCHcdV = get_dCHxdV(V, theta_0, alpha_r, de_eq)
    return 2 * rho_air * A_rotor * (0.5*D*omega)**2 *(dCTdV * np.cos(alpha_r) - dCHcdV * np.sin(alpha_r))

def get_Zu_rotor(V, alpha_eq, de_eq, theta_n, theta_0):
    alpha_r = alpha_eq + theta_n
    dCTdV = get_dCTdV(V, theta_0, alpha_r, de_eq)
    dCHcdV = get_dCHxdV(V, theta_0, alpha_r, de_eq)
    return -2 * rho_air * A_rotor * (0.5*D*omega)**2 *(dCTdV * np.sin(alpha_r) + dCHcdV * np.cos(alpha_r))

def get_Xw_rotor(V, alpha_eq, de_eq, theta_n, theta_0):
    alpha_r = alpha_eq + theta_n
    dCTdalpha = get_dCTdalpha(V, theta_0, alpha_r, de_eq)
    dCHcdalpha = get_dCHxdalpha(V, theta_0, alpha_r, de_eq)
    return 2 * rho_air * A_rotor * (0.5*D*omega)**2 *(dCTdalpha * np.cos(alpha_r) - dCHcdalpha * np.sin(alpha_r)) / V

def get_Zw_rotor(V, alpha_eq, de_eq, theta_n, theta_0):
    alpha_r = alpha_eq + theta_n
    dCTdalpha = get_dCTdalpha(V, theta_0, alpha_r, de_eq)
    dCHcdalpha = get_dCHxdalpha(V, theta_0, alpha_r, de_eq)
    return -2 * rho_air * A_rotor * (0.5*D*omega)**2 *(dCTdalpha * np.sin(alpha_r) + dCHcdalpha * np.cos(alpha_r)) / V

def get_Mu_rotor(V, alpha_eq, de_eq, theta_n, theta_0):
    R = np.array([[np.cos(alpha_eq), np.sin(alpha_eq)], [-np.sin(alpha_eq), np.cos(alpha_eq)]])
    x_cg, y_cg = get_CG(theta_n)
    d = np.array([x_cg - l_nac + l_hub * np.cos(theta_n), y_cg - l_hub * np.sin(theta_n)])
    Xu = get_Xu_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    Zu = get_Zu_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    X = np.array([Xu, Zu])
    return np.cross(X, R@d)

def get_Mw_rotor(V, alpha_eq, de_eq, theta_n, theta_0):
    R = np.array([[np.cos(alpha_eq), np.sin(alpha_eq)], [-np.sin(alpha_eq), np.cos(alpha_eq)]])
    x_cg, y_cg = get_CG(theta_n)
    d = np.array([x_cg - l_nac + l_hub * np.cos(theta_n), y_cg - l_hub * np.sin(theta_n)])
    Xw = get_Xw_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    Zw = get_Zw_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    X = np.array([Xw, Zw])
    return np.cross(X, R@d)

def get_Xq_rotor(V, alpha_eq, de_eq, theta_n, theta_0):
    R = np.array([[np.cos(alpha_eq), np.sin(alpha_eq)], [-np.sin(alpha_eq), np.cos(alpha_eq)]])
    x_cg, y_cg = get_CG(theta_n)
    d = R @ np.array([x_cg - l_nac + l_hub * np.cos(theta_n), y_cg - l_hub * np.sin(theta_n)])
    Xu = get_Xu_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    Xw = get_Xw_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    return Xu * d[1] - Xw * d[0]

def get_Zq_rotor(V, alpha_eq, de_eq, theta_n, theta_0):
    R = np.array([[np.cos(alpha_eq), np.sin(alpha_eq)], [-np.sin(alpha_eq), np.cos(alpha_eq)]])
    x_cg, y_cg = get_CG(theta_n)
    d = R @ np.array([x_cg - l_nac + l_hub * np.cos(theta_n), y_cg - l_hub * np.sin(theta_n)])
    Zu = get_Zu_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    Zw = get_Zw_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    return Zu * d[1] - Zw * d[0]

def get_Mq_rotor(V, alpha_eq, de_eq, theta_n, theta_0):
    R = np.array([[np.cos(alpha_eq), np.sin(alpha_eq)], [-np.sin(alpha_eq), np.cos(alpha_eq)]])
    x_cg, y_cg = get_CG(theta_n)
    d = np.array([x_cg - l_nac + l_hub * np.cos(theta_n), y_cg - l_hub * np.sin(theta_n)])
    Xq = get_Xq_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    Zq = get_Zq_rotor(V, alpha_eq, de_eq, theta_n, theta_0)
    X = np.array([Xq, Zq])
    return np.cross(X, R@d)

def build_A(V, rotor=0):
    theta_n = get_theta_n(V)
    mu = V / (0.5 * D * omega)
    sol, _ = trim(mu, theta_n)
    alpha_eq, blade_pitch, de_eq = sol
    Xu = get_Xu(V, alpha_eq, de_eq, theta_n)
    Xw = get_Xw(V, alpha_eq, de_eq, theta_n)
    Xq = 0.0
    Zu = get_Zu(V, alpha_eq, de_eq, theta_n, 0)
    Zw = get_Zw(V, alpha_eq, de_eq, theta_n)
    Zwdot = get_Z_w_dot(V, alpha_eq, de_eq, theta_n)
    Zq = get_Zq(V, alpha_eq, de_eq, theta_n)
    Mu = get_Mu(V, alpha_eq, de_eq, theta_n)
    Mw = get_Mw(V, alpha_eq, de_eq, theta_n)
    Mwdot = get_Mw_dot(alpha_eq, de_eq, theta_n)
    Mq = get_Mq(V, alpha_eq ,de_eq, theta_n)
    Iyy = get_Iyy(theta_n)

    if rotor:
        Xu += get_Xu_rotor(V, alpha_eq, de_eq, theta_n, blade_pitch)
        Xw += get_Xw_rotor(V, alpha_eq, de_eq, theta_n, blade_pitch)
        Xq += get_Xq_rotor(V, alpha_eq, de_eq, theta_n, blade_pitch)
        Zu += get_Zu_rotor(V, alpha_eq, de_eq, theta_n, blade_pitch)
        Zw += get_Zw_rotor(V, alpha_eq, de_eq, theta_n, blade_pitch)
        Zq += get_Zq_rotor(V, alpha_eq, de_eq, theta_n, blade_pitch)
        Mu += get_Mu_rotor(V, alpha_eq, de_eq, theta_n, blade_pitch)
        Mw += get_Mw_rotor(V, alpha_eq, de_eq, theta_n, blade_pitch)
        Mq += get_Mq_rotor(V, alpha_eq, de_eq, theta_n, blade_pitch)

    A = np.zeros((4,4))
    A[0,0] = Xu/m_tot
    A[0, 1] = Xw/m_tot
    A[0, 2] = Xq / m_tot 
    A[0, 3] = -g
    A[1, 0] = Zu / (m_tot - Zwdot)
    A[1, 1] = Zw / (m_tot - Zwdot)
    A[1, 2] = (Zq + m_tot * V) / (m_tot - Zwdot)
    A[2, 0] = (Mu + (Zu*Mwdot)/(m_tot - Zwdot))/Iyy
    A[2, 1] = (Mw + (Zw*Mwdot)/(m_tot - Zwdot))/Iyy
    A[2, 2] = (Mq + ((Zq + m_tot * V)*Mwdot)/(m_tot - Zwdot))/Iyy
    A[3, 2] = 1



    return A

def plot_eigenvalues(A):
    vals, vecs = eig(A)
    print(vals)
    for val in vals: plt.scatter(val.real, val.imag)
    plt.grid()
    plt.axhline(0)
    plt.axvline(0)
    plt.show()

def plot_modes_decomp(A, x0, tf, idx):
    vals, vecs = eig(A)
    w = solve(vecs, x0)
    n_modes = len(vals)
    dof = len(x0)
    t = np.linspace(0, tf, 100*tf)
    modes = np.zeros((n_modes, dof, len(t)), dtype=complex)
    for k in range(n_modes):
        modes[k] = w[k] * np.outer(vecs[:, k], np.exp(vals[k] * t))

    x_f = np.sum(modes, axis=0).real
   # Tracé de la composante dof_idx
    plt.figure(figsize=(10, 5))
    plt.plot(t, x_f[idx], 'k-', lw=2, label=f'Total $x_{idx}(t)$')

    for k in range(n_modes):
      if vals[k].imag > 1e-6:
        # Paire complexe conjuguée : on multiplie la partie réelle par 2
        plt.plot(t, 2 * modes[k, idx].real, '--', label=f'Mode oscillatoire (ω={vals[k].imag:.3f})')
      elif abs(vals[k].imag) <= 1e-6:
        plt.plot(t, modes[k, idx].real, '--', label=f'Mode réel (λ={vals[k].real:.3f})')

    plt.xlabel('Temps (s)')
    plt.ylabel(f'$x_{idx}(t)$')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def P2Q5(rotors=True, N=181):
    Vs = np.linspace(5, 95, N)
    eigs = np.full((N, 4), np.nan + 0j)
    for i, V in enumerate(Vs):
        A = build_A(V, rotors)
        if A is None: continue
        eigs[i] = np.sort_complex(eig(A)[0])
    mus = Vs / (0.5 * D * omega)
    np.savez("eigs_rotors.npz" if rotors else "eigs_norotors.npz", Vs=Vs, mus=mus, eigs=eigs)
    return Vs, mus, eigs


#################
##### PART3 #####
#################

if __name__ == "__main__":
    theta_hover, theta_n_hover = compute_pitch_hover()
    trim_hover = compute_trim_hover(theta_n_hover)

    print(f"Pitch angle for hover: {np.rad2deg(theta_hover):.2f} degrees")
    print(f"Pitch angle for hover nacelle: {np.rad2deg(theta_n_hover):.2f} degrees")
    print(f"Trim pitch angle for hover: {np.rad2deg(trim_hover):.2f} degrees")

    # Q5()
    # Q6()
    # P2Q5()
    A = build_A(50, 1)
    # print(A)

    # Matrice des slides
    # A = np.array([
    #     [-0.006868, 0.01395, 0.0, -9.81],
    #     [-0.09055, -0.3151, 235.91, 0.0],
    #     [0.0003894, -0.003366, -0.4285, 0.0],
    #     [0.0, 0.0, 1.0, 0.0],
    # ])
    plot_eigenvalues(A)
    x0 = np.array([0.1, 0, 0, 0]) # u w q theta
    plot_modes_decomp(A, x0, 600, 0)






