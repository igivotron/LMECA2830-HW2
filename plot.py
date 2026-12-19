import numpy as np
import matplotlib.pyplot as plt
from main import omega, D, rho_air, A_rotor, P_max, compute_CQ   # adapte aux noms réels

data = np.load("trim_maps.npz")
mus, thn, res = data["mus"], data["thn"], data["res"]   # res[variable, theta_nac, mu]

labels = [r"$\alpha$ (deg)", r"$\theta_0$ (deg)", r"$\delta_e$ (deg)"]
cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("lightgray")                               # gris : pas de trim

fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
for k, ax in enumerate(axs):
    Z = np.ma.masked_invalid(np.rad2deg(res[k]))
    m = ax.pcolormesh(mus, np.rad2deg(thn), Z, shading="auto", cmap=cmap)
    fig.colorbar(m, ax=ax, label=labels[k])
    ax.set_xlabel(r"$\mu$")
    ax.set_title(labels[k])
axs[0].set_ylabel(r"$\theta_{nac}$ (deg)")
fig.suptitle("Trim du XV-15 en vol en palier (gris : pas de trim)")
plt.tight_layout()
plt.savefig("trim_maps.pdf")
plt.show()

### Q6 ###

dataP = np.load("power_ratio.npz")
mus, thn, ratio, eta = dataP["mus"], dataP["thn"], dataP["ratio"], dataP["eta"]   # res[variable, theta_nac, mu]

cmap = plt.get_cmap("plasma").copy(); cmap.set_bad("lightgray")
fig, ax = plt.subplots(figsize=(7, 5))
m = ax.pcolormesh(mus, np.rad2deg(thn), np.ma.masked_invalid(ratio), shading="auto", cmap=cmap)
fig.colorbar(m, label=r"$P_{req}/P_{dispo}$")
ax.contour(mus, np.rad2deg(thn), np.ma.masked_invalid(ratio), levels=[1.0], colors="k")

# theta_nac de puissance minimale pour chaque mu
r = np.where(np.isnan(ratio), np.inf, ratio)
jmin = np.argmin(r, axis=0)
ok = np.isfinite(r[jmin, np.arange(len(mus))])
ax.plot(mus[ok], np.rad2deg(thn[jmin[ok]]), "w--", label="puissance minimale")

ax.set_xlabel(r"$\mu$"); ax.set_ylabel(r"$\theta_{nac}$ (deg)")
ax.legend(); plt.tight_layout()
plt.savefig("power_ratio.pdf"); plt.show()


### Carte du rendement de propulsion eta ###
eta_m = np.ma.masked_invalid(eta)

fig, ax = plt.subplots(figsize=(7, 5))
cmap_eta = plt.get_cmap("viridis").copy(); cmap_eta.set_bad("lightgray")
m = ax.pcolormesh(mus, np.rad2deg(thn), eta_m, shading="auto",
                  cmap=cmap_eta, vmin=0, vmax=1.2)
fig.colorbar(m, label=r"$\eta = X_r V / P_{arbres}$")

# eta > 1 : impossible physiquement -> tableau incohérent
bad = np.ma.masked_where(~(eta > 1.0), np.ones_like(eta))
ax.pcolormesh(mus, np.rad2deg(thn), bad, shading="auto",
              cmap=plt.matplotlib.colors.ListedColormap(["red"]))

# zone de rendement réaliste (0.6 a 0.9) en contour
ax.contour(mus, np.rad2deg(thn), eta_m, levels=[0.6, 0.9], colors="w",
           linestyles=["--", "-"], linewidths=1)

ax.set_xlabel(r"$\mu$"); ax.set_ylabel(r"$\theta_{nac}$ (deg)")
ax.set_title(r"Rendement de propulsion (rouge : $\eta>1$)")
plt.tight_layout()
plt.savefig("eta_map.pdf"); plt.show()




### Valeurs propres ###
dataV = np.load("eigs_rotors.npz")
Vs, mus, eigs = dataV["Vs"], dataV["mus"], dataV["eigs"]

fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))

# 1) lieu des racines, couleur = V
for k in range(4):
    sc = axs[0].scatter(eigs[:, k].real, eigs[:, k].imag, c=Vs, cmap="viridis", s=8)
fig.colorbar(sc, ax=axs[0], label="V (m/s)")
axs[0].axhline(0, color="k", lw=.5); axs[0].axvline(0, color="k", lw=.5)
axs[0].set_xlabel("Re(λ) [1/s]"); axs[0].set_ylabel("Im(λ) [rad/s]"); axs[0].grid(alpha=.3)

# 2) frequence et amortissement des modes oscillants, 3) T_1/2 de tous les modes
for k in range(4):
    lam = eigs[:, k]
    osc = np.abs(lam.imag) > 1e-9
    wn = np.where(osc, np.abs(lam), np.nan)
    zeta = np.where(osc, -lam.real / np.abs(lam), np.nan)
    axs[1].plot(mus[lam.imag >= 0], wn[lam.imag >= 0], ".", ms=3, label=f"racine {k}" if k == 0 else None)
    axs[2].plot(mus, np.log(2) / np.maximum(np.abs(lam.real), 1e-12), ".", ms=3)
axs[1].set_xlabel(r"$\mu$"); axs[1].set_ylabel(r"$\omega_n$ [rad/s]"); axs[1].grid(alpha=.3)
axs[2].set_yscale("log"); axs[2].set_xlabel(r"$\mu$"); axs[2].set_ylabel(r"$T_{1/2}$ [s]"); axs[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig("P2Q5.png", dpi=200); plt.show()