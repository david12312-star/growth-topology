import os, sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, eigsh, LinearOperator
from scipy import ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import P
def q4():
    nu = P["nu"]; D = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
    xi = np.array([-1, 1, 1, -1]); eta = np.array([-1, -1, 1, 1]); K = np.zeros((8, 8)); g = 1 / np.sqrt(3)
    Hg = [np.zeros((4, 4)) for _ in range(3)]
    for a in (-g, g):
        for b in (-g, g):
            dx = xi * (1 + eta * b) / 2; dy = eta * (1 + xi * a) / 2; B = np.zeros((3, 8))
            B[0, 0::2] = dx; B[1, 1::2] = dy; B[2, 0::2] = dy; B[2, 1::2] = dx; K += B.T @ D @ B / 4
            w = P["t"] / 4; Hg[0] += w * np.outer(dx, dx); Hg[1] += w * np.outer(dy, dy); Hg[2] += w * (np.outer(dx, dy) + np.outer(dy, dx))
    GEO = []
    for h in Hg:
        Gm = np.zeros((8, 8)); Gm[0::2, 0::2] = h; Gm[1::2, 1::2] = h; GEO.append(Gm)
    B0 = np.zeros((3, 8)); B0[0, 0::2] = xi / 2; B0[1, 1::2] = eta / 2; B0[2, 0::2] = eta / 2; B0[2, 1::2] = xi / 2
    return K, B0, D, GEO
KE, B0, DM, GEO = q4()
def setup():
    global nx, ny, nel, ndof, ex, ey, EDOF, IK, JK, FREE, LOADS, PROT
    nx, ny = 180, 60; nel = nx * ny; ndof = 2 * (nx + 1) * (ny + 1)
    ex, ey = [a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")]
    n1 = (ny + 1) * ex + ey; n2 = (ny + 1) * (ex + 1) + ey
    EDOF = np.stack([2*n1+2, 2*n1+3, 2*n2+2, 2*n2+3, 2*n2, 2*n2+1, 2*n1, 2*n1+1], 1)
    IK = np.kron(EDOF, np.ones((8, 1), int)).ravel(); JK = np.kron(EDOF, np.ones((1, 8), int)).ravel()
    node = lambda ix, iy: (ny + 1) * ix + iy
    fixed = np.arange(2 * (ny + 1))
    FREE = np.setdiff1d(np.arange(ndof), fixed); LOADS = []
    R = node(nx, np.arange(ny + 1))
    for Fx, Fy in [(-2100.0, 0.0), (0.0, -300.0), (-1500.0, 250.0)]:
        f = np.zeros(ndof); f[2 * R] = Fx / len(R); f[2 * R + 1] = Fy / len(R); LOADS.append(f)
    PROT = (ex < 4) | (ex >= nx - 4)
G = lambda v: v.reshape(nx, ny)
V = lambda g: g.reshape(-1)
def assemble(E): return sp.coo_matrix(((KE.ravel()[:, None] * E * P["t"]).ravel(order="F"), (IK, JK)), shape=(ndof, ndof)).tocsc()
def solve(E, F):
    lu = splu(assemble(E)[FREE][:, FREE].tocsc()); U = []
    for f in F:
        u = np.zeros(ndof); u[FREE] = lu.solve(f[FREE]); U.append(u)
    return U
def stress(E, u): return E[:, None] * ((u[EDOF] @ B0.T) @ DM.T)
def gauss(x, L): return V(ndimage.gaussian_filter(G(x).astype(float), L, mode="constant"))
def nb4(mask): return V(ndimage.convolve(G(mask).astype(int), np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]), mode="constant"))
def modulus(st):
    r = np.where(st["s"] == 2, 1.0, np.where(st["s"] == 1, np.array(P["TT_E"])[st["tt"]], P["E_void"]))
    return P["E0"] * np.where(st["dmg"] > 0, r * P["dmg_E"], r)
def strength(st):
    hard = P["TT_S"][2] + (1 - P["TT_S"][2]) * np.minimum(st["age"] / P["N_mature"], 1)
    return np.where(st["s"] == 1, np.where(st["tt"] == 2, hard, np.array(P["TT_S"])[st["tt"]]), 1.0)
def compliance(s):
    E = P["E0"] * np.where(s > 0, 1.0, P["E_void"]); return sum(float(f @ u) for f, u in zip(LOADS, solve(E, LOADS)))
def buckling(st, F):
    s = st["s"]; E = modulus(st); Kf = assemble(E)[FREE][:, FREE].tocsc(); lu = splu(Kf)
    u = np.zeros(ndof); u[FREE] = lu.solve(F[FREE]); sig = stress(E, u); sig[s == 0] = 0
    ke = sum(GEO[i].ravel()[:, None] * sig[:, i] for i in range(3)).ravel(order="F")
    Kg = sp.coo_matrix((ke, (IK, JK)), shape=(ndof, ndof)).tocsc(); Kg = ((Kg + Kg.T) / 2)[FREE][:, FREE]
    try:
        gam, Vv = eigsh(-Kg, k=1, M=Kf, Minv=LinearOperator(Kf.shape, matvec=lu.solve), which="LA")
    except Exception:
        return np.inf, np.zeros(nel)
    if gam[0] <= 0: return np.inf, np.zeros(nel)
    phi = np.zeros(ndof); phi[FREE] = Vv[:, 0]; en = E * np.einsum("ij,jk,ik->i", phi[EDOF], KE, phi[EDOF]); en[s == 0] = 0
    return 1.0 / gam[0], en / max(en.max(), 1e-30)

def sense(st):
    E = modulus(st); sed = np.zeros(nel); dv = np.zeros((nel, 2)); gam = np.zeros(nel)
    for u in solve(E, LOADS):
        eps = u[EDOF] @ B0.T; sx, sy, txy = (E[:, None] * (eps @ DM.T)).T
        sed += 0.5 * np.einsum("ij,jk,ik->i", u[EDOF], KE, u[EDOF]) * E
        gam = np.maximum(gam, np.hypot(eps[:, 0] - eps[:, 1], eps[:, 2]) * E / P["E0"])
        R = np.hypot((sx - sy) / 2, txy); avg = (sx + sy) / 2
        sgn = np.where(np.abs(avg + R) >= np.abs(avg - R), 1.0, -1.0)
        th2 = np.arctan2(2 * txy, sx - sy); mag = np.maximum(np.abs(avg + R), np.abs(avg - R))
        dv += (sgn * mag)[:, None] * np.stack([np.cos(th2), np.sin(th2)], 1)
    dv[st["s"] == 0] = 0
    st["pdir"] = -0.5 * np.arctan2(gauss(dv[:, 1], 2), gauss(dv[:, 0], 2))
    if st["gref"] is None: st["gref"] = float(np.median(gam[st["s"] == 2]))
    g = gam / st["gref"]; new = st["s"] == 1
    st["tt"][new] = np.where(g[new] < P["g_mid"], 2,
                             np.where(g[new] < P["g_soft"], 1, 0))
    st["tt"][~new] = 2
    if st["day"] % P["buck_every"] == 0:
        lam, en = buckling(st, sum(LOADS) * P["buck_fac"])
        if lam < P["lam_stim"]: st["buck"] = np.maximum(st["buck"], en)
    return sed / len(LOADS)
def disk(x, y, r):
    R = int(np.ceil(r)); out = []
    for i in range(int(round(x)) - R, int(round(x)) + R + 1):
        for j in range(int(round(y)) - R, int(round(y)) + R + 1):
            if 0 <= i < nx and 0 <= j < ny and (i - x)**2 + (j - y)**2 <= r * r + 0.25: out.append(i * ny + j)
    return out

def grow(st, net_grow, net_res, budget):
    s, rng, T = st["s"], st["rng"], st["tips"]; rad = P["width"] / 2; born = np.zeros(nel, bool)
    def paint(x, y):
        nonlocal budget
        for k in disk(x, y, rad):
            if s[k] == 0: s[k] = 1; born[k] = True; budget -= 1
    ng = np.where(s == 0, net_grow, -np.inf); win = 2 * int(P["nuc_gap"]) + 1
    cand = np.where((ng >= V(ndimage.maximum_filter(G(ng), size=win))) & (ng > P["g_on"]))[0]
    for e in cand[np.argsort(-ng[cand])][:P["nuc_per"]]:
        x, y = float(ex[e]), float(ey[e])
        if T and min((t[0] - x)**2 + (t[1] - y)**2 for t in T) < P["nuc_gap"]**2: continue
        a0 = st["pdir"][e]
        for k in range(P["n_branch"]):
            a = a0 + 2 * np.pi * k / P["n_branch"] + np.deg2rad(12) * rng.standard_normal()
            T.append([x, y, np.cos(a), np.sin(a), 0.0])
        paint(x, y)
    keep = []
    for t in T:
        x, y, dx, dy, L = t
        th = st["pdir"][int(round(x)) * ny + int(round(y))]
        axes = [(np.cos(a), np.sin(a)) for a in (th, th + np.pi / 2)]
        ax = max(axes, key=lambda u: abs(dx * u[0] + dy * u[1]))
        sg = np.sign(dx * ax[0] + dy * ax[1]) or 1.0; al = 0.3 * P["align"]
        dx, dy = (1 - al) * dx + al * sg * ax[0], (1 - al) * dy + al * sg * ax[1]
        n = np.hypot(dx, dy)
        dx, dy = dx / n, dy / n
        px, py = int(round(x + dx * (rad + 1))), int(round(y + dy * (rad + 1)))
        if budget <= 0: keep.append(t); continue
        if not (0 <= px < nx and 0 <= py < ny) or L >= P["Lmax"] or net_res[px * ny + py] > P["r_on"]: continue
        hit = s[px * ny + py] > 0 and not born[px * ny + py]
        paint(x + dx, y + dy)
        if not hit: keep.append([x + dx, y + dy, dx, dy, L + 1])
    st["tips"] = keep
    return born

def cycle(st):
    s, H = st["s"], st["H"]
    sr = sense(st) / (0.5 * P["E0"] * P["eps_ref"]**2)
    idle = (sr < P["idle_thr"]) & (st["buck"] < P["buck_thr"])
    st["idle"] = np.where(idle, st["idle"] + 1, 0)
    src_f = np.where(s > 0, np.clip((sr - P["form_thr"]) / P["form_thr"], 0, 1), 0)
    duration = np.minimum(st["idle"] / P["N_idle"], 1)
    src_r = np.where((s > 0) & ~PROT,
                     np.clip(1 - sr / P["idle_thr"], 0, 1) * duration, 0)
    F, R = (2 * gauss(v, P["L_sig"]) for v in (src_f, src_r))
    n_solid = int((s > 0).sum())
    sus = np.clip(st["life"] / P["age_T"], 0, 1)
    res = sus * np.maximum(R, src_r) - F - H
    surf = (s > 0) & ~PROT & (nb4(s == 0) > 0) & ~((s == 1) & (H > 0.15))
    idx = np.where(surf & (res > P["r_on"]))[0]
    idx = idx[np.argsort(-res[idx])][:int(P["max_loss"] * n_solid)]
    inner = (s > 0) & ~PROT & ~surf; nr = sus * R - F - H
    peak = nr >= V(ndimage.maximum_filter(G(nr), size=2 * int(P["L_sig"]) + 1)) - 1e-12
    nuc = np.where(inner & peak & (nr > P["r_nuc"]))[0]
    idx = np.concatenate([idx, nuc[np.argsort(-nr[nuc])][:P["n_nuc"]]]); s[idx] = 0
    born = grow(st, F + H - R, R - F - H, int(P["max_grow"] * n_solid))
    st["tt"][born] = 2
    st["age"] = np.where(s == 1, st["age"] + 1, 0); st["age"][born] = 0
    s[(s == 1) & (st["tt"] == 2) & (st["age"] >= P["N_mature"])] = 2
    st["life"] += 1; st["life"][born] = 0; st["life"][s == 0] = 0
    st["H"] *= np.exp(-1 / P["heal_T"])
    st["buck"] *= P["buck_decay"]
    st["dmg"] = np.maximum(st["dmg"] - 1, 0) * (s > 0)
    st["day"] += 1
    return len(idx), int(born.sum())
def contact(st, x, bottom):
    s = st["s"]; c0 = int(x * nx); cols = []
    for c in range(max(c0 - P["imp_width"], 0), min(c0 + P["imp_width"], nx)):
        col = s[c * ny:(c + 1) * ny] > 0
        if col.any(): cols.append((c, ny - np.argmax(col[::-1]) if bottom else int(np.argmax(col))))
    g = np.zeros(ndof)
    for c, e in cols:
        for n in ((ny + 1) * c + e, (ny + 1) * (c + 1) + e): g[2 * n + 1] += (1.0 if bottom else -1.0) / len(cols) / 2
    return g
def fail_index(st, sig):
    sx, sy, txy = sig.T; R = np.hypot((sx - sy) / 2, txy); s1, s3 = (sx + sy) / 2 + R, (sx + sy) / 2 - R
    ft = P["S_t"] * strength(st); fc = P["S_c"] * strength(st)
    return np.maximum(np.maximum(s1, 0) / ft, (s1 - ft / fc * s3) / ft)
def dynamic_peak(st, g, F):
    s = st["s"]; E = modulus(st); f = FREE; Kf = assemble(E)[f][:, f]
    me = P["rho"] * np.where(s == 2, 1.0, np.where(s == 1, 0.6, 0.05)) * P["t"] / 4; M = np.zeros(ndof)
    for c in range(8): np.add.at(M, EDOF[:, c], me)
    Mf = M[f]; C = P["ray_a"] * sp.diags(Mf) + P["ray_b"] * Kf; dt = P["dt"]; a0, a1 = 4 / dt**2, 2 / dt
    lu = splu((Kf + a0 * sp.diags(Mf) + a1 * C).tocsc()); gf = g[f]
    u = np.zeros(len(f)); v = np.zeros_like(u); acc = np.zeros_like(u); U = np.zeros(ndof); best = np.zeros(nel)
    for n in range(1, int((P["imp_T"] + P["imp_tail"]) / dt) + 1):
        t = n * dt; Ft = F * np.sin(np.pi * t / P["imp_T"]) if t <= P["imp_T"] else 0.0
        un = lu.solve(gf * Ft + Mf * (a0 * u + 4 / dt * v + acc) + C @ (a1 * u + v))
        an = a0 * (un - u) - 4 / dt * v - acc; v = v + dt / 2 * (acc + an); u, acc = un, an; U[f] = u
        best = np.maximum(best, fail_index(st, stress(E, U)))
    return best

def impact(st, x, bottom, F):
    s = st["s"]; g = contact(st, x, bottom)
    if not g.any(): return 0
    broken = np.zeros(nel, bool)
    lam, en = buckling(st, g * F)
    if lam * P["knock"] < 1:
        cand = np.where((s > 0) & ~PROT)[0]; top = cand[np.argsort(-en[cand])[:P["buck_break"]]]
        s[top] = 0; broken[top] = True
    for it in range(P["cascade"]):
        g = contact(st, x, bottom)
        if not g.any(): break
        idx = dynamic_peak(st, g, F)
        idx = V(ndimage.uniform_filter(G(idx), 3)); idx[(s == 0) | PROT] = 0
        over = idx >= 1
        if it > 0:
            damaged = G(broken | (st["dmg"] > 0))
            over &= V(ndimage.binary_dilation(damaged, np.ones((3, 3))))
        brk = over & ((st["dmg"] > 0) | (idx >= P["crack"]))
        mic = over & ~brk & (st["dmg"] == 0)
        if not (brk.any() or mic.any()): break
        s[brk] = 0; broken |= brk; st["dmg"][mic] = P["repair"]
    if broken.any():
        d = V(ndimage.distance_transform_edt(~G(broken)))
        st["H"] = np.maximum(st["H"], np.exp(-0.5 * (d / P["L_heal"])**2))
    return int(broken.sum())
COL = {"void": (0.13, 0.15, 0.20), "mature": (0.93, 0.89, 0.80), "hard": (0.98, 0.62, 0.15), "transition": (0.35, 0.62, 1.0), "soft": (0.40, 0.85, 0.40)}
LEGEND = "Mature: ivory, hard: orange, transition: blue, soft: green, void: dark"
def show(s, tt=None):
    img = np.empty((nel, 3)); img[:] = COL["void"]; img[s == 2] = COL["mature"]
    if tt is not None:
        for k, name in [(2, "hard"), (1, "transition"), (0, "soft")]: img[(s == 1) & (tt == k)] = COL[name]
    else: img[s == 1] = COL["hard"]
    return img.reshape(nx, ny, 3).transpose(1, 0, 2)

def run(days=1500):
    setup(); out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "random_impact")
    os.makedirs(out, exist_ok=True)
    def path(file): return os.path.join(out, file)
    rng = np.random.default_rng(P["seed"])
    st = {key: np.zeros(nel) for key in "idle H dmg age pdir buck".split()}
    st.update(s=np.full(nel, 2), tt=np.full(nel, 2), life=np.full(nel, 10**6),
              gref=None, tips=[], rng=rng, day=0)
    avg, avg_imp = np.zeros((2, nel))
    n_imp, nxt, log = 0, P["imp_start"], []
    for day in range(days + 1):
        nb = 0
        if day == nxt:
            x = rng.uniform(0.05, 0.95); bot = rng.random() < 0.5; F = rng.uniform(*P["imp_F"])
            nb = impact(st, x, bot, F); lo, hi = P["imp_gap"]; nxt += int(rng.integers(lo, hi + 1))
            print(f"Cycle {day} impact {F:.0f} N @x={x:.2f} {'bottom' if bot else 'top'} surface, broken: {nb}", flush=True)
        loss, gro = cycle(st); solid = st["s"] > 0; avg += solid
        if day >= P["imp_start"]: avg_imp += solid; n_imp += 1
        log.append((day, float(solid.mean()), loss, gro, nb))
        if day % P["img_every"] == 0:
            plt.imsave(path(f"it{day:04d}.png"), np.kron(show(st["s"], st["tt"]), np.ones((4, 4, 1))))
            print(f"Cycle {day} solid {log[-1][1]:.3f} loss {loss} growth {gro} tips {len(st['tips'])}", flush=True)
    rho = avg / (days + 1); thr = P["avg_thr"]
    fig, axs = plt.subplots(3, 1, figsize=(9, 3 * 9 * ny / nx + 1.5))
    axs[0].imshow(show(st["s"], st["tt"]), interpolation="nearest"); axs[0].set_title(f"Cycle {days} | {LEGEND}", fontsize=9)
    axs[1].imshow(G(rho).T, cmap="gray_r", vmin=0, vmax=1); axs[1].set_title("Mean occupancy (black = always solid)", fontsize=9)
    axs[2].imshow(G(np.where(rho >= thr, rho, 0)).T, cmap="gray_r", vmin=0, vmax=1); axs[2].set_title(f"Occupancy >= {thr} (fraction: {(rho >= thr).mean():.3f})", fontsize=9)
    for a in axs: a.set_xticks([]); a.set_yticks([])
    def save(fig, file):
        fig.tight_layout(); fig.savefig(path(file), dpi=100); plt.close(fig)
    save(fig, "final_and_mean.png")
    L = np.array(log); fig, ax = plt.subplots(figsize=(9, 3)); ax.plot(L[:, 0], L[:, 1]); ax.set_xlabel("Cycle"); ax.set_ylabel("Solid fraction")
    save(fig, "solid_fraction.png")
    np.save(path("mean.npy"), rho); np.save(path("final.npy"), st["s"])
    if n_imp: np.save(path("impact_mean.npy"), avg_imp / n_imp)
    np.savetxt(path("history.csv"), np.array(log), delimiter=",", header="cycle,solid_fraction,loss,growth,broken", comments="", fmt="%g", encoding="utf-8")
    print(f"Saved to {out}", flush=True)
    return "random_impact"
if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
