import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8))

norm = Normalize(-1, 1)
cmap = plt.cm.RdYlGn  # vermelho (-1) -> verde (+1)

# ---------- Painel 1: geometria (o ANGULO e o que importa) ----------
base = np.deg2rad(18)              # direcao do vetor A
A_len = 1.0
A_tip = (A_len * np.cos(base), A_len * np.sin(base))

# vetores B em varios angulos relativos a A, com TAMANHOS diferentes de proposito
offsets = [0, 45, 90, 135, 180]
B_lens  = [1.28, 0.72, 1.15, 0.86, 1.22]

# eixos pela origem
for v in (-1.5, 1.6):
    ax1.axhline(0, color="0.85", lw=1, zorder=0)
    ax1.axvline(0, color="0.85", lw=1, zorder=0)

# vetores B
for off, blen in zip(offsets, B_lens):
    ang = base + np.deg2rad(off)
    cosval = np.cos(np.deg2rad(off))
    tip = (blen * np.cos(ang), blen * np.sin(ang))
    color = cmap(norm(cosval))
    ax1.annotate("", xy=tip, xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=color, lw=3,
                                 shrinkA=0, shrinkB=0))
    lx, ly = tip[0] * 1.12, tip[1] * 1.12
    ax1.text(lx, ly, f"cos={cosval:+.2f}", color=color, fontweight="bold",
             ha="center", va="center", fontsize=10.5)

# vetor A (referencia) por cima, preto
ax1.annotate("", xy=A_tip, xytext=(0, 0),
             arrowprops=dict(arrowstyle="-|>", color="black", lw=3.5,
                             shrinkA=0, shrinkB=0))
ax1.text(A_tip[0] * 1.18, A_tip[1] * 1.18 - 0.02, "A", fontweight="bold",
         fontsize=14, ha="center", va="center")

# arco do angulo theta entre A e o B de 45 graus
r = 0.5
arc = Arc((0, 0), 2 * r, 2 * r, angle=0,
          theta1=np.rad2deg(base), theta2=np.rad2deg(base) + 45,
          color="0.35", lw=1.8)
ax1.add_patch(arc)
mid = base + np.deg2rad(22.5)
ax1.text(r * 1.5 * np.cos(mid), r * 1.5 * np.sin(mid), r"$\theta$",
         fontsize=15, color="0.2", ha="center", va="center")

ax1.set_xlim(-1.55, 1.7)
ax1.set_ylim(-1.2, 1.65)
ax1.set_aspect("equal")
ax1.set_xticks([]); ax1.set_yticks([])
for s in ax1.spines.values():
    s.set_visible(False)
ax1.set_title("É o ângulo, não o tamanho\n(vetores têm comprimentos diferentes; o cosseno ignora)",
              fontsize=12)

# ---------- Painel 2: a curva cos(theta) ----------
td = np.linspace(0, 180, 500)
c = np.cos(np.deg2rad(td))

ax2.fill_between(td, c, 0, where=(c >= 0), color="green", alpha=0.10)
ax2.fill_between(td, c, 0, where=(c < 0),  color="red",   alpha=0.10)
ax2.plot(td, c, color="#1f3b73", lw=3, zorder=3)
ax2.axhline(0, color="0.6", lw=1, ls="--")

pts = [(0, 1, "mesma direção\nsignificado idêntico", "green"),
       (90, 0, "perpendicular\nsem relação", "#9a8500"),
       (180, -1, "oposto", "red")]
for x, y, label, col in pts:
    ax2.scatter([x], [y], s=70, color=col, zorder=4, edgecolor="white", linewidth=1)
    va = "bottom" if y >= 0 else "top"
    dy = 0.10 if y >= 0 else -0.10
    ax2.annotate(label, (x, y), xytext=(x, y + dy), ha="center", va=va,
                 fontsize=9.5, color=col, fontweight="bold")

ax2.set_xlim(-5, 185)
ax2.set_ylim(-1.45, 1.45)
ax2.set_xticks([0, 45, 90, 135, 180])
ax2.set_xticklabels(["0°", "45°", "90°", "135°", "180°"])
ax2.set_yticks([-1, -0.5, 0, 0.5, 1])
ax2.set_xlabel("ângulo θ entre A e B")
ax2.set_ylabel("similaridade de cosseno")
ax2.set_title("cos(θ): de +1 (igual) a −1 (oposto)", fontsize=12)
ax2.grid(alpha=0.25)

# barra de cor ligando os dois paineis
sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
cb = fig.colorbar(sm, ax=ax1, fraction=0.046, pad=0.04)
cb.set_label("cosseno", fontsize=9)
cb.set_ticks([-1, 0, 1])

fig.suptitle(r"Similaridade de cosseno:   $\cos(\theta)=\frac{A\cdot B}{\|A\|\,\|B\|}$",
             fontsize=16, y=1.02)
fig.text(0.5, -0.04,
         r"Onda · com vetores L2-normalizados ($\|A\|=\|B\|=1$), o denominador some e  cos(θ) = A·B  (só um produto escalar).",
         ha="center", fontsize=10.5, color="0.3")

fig.tight_layout()
out = "/home/user/onda/docs/cosine_similarity.png"
fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
print("salvo em", out)
