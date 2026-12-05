"""Genera el diagrama del pipeline de preprocesamiento y entrenamiento
(Figura de la Sección IV-C del paper), con el mismo estilo de caja/flecha
que gen_arquitectura_agente.py."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"

FIG_W, FIG_H = 8.4, 3.75
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")


def caja(cx, cy, w, h, texto, fill="white", fontsize=8.0, dashed=False, zorder=2):
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=1.0, edgecolor="black", facecolor=fill,
        linestyle="dashed" if dashed else "solid",
        zorder=zorder,
    )
    ax.add_patch(box)
    if texto:
        ax.text(
            cx, cy, texto, ha="center", va="center",
            fontsize=fontsize, linespacing=1.3, zorder=zorder + 1,
        )
    return (cx, cy, w, h)


def flecha_pts(p1, p2, zorder=3):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=11,
        linewidth=1.0, color="black", shrinkA=0, shrinkB=0, zorder=zorder,
    ))


def flecha_h(origen, destino):
    ox, oy, ow, _ = origen
    dx, dy, dw, _ = destino
    flecha_pts((ox + ow / 2 + 0.02, oy), (dx - dw / 2 - 0.02, dy))


# --- Fila superior: pasos globales (sin riesgo de fuga de datos) ---
top_y = 3.18
top_h = 0.78
c1 = caja(1.25, top_y, 2.05, top_h, "Dataset crudo\n(BRFSS 2024)", fontsize=8.4)
c2 = caja(4.20, top_y, 2.15, top_h, "Limpieza y selección\nde columnas", fontsize=8.4)
c3 = caja(7.10, top_y, 2.25, top_h, "División Stratified K-Fold\n(5 pliegues)", fontsize=8.4)

flecha_h(c1, c2)
flecha_h(c2, c3)

# --- Recuadro punteado: pasos repetidos por pliegue ---
cont_x, cont_y, cont_w, cont_h = 0.12, 0.14, 8.16, 1.98
contenedor = FancyBboxPatch(
    (cont_x, cont_y), cont_w, cont_h,
    boxstyle="round,pad=0.02,rounding_size=0.16",
    linewidth=1.0, edgecolor="#333333", facecolor="#F4F4F4",
    linestyle=(0, (4, 3)), zorder=1,
)
ax.add_patch(contenedor)

# Flecha ortogonal desde Stratified K-Fold hacia el recuadro punteado (sin cruzar texto)
mid_y = 2.48
ax.plot([7.10, 7.10, 4.20], [top_y - top_h / 2 - 0.02, mid_y, mid_y],
        color="black", linewidth=1.0, zorder=3)
flecha_pts((4.20, mid_y), (4.20, cont_y + cont_h + 0.04))

ax.text(
    4.20, 1.76,
    "Repetido de forma independiente en cada uno de los 5 pliegues,\n"
    "ajustado solo con los datos de entrenamiento de ese pliegue (sin fuga de datos)",
    ha="center", va="center", fontsize=7.8, linespacing=1.3, color="#222222", zorder=2,
)

# --- Fila inferior: 5 etapas dentro del recuadro punteado ---
bot_y = 0.80
bot_h = 0.96
box_w = 1.38
xs = [0.98, 2.59, 4.20, 5.81, 7.42]
textos = [
    "Imputación\nproporcional",
    "Normalización\n(MinMax Scaling)",
    "SMOTENC\n(sobremuestreo)",
    "Entrenamiento\ndel modelo",
    "Evaluación\n(desempeño y\nequidad por grupo)",
]

cajas_bot = [
    caja(x, bot_y, box_w, bot_h, txt, fill="#E6E6E6", fontsize=7.6, zorder=2)
    for x, txt in zip(xs, textos)
]

for a, b in zip(cajas_bot, cajas_bot[1:]):
    flecha_h(a, b)

out_path = Path(__file__).resolve().parent.parent / "Documentacion" / "pipeline_diagrama.png"
plt.tight_layout()
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Guardado en {out_path}")
