"""Genera el diagrama de arquitectura del agente (Figura de la Sección X del
paper): persona usuaria, interfaz, agente orquestador y sus dos herramientas,
con el mismo estilo de caja/flecha que pipeline_diagrama.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"

FIG_W, FIG_H = 6.6, 5.2
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")


def caja(cx, cy, w, h, texto, fill="white", fontsize=8.3, dashed=False):
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.0, edgecolor="black", facecolor=fill,
        linestyle="dashed" if dashed else "solid",
    )
    ax.add_patch(box)
    ax.text(cx, cy, texto, ha="center", va="center", fontsize=fontsize, linespacing=1.35)
    return (cx, cy, w, h)


def flecha(origen, destino, desde="abajo", hacia="arriba"):
    ox, oy, ow, oh = origen
    dx, dy, dw, dh = destino
    puntos = {"abajo": (ox, oy - oh / 2), "arriba": (ox, oy + oh / 2),
              "izquierda": (ox - ow / 2, oy), "derecha": (ox + ow / 2, oy)}
    puntos_d = {"abajo": (dx, dy - dh / 2), "arriba": (dx, dy + dh / 2),
                "izquierda": (dx - dw / 2, dy), "derecha": (dx + dw / 2, dy)}
    ax.add_patch(FancyArrowPatch(
        puntos[desde], puntos_d[hacia], arrowstyle="-|>", mutation_scale=11,
        linewidth=1.0, color="black", shrinkA=0, shrinkB=0,
    ))


# --- Cajas, de arriba hacia abajo ---
usuario = caja(FIG_W / 2, 4.85, 2.4, 0.5, "Persona usuaria")

interfaz = caja(
    FIG_W / 2, 3.95, 4.3, 0.75,
    "Interfaz (Streamlit)\nAsistente conversacional · Evaluación directa · Equidad entre modelos",
    fontsize=7.6,
)

agente = caja(
    FIG_W / 2, 3.0, 4.6, 0.75,
    "Agente orquestador (Gemini, tool calling)\ndecide qué herramienta invocar y redacta la respuesta",
    fontsize=7.8,
)

pred = caja(FIG_W / 2 - 1.75, 1.85, 2.9, 0.85,
            "Herramienta de\npredicción en vivo\n(XGBoost + SHAP)", fontsize=8.0)
equi = caja(FIG_W / 2 + 1.75, 1.85, 2.9, 0.85,
            "Herramienta de\nconsulta de equidad\n(4 modelos, por grupo)", fontsize=8.0)

modelo = caja(FIG_W / 2 - 1.75, 0.65, 2.9, 0.65, "Modelo XGBoost entrenado\n(artefactos joblib)",
              fill="#EDEDED", fontsize=7.6)
csvs = caja(FIG_W / 2 + 1.75, 0.65, 2.9, 0.65, "Métricas por pliegue\n(resultados de la Sección VI)",
            fill="#EDEDED", fontsize=7.6)

flecha(usuario, interfaz, "abajo", "arriba")
flecha(interfaz, agente, "abajo", "arriba")
flecha(agente, pred, "abajo", "arriba")
flecha(agente, equi, "abajo", "arriba")
flecha(pred, modelo, "abajo", "arriba")
flecha(equi, csvs, "abajo", "arriba")

plt.tight_layout()
plt.savefig("../Documentacion/arquitectura_agente.png", dpi=300, bbox_inches="tight")
print("ok")
