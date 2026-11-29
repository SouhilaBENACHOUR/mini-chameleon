#!/usr/bin/env python3
"""Genere les figures du step 4 (LU MPI / MPI+OpenMP) a partir de mesures/*.

Usage (depuis la racine du projet) : python3 scripts/plot_step4.py
Sortie : figures/fig_scal_mpi_1node.png et figures/fig_hybrid_1_2nodes.png
Chaque point est la mediane des iterations trouvees dans le fichier.
"""
import os
import re
import statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GFLOPS = re.compile(r"([0-9.]+e[+-]?[0-9]+) GFlop/s")


def read_sections(path):
    """Fichier de mesures -> {titre de section ('== ...'): [GFlop/s, ...]}."""
    sections, current = {}, None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("=="):
                current = line
                sections[current] = []
            else:
                m = GFLOPS.search(line)
                if m and current is not None:
                    sections[current].append(float(m.group(1)))
    return sections


def med(values):
    return statistics.median(values)


def find(sections, *needles):
    """Premiere section dont le titre contient tous les motifs donnes."""
    for title, values in sections.items():
        if all(n in title for n in needles):
            return med(values)
    raise KeyError("section introuvable : %s" % (needles,))


plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
os.makedirs("figures", exist_ok=True)

# ---- Figure 1 : scalabilite MPI pur sur 1 noeud (n=4000, b=64) ----
scal = read_sections("mesures/mpi_lu_ibcast_scaling.txt")
nps = sorted(int(re.search(r"np=(\d+)", t).group(1)) for t in scal)
gf = []
for p in nps:
    for title, values in scal.items():
        if int(re.search(r"np=(\d+)", title).group(1)) == p:
            gf.append(med(values))

vendor = None
with open("mesures/mpi_lu_fournie_scaling.csv") as f:
    for line in f:
        if line.startswith("vendor"):
            vendor = float(line.strip().split(",")[-1])

fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.plot(nps, [gf[0] * p for p in nps], "--", color="gray", label="ideal")
ax.plot(nps, gf, "o-", color="#1f5fa8", label="MPI LU (Ibcast)")
if vendor:
    ax.axhline(vendor, color="#c0392b", lw=1, ls=":", label="OpenBLAS, 24 threads")
ax.set_xlabel("MPI processes (1 node, 1D grid)")
ax.set_ylabel("GFlop/s")
ax.set_xticks(nps)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("figures/fig_scal_mpi_1node.png", dpi=300)

# ---- Figure 2 : MPI pur vs hybride 4x6, n=8000, 1 et 2 noeuds ----
one = read_sections("mesures/mpi_omp_1noeud_n8000.txt")
two = read_sections("mesures/mpi_omp_2noeuds.txt")
pure = [find(one, "24x1"), find(two, "24 proc/noeud x 1 ")]
hyb = [find(one, "4x6"), find(two, "4 proc/noeud x 6 ")]
openblas = find(one, "vendor")

fig, ax = plt.subplots(figsize=(3.5, 2.5))
x, w = [0, 1], 0.35
b1 = ax.bar([i - w / 2 for i in x], pure, w, color="#8a8a8a", label="pure MPI (24 x 1 per node)")
b2 = ax.bar([i + w / 2 for i in x], hyb, w, color="#1f5fa8", label="hybrid (4 x 6 per node)")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 6, "%.0f" % b.get_height(), ha="center", fontsize=7)
ax.hlines(openblas, -0.5, 0.5, color="#c0392b", ls=":", lw=1, label="OpenBLAS, 1 node")
ax.set_xticks(x)
ax.set_xticklabels(["1 node (24 cores)", "2 nodes (48 cores)"])
ax.set_ylabel("GFlop/s (n = 8000)")
ax.set_ylim(0, 640)
ax.legend(frameon=False, fontsize=6.5, loc="upper left")
fig.tight_layout()
fig.savefig("figures/fig_hybrid_1_2nodes.png", dpi=300)
print("OK : figures/ ecrit")
