#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit-App: Visualisiert Genome aus .fna und markiert Protein-Hits aus .faa
- Ein Organismus = ein Unterordner in ./data
- .fna: FASTA (mehrere Einträge; Chromosomen/Plasmide)
- .faa: Proteine; Header: '>ACC Beschreibung [Organismus]'
- nutzt find_proteins.py (clean_dna, six_frame_translations, search_protein, aa_hits_to_nt_coords)

Start:  streamlit run app.py
"""

from __future__ import annotations
import os
import re
from pathlib import Path
from functools import lru_cache
from typing import Dict, List, Tuple, Iterable, Optional
import io

import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# --- Import deiner vorhandenen Logik
try:
    from find_proteins import (
        clean_dna,
        six_frame_translations,
        search_protein,
        aa_hits_to_nt_coords,
    )
except Exception as e:
    st.error("Konnte find_proteins nicht importieren. Lege app.py neben find_proteins.py "
             "oder passe PYTHONPATH an.\n\nFehler: " + str(e))
    st.stop()


# -------------------------------
# FASTA-Parser
# -------------------------------
def parse_fasta(path: Path) -> Iterable[Tuple[str, str]]:
    """
    Generischer FASTA-Parser: liefert (header, seq) für jede Sequenz.
    Entfernt Leerzeichen, behält Zeilenumbrüche NICHT bei – Sequenz wird zusammengefügt.
    """
    header = None
    chunks: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line.strip())
        if header is not None:
            yield header, "".join(chunks)


def parse_faa_name_from_header(header: str) -> str:
    """
    Extrahiert den Protein-Namen aus einem .faa-Header.
    Beispiel:
        '>XPX20218.1 trehalose-phosphatase [Escherichia coli]'
        -> 'trehalose-phosphatase'
    Heuristik: alles nach dem ersten Leerzeichen bis zu ' ['
    """
    # Entferne evtl. führendes '>'
    h = header.lstrip(">").strip()
    # Split nach erstem Leerzeichen (Accession) -> Rest
    parts = h.split(" ", 1)
    if len(parts) == 1:
        core = parts[0]
    else:
        core = parts[1]
    # Bis zum ersten ' [' (Organismus in eckigen Klammern)
    name = core.split(" [", 1)[0].strip()
    # Falls leer, fallback auf kompletten core
    return name if name else core


def header_kind(header: str) -> str:
    """
    Klassifiziert eine .fna-Sequenz heuristisch als 'chromosome'/'plasmid'/'contig'.
    """
    h = header.lower()
    if "plasmid" in h:
        return "plasmid"
    if "chromosome" in h or "complete genome" in h:
        return "chromosome"
    return "contig"


# -------------------------------
# Datenstrukturen
# -------------------------------
class Contig:
    def __init__(self, header: str, seq: str):
        self.header = header
        self.id = header.split()[0]  # z.B. CP024138.1
        self.kind = header_kind(header)  # 'chromosome'/'plasmid'/'contig'
        self.seq_raw = seq
        self.seq = clean_dna(seq)
        self.length = len(self.seq)

    @lru_cache(maxsize=1)
    def translations(self) -> Dict[str, str]:
        return six_frame_translations(self.seq)


class Organism:
    def __init__(self, name: str):
        self.name = name
        self.contigs: List[Contig] = []
        # Proteine: name -> aminosäure-sequenz
        self.proteins: Dict[str, str] = {}

    @property
    def genome_len(self) -> int:
        return sum(c.length for c in self.contigs)

    @property
    def n_chromosomes(self) -> int:
        return sum(1 for c in self.contigs if c.kind == "chromosome")

    @property
    def n_plasmids(self) -> int:
        return sum(1 for c in self.contigs if c.kind == "plasmid")

    @property
    def n_contigs(self) -> int:
        return len(self.contigs)


# -------------------------------
# Laden der Daten
# -------------------------------
def load_organisms(data_root: Path) -> List[Organism]:
    orgs: List[Organism] = []
    for sub in sorted([p for p in data_root.iterdir() if p.is_dir()]):
        org = Organism(sub.name)
        # .fna (Genome)
        for fna in sorted(sub.glob("*.fna")):
            for header, seq in parse_fasta(fna):
                if not seq:
                    continue
                org.contigs.append(Contig(header, seq))
        # .faa (Proteine)
        for faa in sorted(sub.glob("*.faa")):
            for header, aa in parse_fasta(faa):
                name = parse_faa_name_from_header(header)
                # AA-Sequenz bereinigen
                aa_seq = re.sub(r"[^A-Z*]", "", aa.upper())
                if name and aa_seq:
                    # Falls gleicher Name mehrfach vorkommt: erster gewinnt (einfach halten)
                    org.proteins.setdefault(name, aa_seq)
        if org.contigs:
            orgs.append(org)
    return orgs


# -------------------------------
# Suche: Protein -> Genome-Hits
# -------------------------------
def find_protein_hits_in_contig(aa_seq: str, contig: Contig) -> List[Tuple[str, int, int]]:
    """
    Sucht aa_seq exakt in allen 6 Frames des Contigs.
    Rückgabe: Liste (frame_label, start_nt, end_nt) in +Strang-Koordinaten (inklusiv).
    """
    translations = contig.translations()
    hits = search_protein(aa_seq, translations)
    if not hits:
        return []
    coords = aa_hits_to_nt_coords(hits, contig.length, len(aa_seq))
    return coords


# -------------------------------
# Visualisierung
# -------------------------------
def plot_organism(
    org: Organism,
    protein_color_map: Dict[str, str],
    selected_proteins: List[str],
    global_xmax: Optional[int] = None,
) -> plt.Figure:
    """
    Zeichnet pro Organismus horizontale Balken (ein Balken je Contig) und markiert Treffer.
    """
    # Sortiere: erst Chromosomen, dann Plasmide, dann Rest; innerhalb nach Länge absteigend
    contigs = sorted(
        org.contigs,
        key=lambda c: ({"chromosome": 0, "plasmid": 1}.get(c.kind, 2), -c.length),
    )
    if not contigs:
        fig, ax = plt.subplots(figsize=(8, 1))
        ax.text(0.5, 0.5, "Keine Contigs gefunden", ha="center", va="center")
        ax.axis("off")
        return fig

    # Skalierung
    xmax = global_xmax if global_xmax is not None else max(c.length for c in contigs)
    # Größe dynamisch nach Anzahl Contigs
    h = max(2.0, 0.4 * len(contigs))  # minimal 2 inch hoch
    fig, ax = plt.subplots(figsize=(12, h))

    y_step = 1.0
    y = 0.5

    # Hintergrund-Balken + Labels
    for idx, c in enumerate(contigs, start=1):
        # Grundbalken
        ax.add_patch(Rectangle((0, y - 0.25), c.length, 0.5, edgecolor="black", facecolor="white"))
        # Contig-Label links
        ax.text(-xmax * 0.01, y, f"{c.id} ({c.kind})", ha="right", va="center", fontsize=9)
        # Länge am Ende
        ax.text(min(c.length, xmax) + xmax * 0.01, y, f"{c.length:,} bp", ha="left", va="center", fontsize=9)
        y += y_step

    # Treffer einzeichnen
    y = 0.5
    for c in contigs:
        # Pro Protein (falls vorhanden) Treffer ermitteln und malen
        for pname in selected_proteins:
            aa_seq = org.proteins.get(pname)
            if not aa_seq:
                continue
            hits = find_protein_hits_in_contig(aa_seq, c)
            if not hits:
                continue
            color = protein_color_map[pname]
            for frame, s, e in hits:
                # kleiner vertikaler Offset je nach Frame, damit Überlappungen sichtbar werden
                lane = {"+0": -0.15, "+1": -0.05, "+2": 0.05, "-0": 0.15, "-1": 0.25, "-2": 0.35}.get(frame, 0.0)
                x = max(0, s)
                width = max(0, e - s + 1)
                ax.add_patch(Rectangle((x, y + lane - 0.03), width, 0.06, color=color, alpha=0.9))
        y += y_step

    # Achsen & Formatierung
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, y)
    ax.set_xlabel("Position (bp)")
    ax.set_yticks([])
    ax.grid(axis="x", linestyle=":", linewidth=0.5)

    # Legendeneinträge (nur ausgewählte Proteine)
    legend_handles = [
        Rectangle((0, 0), 1, 0.2, color=protein_color_map[p], label=p) for p in selected_proteins
    ]
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper right", title="Proteine")

    fig.tight_layout()
    return fig


# -------------------------------
# Streamlit App
# -------------------------------
st.set_page_config(page_title="Protein-Finder & Genom-Viewer", layout="wide")

st.title("🧬 Protein-Finder & Genom-Viewer")
st.write("Liest **.fna** & **.faa** je Organismus aus `./data/<Organismus>/` und markiert ausgewählte Proteine auf den Genomen.")

# Seitenleiste: Einstellungen
data_root = Path("data")
data_root = Path(st.sidebar.text_input("Datenordner", str(data_root)))
scale_mode = st.sidebar.radio("Skalierung der X-Achse", ["Pro Organismus", "Global"], index=0)

# Daten laden
if not data_root.exists():
    st.error(f"Ordner nicht gefunden: {data_root.resolve()}")
    st.stop()

with st.spinner("Lade Organismen…"):
    organisms = load_organisms(data_root)

if not organisms:
    st.warning("Keine Organismen gefunden. Lege Unterordner mit .fna / .faa in `data/` an.")
    st.stop()

# Alle Protein-Namen einsammeln (vereinigt über Organismen)
all_protein_names = set()
for org in organisms:
    all_protein_names.update(org.proteins.keys())

sorted_names = sorted(all_protein_names, key=str.lower)

# Seitenleiste: Protein-Auswahl
st.sidebar.markdown("### Protein-Auswahl")
selected = st.sidebar.multiselect(
    "Proteine (alphabetisch):",
    options=sorted_names,
    help="Wähle ein oder mehrere Proteine; Treffer werden farbig auf jedem Organismus markiert.",
)

# Farb-Map (stabil über Sitzung)
default_palette = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf"
]
def build_color_map(names: List[str]) -> Dict[str, str]:
    cmap = {}
    for i, n in enumerate(names):
        cmap[n] = default_palette[i % len(default_palette)]
    return cmap

protein_color_map = build_color_map(selected)

# Globales xmax?
global_xmax = None
if scale_mode == "Global":
    global_xmax = max((c.length for org in organisms for c in org.contigs), default=None)

# Organismus-Abschnitte
for org in organisms:
    st.markdown("---")
    st.subheader(f"Organismus: {org.name}")

    # Kennzahlen
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Genome-Länge (bp)", f"{org.genome_len:,}")
    c2.metric("Chromosomen", str(org.n_chromosomes))
    c3.metric("Plasmide", str(org.n_plasmids))
    c4.metric("Contigs (gesamt)", str(org.n_contigs))

    # Welche der ausgewählten Proteine sind in diesem Organismus verfügbar?
    available_here = [p for p in selected if p in org.proteins]
    missing_here = [p for p in selected if p not in org.proteins]

    col_plot, col_info = st.columns([3, 2], gap="large")

    with col_plot:
        fig = plot_organism(org, protein_color_map, available_here, global_xmax=global_xmax)
        st.pyplot(fig, clear_figure=True)

        # Download der Grafik
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
        st.download_button(
            label="📥 Grafik als PNG herunterladen",
            data=buf.getvalue(),
            file_name=f"{org.name}_proteins.png",
            mime="image/png",
        )

    with col_info:
        st.markdown("**Proteine in diesem Organismus**")
        if available_here:
            st.success("Gefunden: " + ", ".join(available_here))
        else:
            st.info("Von der Auswahl ist in diesem Organismus keins vorhanden.")

        if missing_here:
            st.caption("Nicht vorhanden (kein gleichnamiger Eintrag in *.faa): " + ", ".join(missing_here))

        with st.expander("Alle Protein-Namen (alphabetisch)"):
            st.write(", ".join(sorted(org.proteins.keys(), key=str.lower)))

        with st.expander("Trefferliste (Koordinaten)"):
            rows = []
            for pname in available_here:
                aa_seq = org.proteins[pname]
                color = protein_color_map[pname]
                for c in org.contigs:
                    hits = find_protein_hits_in_contig(aa_seq, c)
                    for frame, s, e in hits:
                        rows.append({
                            "protein": pname,
                            "color": color,
                            "contig_id": c.id,
                            "type": c.kind,
                            "frame": frame,
                            "start_nt": s,
                            "end_nt": e,
                            "length_nt": e - s + 1,
                            "length_aa": len(aa_seq),
                        })
            if rows:
                st.dataframe(rows, use_container_width=True)
            else:
                st.write("Keine Treffer gefunden (Hinweis: bei Eukaryoten greift Intron-Exon-Struktur; "
                         "hier wird eine exakte Suche in 6 Frames ohne Splicing angenommen).")

# Hinweise/Erweiterungen
st.markdown("---")
st.markdown(
    """
**Hinweise & mögliche Erweiterungen**  
- Aktuell wird eine **exakte** Übereinstimmung (ohne Mismatches) gesucht – ideal für Bakterien/Plasmide.  
  Für eukaryotische Gene (mit **Introns**) wäre eine Splice-Aware Methode notwendig (z. B. GFF/GBK-Annotationen lesen oder Alignments/BLAST).  
- Optional: **globale Normalisierung** der X-Achse (aktivierbar oben links) zum direkten Größenvergleich.  
- Erweiterbar um:  
  - **Approximate Matches** (Levenshtein/Smith-Waterman),  
  - Einlesen von **.gff/.gbk** zur Feature-Annotation,  
  - Export der Treffer als **BED/GFF**,  
  - Farbschemata/Tooltips für Frames und Stränge.  
"""
)