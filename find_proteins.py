#!/usr/bin/env python3
from dataclasses import dataclass
import re
from typing import Dict, List, Tuple

# --- Standard genetic code (DNA; T not U). Stop codons -> '*'
CODON = {
    "TTT":"F","TTC":"F","TTA":"L","TTG":"L",
    "TCT":"S","TCC":"S","TCA":"S","TCG":"S",
    "TAT":"Y","TAC":"Y","TAA":"*","TAG":"*",
    "TGT":"C","TGC":"C","TGA":"*","TGG":"W",
    "CTT":"L","CTC":"L","CTA":"L","CTG":"L",
    "CCT":"P","CCC":"P","CCA":"P","CCG":"P",
    "CAT":"H","CAC":"H","CAA":"Q","CAG":"Q",
    "CGT":"R","CGC":"R","CGA":"R","CGG":"R",
    "ATT":"I","ATC":"I","ATA":"I","ATG":"M",
    "ACT":"T","ACC":"T","ACA":"T","ACG":"T",
    "AAT":"N","AAC":"N","AAA":"K","AAG":"K",
    "AGT":"S","AGC":"S","AGA":"R","AGG":"R",
    "GTT":"V","GTC":"V","GTA":"V","GTG":"V",
    "GCT":"A","GCC":"A","GCA":"A","GCG":"A",
    "GAT":"D","GAC":"D","GAA":"E","GAG":"E",
    "GGT":"G","GGC":"G","GGA":"G","GGG":"G",
}

def clean_dna(s: str) -> str:
    """Uppercase DNA and drop anything not A/C/G/T."""
    return re.sub(r'[^ACGTacgt]', '', s).upper()

def revcomp(s: str) -> str:
    tr = str.maketrans('ACGT', 'TGCA')
    return s.translate(tr)[::-1]

def translate(seq: str, frame: int) -> str:
    """Translate one strand in a given frame (0,1,2). Keeps '*' for stops."""
    aa = []
    for i in range(frame, len(seq) - 2, 3):
        aa.append(CODON.get(seq[i:i+3], 'X'))
    return ''.join(aa)

def six_frame_translations(dna: str) -> Dict[str, str]:
    """Return translations for +0,+1,+2,-0,-1,-2."""
    rc = revcomp(dna)
    return {
        "+0": translate(dna, 0),
        "+1": translate(dna, 1),
        "+2": translate(dna, 2),
        "-0": translate(rc, 0),
        "-1": translate(rc, 1),
        "-2": translate(rc, 2),
    }

@dataclass
class ORF:
    strand: str   # '+' or '-'
    frame: int    # 0,1,2 (relative to that strand)
    start_nt: int # inclusive; 0-based, + strand coordinates
    end_nt: int   # inclusive; 0-based, + strand coordinates
    protein: str  # includes '*' at the end

def _orfs_on_strand(seq: str, strand_label: str) -> List[ORF]:
    """Find ORFs (ATG..Stop) on a provided strand sequence.
       Returns ORFs with coordinates mapped to + strand."""
    orfs: List[ORF] = []
    n = len(seq)
    for frame in range(3):
        i = frame
        while i <= n - 3:
            if seq[i:i+3] == "ATG":
                j = i
                aa = []
                while j <= n - 3:
                    c = seq[j:j+3]
                    aa.append(CODON.get(c, 'X'))
                    if aa[-1] == '*':
                        if strand_label == '+':
                            start_nt = i
                            end_nt = j + 2
                        else:
                            # map rc coords back to + strand
                            plus_end = n - 1 - i
                            plus_start = n - 1 - (j + 2)
                            start_nt, end_nt = plus_start, plus_end
                        orfs.append(ORF(strand_label, frame, start_nt, end_nt, ''.join(aa)))
                        break
                    j += 3
                i = j + 3
            else:
                i += 3
    return orfs

def find_orfs(dna: str) -> List[ORF]:
    """All ORFs on both strands, coordinates reported on + strand."""
    plus = _orfs_on_strand(dna, '+')
    minus = _orfs_on_strand(revcomp(dna), '-')
    return sorted(plus + minus, key=lambda x: (x.start_nt, x.end_nt))

def search_protein(query: str, translations: Dict[str, str]) -> List[Tuple[str, int]]:
    """Find exact matches of protein 'query' inside six-frame translations.
       Returns list of (frame, aa_index)."""
    hits: List[Tuple[str, int]] = []
    for frame, pep in translations.items():
        start = 0
        while True:
            pos = pep.find(query, start)
            if pos == -1:
                break
            hits.append((frame, pos))
            start = pos + 1
    return hits

def aa_hits_to_nt_coords(hits: List[Tuple[str, int]], dna_len: int, aa_len: int) -> List[Tuple[str, int, int]]:
    """Convert (frame, aa_index) to (+ strand) nucleotide coords [start,end] inclusive."""
    out = []
    for frame, aa_idx in hits:
        strand = frame[0]; f = int(frame[1])
        nt_off = f + aa_idx * 3
        nt_len = aa_len * 3
        if strand == '+':
            start_nt = nt_off
            end_nt   = min(dna_len - 1, nt_off + nt_len - 1)
        else:
            # map from reverse-complement back to + strand coordinates
            rc_start = nt_off
            rc_end   = nt_off + nt_len - 1
            plus_end   = dna_len - 1 - rc_start
            plus_start = dna_len - 1 - rc_end
            start_nt, end_nt = plus_start, plus_end
        out.append((frame, start_nt, end_nt))
    return out

# --- Example usage with your inputs
if __name__ == "__main__":
    # read dna_raw from data/GCA_002853715.1/GCA_002853715.1_ASM285371v1_genomic copy.fna and remove linebreaks
    with open("data/GCA_002853715.1/GCA_002853715.1_ASM285371v1_genomic copy.fna") as f:
        dna_raw = f.read().replace("\n", "")
    protein_query = "MDITKILNTNRVILDMQATNKEEAIEELTNLLKKDGAIDCRETFIKDVWQREAEGSTGFENHIAIPHGKSSAVINTTLAIGRTRQDIPWETLDGSSVRCIILFAVRLEDQNTTHIRLLSQVAGALADDDIIEQLLVETSPQKIIDLFSQYAQSDVC"

    dna = clean_dna(dna_raw)
    print(f"Clean DNA length: {len(dna)}")

    # Six-frame translations
    translations = six_frame_translations(dna)

    # Find exact protein matches (if any)
    hits = search_protein(protein_query, translations)
    coords = aa_hits_to_nt_coords(hits, len(dna), len(protein_query))
    if hits:
        print("\nExact protein matches:")
        for (frame, aa_idx), (_, s, e) in zip(hits, coords):
            #print(f"  frame {frame}, aa_index {aa_idx}, nt[{s}:{e+1}] (0-based, inclusive)")
            #print(f"  sequence: {translations[frame][aa_idx:aa_idx+len(protein_query)]}")
            aa_seq = translations[frame][aa_idx:aa_idx+len(protein_query)]
            dna_seq = dna[s:e+1]  # nucleotide substring
            print(f"  frame {frame}, aa_index {aa_idx}, nt[{s}:{e+1}]")
            print(f"  protein sequence: {aa_seq}")
            print(f"  dna sequence:     {dna_seq}")
    else:
        print("\nNo exact matches of the provided protein found in this snippet.")

    # Find ORFs (ATG…stop) on both strands
    orfs = find_orfs(dna)
    print(f"\nFound {len(orfs)} ORFs in the snippet:")
    for o in orfs[:10]:  # show first few
        print(f"  {o.strand}{o.frame}: nt[{o.start_nt}:{o.end_nt+1}]  len(aa)={len(o.protein)}  {o.protein[:30]}{'...' if len(o.protein)>30 else ''}")


