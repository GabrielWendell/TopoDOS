import re
from pathlib import Path
import csv

RAW_DIR = Path("../../data/raw")
META_FILE = Path("../../data/processed/metadata_dos.csv")

header = [
 "system_id", "fibo_index", "raw_file", "smearing_param", "broadening_eV",
 "energy_points", "Emin_eV", "Emax_eV", "Nbands", "Nspin", "Nk",
 "E_Fermi_original_eV", "notes",
]
rows = []

for path in sorted(RAW_DIR.glob("Fibo_seq_*.dat")):
    meta = {
    "system_id": path.stem, # e.g. "Fibo_seq_2"
    "fibo_index": int(re.search(r"Fibo_seq_(\d+)", path.stem).group(1)),
    "raw_file": str(path),
    "notes": "",
    }
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line.startswith("#"):
                break
            if "Using smearing parameter" in line:
                meta["smearing_param"] = float(line.split()[-1])
            elif "Using" in line and "points in the energy range" in line:
                meta["energy_points"] = int(line.split()[2])
            elif line.startswith("# Emin, Emax"):
                parts = line.split()
                meta["Emin_eV"] = float(parts[-2])
                meta["Emax_eV"] = float(parts[-1])
            elif line.startswith("# Nbands, Nspin, Nk"):
                parts = line.replace("=", " ").split()
                meta["Nbands"] = int(parts[-3])
                meta["Nspin"] = int(parts[-2])
                meta["Nk"] = int(parts[-1])
            elif line.startswith("# E_F"):
                # Pattern: "# E_F = -4.5194 eV --> (shifted to ZERO)"
                parts = line.replace("=", " ").split()
                # The value is the second-to-last numeric token before "eV"
                for token in parts:
                    try:
                        val = float(token)
                        meta["E_Fermi_original_eV"] = val
                        break
                    except ValueError:
                        continue
    rows.append(meta)

# Write CSV
META_FILE.parent.mkdir(parents=True, exist_ok=True)
with META_FILE.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=header)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)