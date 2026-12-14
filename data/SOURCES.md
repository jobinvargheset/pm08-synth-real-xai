# Data sources (checked 11 Dec 2026)

**No data is stored in this folder or in the repository.** `code/download_data.py` and the Kaggle notebook download the three zips directly from the UCI Machine Learning Repository and check each against the SHA-256 below. `results/data_manifest.json` records the SHA-256 of every file actually read.

| ID | Dataset | UCI id / DOI | Download URL (used by the notebook) | Licence (UCI page) | File | SHA-256 | Size |
|---|---|---|---|---|---|---|---|
| D12 | AI4I 2020 Predictive Maintenance (matzka2020ai4i), **synthetic** | 601 / 10.24432/C5HS5C | https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip | CC BY 4.0 | `ai4i2020.zip` | `f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252` | 522,170 B |
| | | | | | `ai4i2020.csv` (inside) | `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e` | 522,048 B; 10,000 rows × 14 cols |
| D14 | Condition monitoring of hydraulic systems (helwig2015hydraulic), real lab rig | 447 / 10.24432/C5CW21 | https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip | CC BY 4.0 | `hydraulic.zip` | `24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2` | 76,601,704 B; 20 members (17 sensor files, profile.txt, 2 text files); zip CRC OK |
| D13 | MetroPT-3 (veloso2022metropt; UCI asks users to also cite davari2021metropt), real field data | 791 / 10.24432/C5VW3R | https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip | CC BY 4.0 | `metropt3.zip` | `aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a` | 218,381,995 B; 1,516,948 rows |

Notes:
- **Failure reports for MetroPT-3:** the 4 air-leak intervals from the UCI page (`code/pm08.py::METRO_FAILURES`).
- **Hydraulic labels** come from `profile.txt`: cooler %, valve %, pump leakage, accumulator bar, stable flag. The sensor files are PS1–6 and EPS1 (100 Hz), FS1–2 (10 Hz), and TS1–4, VS1, CE, CP, SE (1 Hz). Each file has 2,205 rows (cycles).
- **AI4I generating rules** (ground truth for H5) are from the UCI dataset page and matzka2020ai4i.
- **Attribution (CC BY 4.0):** cite the dataset papers and the UCI DOIs above. No data is redistributed.
- No Kaggle mirrors are used: UCI is the primary source and is reachable from Kaggle with Internet on.
