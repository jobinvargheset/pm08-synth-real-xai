"""Unpack the stored run output into <work dir>/results and add the later tables from results/.
Usage: python code/unpack_results.py <work dir>"""
import glob, os, shutil, sys, zipfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = os.path.join(sys.argv[1], "results")
os.makedirs(out, exist_ok=True); zipfile.ZipFile(os.path.join(HERE, "results_pm08.zip")).extractall(out)
for p in glob.glob(os.path.join(HERE, "results", "*")): shutil.copy(p, out)
print("results in", out, "-", len(glob.glob(os.path.join(out, "runs", "*.json"))), "runs")
