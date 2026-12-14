"""Build pm08_kaggle.ipynb (Kaggle CPU session, no GPU) from ../code/pm08.py. Run: python make_notebook.py"""
import os, nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
script = open(os.path.join(HERE, "..", "code", "pm08.py"), encoding="utf-8").read()
nb = nbf.v4.new_notebook(); C = nb.cells
C.append(nbf.v4.new_markdown_cell("""# PM-08: do model rankings and SHAP explanations found on synthetic AI4I 2020 transfer to real PdM data?

Pre-registered design: `PREREGISTRATION.md` (fixed 11 Dec 2026), changes in `DEVIATIONS.md`.
**Settings:** Accelerator **None (CPU)**, which uses no GPU quota. Internet **On**. No dataset inputs are needed: the three datasets are downloaded from the UCI repository (CC BY 4.0) and checked against SHA-256.

Run all cells (Save Version → Save & Run All). If the session stops before all jobs are done, add **this notebook's own output** as an input and run again. Finished jobs are copied over and skipped."""))
C.append(nbf.v4.new_code_cell("""!pip install -q "shap>=0.46" lightgbm scikit-posthocs tabulate
import os, sys, time, json, glob, shutil, hashlib, subprocess
os.environ["PM08_T0"] = str(time.time())            # the 11 h time guard counts from here
os.environ["PM08_HOURS"] = "11"
os.environ["PM08_ROOT"] = "/kaggle/working/pm08_work"
import shap, lightgbm, sklearn, numpy, pandas
print("shap", shap.__version__, "| lightgbm", lightgbm.__version__, "| sklearn", sklearn.__version__, "| numpy", numpy.__version__,
      "| pandas", pandas.__version__, "| CPUs", os.cpu_count())"""))
C.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/pm08.py\n" + script))
C.append(nbf.v4.new_code_cell("""# Download the three UCI datasets (about 300 MB) and check SHA-256
RAW = "/kaggle/working/pm08_work/raw"; os.makedirs(RAW, exist_ok=True)
FILES = {   # name: (UCI url, expected SHA-256 of the zip, recorded 11 Dec 2026)
    "ai4i2020.zip": ("https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip",
                     "f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252"),
    "hydraulic.zip": ("https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip",
                      "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"),
    "metropt3.zip": ("https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip",
                     "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a"),
}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
for name, (url, want) in FILES.items():
    p = os.path.join(RAW, name)
    for attempt in range(3):
        if os.path.exists(p) and sha(p) == want: break
        t = time.time()
        subprocess.run(["curl", "-sSL", "--retry", "5", "-o", p, url], check=False)
        print(f"{name}: {os.path.getsize(p)/1e6:.1f} MB in {time.time()-t:.0f}s")
    got = sha(p)
    print(name, "SHA-256 OK" if got == want else f"SHA-256 MISMATCH: {got} (expected {want}) - stop")"""))
C.append(nbf.v4.new_code_cell("""# Resume: copy finished jobs from an attached earlier output of this notebook (if any)
RES = "/kaggle/working/pm08_work/results"
n = 0
for runs_dir in glob.glob("/kaggle/input/**/pm08_work/results/runs", recursive=True):
    src = os.path.dirname(runs_dir)
    for sub in ("runs", "tuning", "phi", "faith_rows"):
        os.makedirs(os.path.join(RES, sub), exist_ok=True)
        for f in glob.glob(os.path.join(src, sub, "*")):
            dst = os.path.join(RES, sub, os.path.basename(f))
            if not os.path.exists(dst): shutil.copy(f, dst); n += sub == "runs"
    for f in ("run_log.txt", "errors.txt"):
        if os.path.exists(os.path.join(src, f)):
            open(os.path.join(RES, f"previous_{f}"), "a").write(open(os.path.join(src, f)).read())
print("copied", n, "finished jobs from earlier outputs")"""))
C.append(nbf.v4.new_code_cell("""SCRIPT = "/kaggle/working/pm08.py"
subprocess.run([sys.executable, SCRIPT, "--prepare"], check=True)     # about 1-3 min
man = json.load(open(RES + "/data_manifest.json"))
for k in ("ai4i_info", "hydraulic_info", "metropt_info"): print(k, json.dumps(man[k]))
for k, v in man["tasks"].items(): print(k, v)"""))
C.append(nbf.v4.new_markdown_cell("""Check the printout:
- AI4I: 10,000 rows, 120 tool episodes, positives 339 / 115 / 95 / 98 / 46.
- Hydraulic: 2,205 cycles, 194 setting episodes, positives cooler 732, valve 360, pump 492, accumulator 808.
- MetroPT-3: 1,516,948 raw rows, 25,256 windows, 546 positives, and positives per block {-1: 0, 0: 156, 1: 52, 2: 298, 3: 40}.

If anything differs, do not continue."""))
C.append(nbf.v4.new_code_cell("""# Run all jobs on every CPU core (resumable). Progress is printed every 5 min to run_log.txt and shown at the end.
p = subprocess.Popen([sys.executable, SCRIPT, "--run", "--procs", str(os.cpu_count())],
                     stdout=open(RES + "/stdout_run.txt", "w"), stderr=subprocess.STDOUT)
jobs = json.load(open(RES + "/jobs.json"))
while p.poll() is None:
    time.sleep(300)
    print(time.strftime("%H:%M"), f"jobs done {len(glob.glob(RES + '/runs/*.json'))}/{len(jobs)}", flush=True)
print("".join(open(RES + "/run_log.txt", encoding="utf-8").readlines()[-8:]))
print("jobs done", len(glob.glob(RES + "/runs/*.json")), "of", len(jobs))"""))
C.append(nbf.v4.new_code_cell("""subprocess.run([sys.executable, SCRIPT, "--analyse"], check=True)
from IPython.display import Markdown, display
display(Markdown(open(RES + "/SUMMARY.md", encoding="utf-8").read()))"""))
C.append(nbf.v4.new_code_cell("""shutil.make_archive("/kaggle/working/results_pm08", "zip", RES)
shutil.rmtree("/kaggle/working/pm08_work/raw", ignore_errors=True)    # raw data is not kept in the output
print("Download results_pm08.zip from the Output tab.")"""))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["kaggle"] = {"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False}
out = os.path.join(HERE, "pm08_kaggle.ipynb")
nbf.write(nb, out)
print("wrote", out, "with", len(C), "cells")
