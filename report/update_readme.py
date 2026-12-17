"""Insert the results summary (from results/) into README.md between the RESULTS markers."""
import re

from common import Results, SETS, ROOT, NAMES

R = Results()
order = ["GIN-PPO", "MLP-PPO", "GIN-BC", "GIN-PPO-noME", "GIN-PPO-v1", "MWKR", "MOR", "FIFO", "SPT", "CP-SAT"]
head = "| Method | " + " | ".join(SETS) + " |\n|---|" + "---|" * len(SETS) + "\n"
rows = "".join(f"| {NAMES.get(m, m)} | " + " | ".join(R.gap(s, m) for s in SETS) + " |\n" for m in order)
ta = R.cpsat["Taillard 15x15"]
block = (
    "<!-- RESULTS -->\n## Results\n\n"
    "Optimality gap (%) to the CP-SAT reference (proven optimal on 6×6/10×10, best found in 20 s on 15×15/20×15) or to "
    "the known optimum (Taillard); learned methods: mean ± std over 5 seeds; all policies trained on 6×6 only.\n\n"
    + head + rows +
    "\nFull tables, statistical tests, robustness and run times: `results/` and the executed notebook. "
    "Figures: `figures/`.\n\n"
    "![Gap by test set](figures/fig_gap_by_size.png)\n\n"
    "![Gantt charts](figures/fig_gantt.png)\n<!-- /RESULTS -->"
)
p = ROOT / "README.md"
s = p.read_text()
s = re.sub(r"<!-- RESULTS -->.*?(<!-- /RESULTS -->|$)", lambda m: block, s, count=1, flags=re.S) \
    if "<!-- /RESULTS -->" in s else s.replace("<!-- RESULTS -->", block)
p.write_text(s)
print("README updated")
