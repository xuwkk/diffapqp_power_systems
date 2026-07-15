import os
import subprocess
import sys
import time
from finalert import notify

# env = {
#     **os.environ,
#     "OMP_NUM_THREADS": "1",
#     "MKL_NUM_THREADS": "1",
#     "OPENBLAS_NUM_THREADS": "1",
#     "NUMEXPR_NUM_THREADS": "1",
# }

dfl_modes = ["closed-loop", "counterfactual"]
solvers = ["Clarabel", "SCS"]

notify("Start running all CVXPYLayers experiments...")

for dfl_mode in dfl_modes:
    for solver in solvers:
        cmd = [
            "taskset", "-c", "0-31",
            sys.executable, "run_dfl.py",
            "--layer-type", "cvxpylayers",
            "--dfl-mode", dfl_mode,
            "--solver", solver,
            # "--dfl-epochs", "10",
        ]

        print("Running:", " ".join(cmd))
        # subprocess.run(cmd, env=env, check=True)
        subprocess.run(cmd, check=True)
        notify("CVXPYLayers experiment completed for " + dfl_mode + " and " + solver)
        time.sleep(30)
