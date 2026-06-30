import os
import subprocess
import sys
import time

env = {
    **os.environ,
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

solvers = ["Clarabel", "SCS", "OSQP", "Gurobi"]
dfl_modes = ["closed-loop", "counterfactual"]
reduced_kkt_options = [True]
warm_start_options = [False, True]
update_options = [False, True]
update_supported_solvers = {"SCS", "OSQP", "QPALM", "PROXQP"}

for solver in solvers:
    for dfl_mode in dfl_modes:
        for reduced_kkt in reduced_kkt_options:
            for warm_start in warm_start_options:
                for update in update_options:
                    if update and solver.upper() not in update_supported_solvers:
                        continue

                    cmd = [
                        "taskset", "-c", "0-31",
                        sys.executable, "run_dfl.py",
                        "--layer-type", "diffapqp",
                        "--dfl-mode", dfl_mode,
                        "--solver", solver,
                    ]

                    if reduced_kkt:
                        cmd.append("--reduced-kkt")
                    if warm_start:
                        cmd.append("--warm-start")
                    if update:
                        cmd.append("--update")

                    print("Running:", " ".join(cmd))
                    subprocess.run(cmd, env=env, check=True)
                    time.sleep(30)
