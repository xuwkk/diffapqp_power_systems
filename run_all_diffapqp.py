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

group = {
    "group_0": {
        "solvers": ["SCS", "OSQP", "QPALM"],
        "dfl_modes": ["closed-loop"],
        "reduced_kkt_options": [True],
        "warm_start_options": [False, True],
        "update_options": [False, True],
    },
    "group_1": {
        "solvers": ["Clarabel", "Gurobi"],
        "dfl_modes": ["closed-loop"],
        "reduced_kkt_options": [True],
        "warm_start_options": [False, True],
        "update_options": [False], # does not support update
    },
    "group_2": {
        "solvers": ["SCS", "OSQP", "QPALM"],
        "dfl_modes": ["counterfactual"],
        "reduced_kkt_options": [False], # reduced_kkt is not supported for counterfactual mode
        "warm_start_options": [False, True],
        "update_options": [False, True],
    },
    "group_3": {
        "solvers": ["Clarabel", "Gurobi"],
        "dfl_modes": ["counterfactual"],
        "reduced_kkt_options": [False], # reduced_kkt is not supported for counterfactual mode
        "warm_start_options": [False, True],
        "update_options": [False], # does not support update
    },
    "group_4": {
        "solvers": ["Clarabel"],
        "dfl_modes": ["closed-loop"],
        "reduced_kkt_options": [False],
        "warm_start_options": [True],
        "update_options": [False],
    },
    "group_5": {
        "solvers": ["SCS"],
        "dfl_modes": ["closed-loop"],
        "reduced_kkt_options": [False],
        "warm_start_options": [True],
        "update_options": [True],
    }
}

notify("Start running all DiffAPQP experiments...")

for group_name, group_config in group.items():
    
    solvers = group_config["solvers"]
    dfl_modes = group_config["dfl_modes"]
    reduced_kkt_options = group_config["reduced_kkt_options"]
    warm_start_options = group_config["warm_start_options"]
    update_options = group_config["update_options"]

    for solver in solvers:
        for dfl_mode in dfl_modes:
            for reduced_kkt in reduced_kkt_options:
                for warm_start in warm_start_options:
                    for update in update_options:
                        
                        notify(f"Running DiffAPQP experiments for group: {group_name} with solver: {solver} + dfl mode: {dfl_mode} + reduced_kkt: {reduced_kkt} + warm_start: {warm_start} + update: {update}")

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
                        # subprocess.run(cmd, env=env, check=True)
                        subprocess.run(cmd, check=True)
                        time.sleep(10)
                
    notify(f"DiffAPQP experiments completed for group: {group_name}")