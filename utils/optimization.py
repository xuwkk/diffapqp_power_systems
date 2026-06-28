"""
Construct the DP and RD problems
Everything should be in p.u.
"""

from gridforge.opt import OptModel, Grid
import cvxpy as cp
import numpy as np

"""
Dispatch Problem (DP)
"""

def add_dp_constraints(m: OptModel, T: int = 24):
    
    # Get the decision variables
    pg, ls, solarc, windc, pf, es = (m.vars["pg"], m.vars["ls"], 
                                m.vars["solarc"], m.vars["windc"], m.vars["pf"], m.vars["es"])
    # Get the parameters
    load_forecast, solar_forecast, wind_forecast = (m.params["load_forecast"], 
                                                    m.params["solar_forecast"], 
                                                    m.params["wind_forecast"])
    
    base_mva = m.grid.baseMVA
    constraints = []
    # 1) Generator ramping constraints
    constraints.extend([
        pg[0] - m.grid.gen.pg_init / base_mva <= m.grid.gen.ramp_up / base_mva,
        m.grid.gen.pg_init / base_mva - pg[0] <= m.grid.gen.ramp_down / base_mva
    ])
    for t in range(1, T):
        constraints.extend([
            pg[t] - pg[t-1] <= m.grid.gen.ramp_up / base_mva,
            pg[t-1] - pg[t] <= m.grid.gen.ramp_down / base_mva
        ])
        
    # 2) Standard per-period constraints
    for t in range(T):
        # Generator power limits
        constraints.extend([
            pg[t] <= m.grid.gen.pmax / base_mva,
            pg[t] >= m.grid.gen.pmin / base_mva,
        ])
        
        # Served net injections after shedding / curtailment.
        load_total = load_forecast[t] - ls[t]
        solar_total = solar_forecast[t] - solarc[t]
        wind_total = wind_forecast[t] - windc[t]

        # Map component-level quantities to buses, then enforce DC power flow.
        inj = m.grid.gen.Cbus @ (pg[t] - es[t]) + m.grid.solar.Cbus @ solar_total + m.grid.wind.Cbus @ wind_total - m.grid.load.Cbus @ load_total
        constraints.extend([
            es[t] >= 0, es[t] <= pg[t],
            ls[t] >= 0, ls[t] <= load_forecast[t],
            solarc[t] >= 0, solarc[t] <= solar_forecast[t],
            windc[t] >= 0, windc[t] <= wind_forecast[t],
            cp.sum(inj) == 0,
            pf[t] == m.grid.branch.ptdf @ (inj - m.grid.branch.Pbusshift) + m.grid.branch.Pfshift,
            pf[t] <= m.grid.branch.pmax / base_mva,
            pf[t] >= - m.grid.branch.pmax / base_mva,
        ])
    
    m.add_constraint(constraints)
    
def add_dp_objective(m: OptModel, T: int = 24):

    base_mva = m.grid.baseMVA
    
    pg, ls, solarc, windc, es = m.vars["pg"], m.vars["ls"], m.vars["solarc"], m.vars["windc"], m.vars["es"]

    # Use one full quadratic matrix expression: row-sliced squares like pg[t]**2
    # can introduce auxiliary variables in some QP canonicalizers, which is not supported by diffapqp.
    gen_quad = np.tile(m.grid.gen.cost_second * base_mva**2, (T, 1))
    m.add_objective_term(cp.sum(cp.multiply(gen_quad, cp.square(pg))))

    for t in range(T):
        # the remaining terms are all linear, which allows sliced iteration.
        m.add_objective_term(cp.sum(cp.multiply(m.grid.gen.cost_first * base_mva, pg[t])))
        m.add_objective_term(cp.sum(cp.multiply(m.grid.solar.curtail_cost * base_mva, solarc[t])))
        m.add_objective_term(cp.sum(cp.multiply(m.grid.wind.curtail_cost * base_mva, windc[t])))
        m.add_objective_term(cp.sum(cp.multiply(m.grid.load.shed_cost * base_mva, ls[t])))
        m.add_objective_term(cp.sum(cp.multiply(m.grid.gen.cost_es * base_mva, es[t])))


"""
Redispacth Problem (RD)
"""

def add_rd_constraints(m: OptModel, T: int = 24):
    
    # Get the decision variables
    delta_pg, delta_pg_up, delta_pg_down, ls, solarc, windc, pf, es = (
        m.vars["delta_pg"],
        m.vars["delta_pg_up"],
        m.vars["delta_pg_down"],
        m.vars["ls"],
        m.vars["solarc"],
        m.vars["windc"],
        m.vars["pf"],
        m.vars["es"],
    )
    
    # Get the parameters
    load, solar, wind, pg = (m.params["load"], m.params["solar"], m.params["wind"], m.params["pg"])
    
    base_mva = m.grid.baseMVA
    constraints = []
    
    pg_actual = pg + delta_pg
    
    # 1) Generator ramping constraints
    constraints.extend([
        pg_actual[0] - m.grid.gen.pg_init / base_mva <= m.grid.gen.ramp_up / base_mva,
        m.grid.gen.pg_init / base_mva - pg_actual[0] <= m.grid.gen.ramp_down / base_mva
    ])
    for t in range(1, T):
        constraints.extend([
            pg_actual[t] - pg_actual[t-1] <= m.grid.gen.ramp_up / base_mva,
            pg_actual[t-1] - pg_actual[t] <= m.grid.gen.ramp_down / base_mva
        ])
    
    # 2) Standard per-period constraints
    for t in range(T):
        # real-time ramping constraints
        constraints.extend([
            delta_pg[t] <= m.grid.gen.ramp_up_rd / base_mva,
            delta_pg[t] >= - m.grid.gen.ramp_down_rd / base_mva,
        ])
        # generator power limits
        constraints.extend([
            pg_actual[t] <= m.grid.gen.pmax / base_mva,
            pg_actual[t] >= m.grid.gen.pmin / base_mva,
        ])
        
        # Served net injections after shedding / curtailment.
        load_total = load[t] - ls[t]
        solar_total = solar[t] - solarc[t]
        wind_total = wind[t] - windc[t]

        # Map component-level quantities to buses, then enforce DC power flow.
        inj = m.grid.gen.Cbus @ (pg_actual[t] - es[t]) + m.grid.solar.Cbus @ solar_total + m.grid.wind.Cbus @ wind_total - m.grid.load.Cbus @ load_total
        constraints.extend([
            es[t] >= 0, es[t] <= pg_actual[t],
            ls[t] >= 0, ls[t] <= load[t],
            solarc[t] >= 0, solarc[t] <= solar[t],
            windc[t] >= 0, windc[t] <= wind[t],
            cp.sum(inj) == 0,
            pf[t] == m.grid.branch.ptdf @ (inj - m.grid.branch.Pbusshift) + m.grid.branch.Pfshift,
            pf[t] <= m.grid.branch.pmax / base_mva,
            pf[t] >= - m.grid.branch.pmax / base_mva,
        ])
        
        # Dimensionless epigraph for asymmetric redispatch cost. Keeping cost
        # coefficients out of these constraints improves solver scaling.
        constraints.extend([
            delta_pg_up[t] >= delta_pg[t],
            delta_pg_down[t] >= -delta_pg[t],
            delta_pg_up[t] >= 0,
            delta_pg_down[t] >= 0,
        ])
    
    m.add_constraint(constraints)

def add_rd_objective(m: OptModel, T: int = 24):
    
    """
    This is also the end-to-end cost of Dp-RD problem.
    """

    base_mva = m.grid.baseMVA
    
    delta_pg, delta_pg_up, delta_pg_down, ls, solarc, windc, es = (
        m.vars["delta_pg"],
        m.vars["delta_pg_up"],
        m.vars["delta_pg_down"],
        m.vars["ls"],
        m.vars["solarc"],
        m.vars["windc"],
        m.vars["es"],
    )
    
    pg = m.params["pg"]

    # Use full quadratic matrix expressions: row-sliced squares like x[t]**2
    # can introduce auxiliary variables in some QP canonicalizers.
    gen_quad = np.tile(m.grid.gen.cost_second * base_mva**2, (T, 1))
    m.add_objective_term(cp.sum(cp.multiply(gen_quad, cp.square(delta_pg))))
    m.add_objective_term(cp.sum(cp.multiply(2 * gen_quad, cp.multiply(pg, delta_pg))))
    m.add_objective_term(cp.sum(cp.multiply(gen_quad, cp.square(pg))))

    for t in range(T):
        m.add_objective_term(cp.sum(cp.multiply(m.grid.gen.cost_first * base_mva, pg[t] + delta_pg[t])))
        m.add_objective_term(cp.sum(cp.multiply(m.grid.solar.curtail_cost * base_mva, solarc[t])))
        m.add_objective_term(cp.sum(cp.multiply(m.grid.wind.curtail_cost * base_mva, windc[t])))
        m.add_objective_term(cp.sum(cp.multiply(m.grid.load.shed_cost * base_mva, ls[t])))
        m.add_objective_term(cp.sum(cp.multiply(m.grid.gen.cost_es * base_mva, es[t])))
        # real-time ramping cost, only one of the up and down is non-zero as the costs are asymmetric and positive.
        m.add_objective_term(cp.sum(cp.multiply(m.grid.gen.cost_delta_rd_up * base_mva, delta_pg_up[t])))
        m.add_objective_term(cp.sum(cp.multiply(m.grid.gen.cost_delta_rd_down * base_mva, delta_pg_down[t])))
        
def build_dp_model(grid: Grid, T: int = 24):
    m = OptModel(grid)
    m.add_variable("pg", (T, grid.ngen))
    m.add_variable("ls", (T, grid.load.n))
    m.add_variable("solarc", (T, grid.solar.n))
    m.add_variable("windc", (T, grid.wind.n))
    m.add_variable("pf", (T, grid.branch.n))
    m.add_variable("es", (T, grid.gen.n))
    m.add_parameter("load_forecast", (T, grid.load.n))
    m.add_parameter("solar_forecast", (T, grid.solar.n))
    m.add_parameter("wind_forecast", (T, grid.wind.n))
    add_dp_constraints(m, T)
    add_dp_objective(m, T)
    return m

def build_rd_model(grid: Grid, T: int = 24):
    m = OptModel(grid)
    m.add_variable("delta_pg", (T, grid.gen.n))
    m.add_variable("delta_pg_up", (T, grid.gen.n))
    m.add_variable("delta_pg_down", (T, grid.gen.n))
    m.add_variable("ls", (T, grid.load.n))
    m.add_variable("solarc", (T, grid.solar.n))
    m.add_variable("windc", (T, grid.wind.n))
    m.add_variable("pf", (T, grid.branch.n))
    m.add_variable("es", (T, grid.gen.n))
    m.add_parameter("load", (T, grid.load.n))
    m.add_parameter("solar", (T, grid.solar.n))
    m.add_parameter("wind", (T, grid.wind.n))
    m.add_parameter("pg", (T, grid.gen.n))
    add_rd_constraints(m, T)
    add_rd_objective(m, T)
    return m

def collect_variable_values(prob: cp.Problem) -> dict[str, object]:
    """Return solved variable values plus the objective value."""
    var_values = {name: variable.value for name, variable in prob.var_dict.items()}
    var_values["objective"] = prob.value
    return var_values