#on commece par essayer à faire quelques imports depuis world3_simulation
#(c'est ce qu'on devra faire dans world3_opt_simulation)
from world3_simulation import results as world3_simulation_results
from world3_simulation import static_inputs as world3_simulation_static_inputs #logique?



def compute_hwi(lei,ei,gdpi):
    hwi = (lei+ei+gdpi)/3
    return hwi
