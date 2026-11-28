import numpy as np
from core import *
# CPTP map -> 1
R = ptm(lambda r: depolarize(r, 0.1, [0,1], 2), 2)
print("||depol||_diamond =", round(diamond_norm(R),6), "(expect 1)")
# inverse of Pauli channel -> sum|q|
for p in [0.01, 0.1]:
    R = ptm(lambda r: depolarize(r, p, [0,1], 2), 2)
    print(p, round(diamond_norm(np.linalg.inv(R)),6), round((15+14*p)/(15-16*p),6))
# Clifford telegate: diamond inverse should equal Pauli-PEC gamma (error is Pauli)
g_pauli,_ = telegate_gamma(np.pi/4, 0.9, 0.005, 0.01)
print("pi/4:", round(g_pauli,6), round(telegate_gamma_optimal(np.pi/4,0.9,0.005,0.01),6))
