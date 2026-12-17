import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# 1. Змінні
uncertainty = ctrl.Antecedent(np.arange(0, 10.1, 0.1), "uncertainty")
resources = ctrl.Antecedent(np.arange(0, 10.1, 0.1), "resources")
strategy = ctrl.Consequent(np.arange(0, 101, 1), "strategy")
strategy.defuzzify_method = "centroid"  # дефаззифікація центроїдом

# 2. Функції належності
uncertainty["low"] = fuzz.trimf(uncertainty.universe, [0, 0, 4])
uncertainty["medium"] = fuzz.trimf(uncertainty.universe, [2, 5, 8])
uncertainty["high"] = fuzz.trimf(uncertainty.universe, [6, 10, 10])

resources["low"] = fuzz.trimf(resources.universe, [0, 0, 4])
resources["medium"] = fuzz.trimf(resources.universe, [2, 5, 8])
resources["high"] = fuzz.trimf(resources.universe, [6, 10, 10])

strategy["conservative"] = fuzz.trimf(strategy.universe, [0, 0, 45])
strategy["balanced"] = fuzz.trimf(strategy.universe, [25, 50, 75])
strategy["aggressive"] = fuzz.trimf(strategy.universe, [55, 100, 100])

# 3. База правил
rules = [
    ctrl.Rule(uncertainty["high"] & resources["low"], strategy["conservative"]),
    ctrl.Rule(uncertainty["low"] & resources["high"], strategy["aggressive"]),
    ctrl.Rule(uncertainty["medium"] & resources["medium"], strategy["balanced"]),
    ctrl.Rule(uncertainty["high"] & resources["medium"], strategy["conservative"]),
    ctrl.Rule(uncertainty["high"] & resources["high"], strategy["balanced"]),
    ctrl.Rule(uncertainty["low"] & resources["medium"], strategy["balanced"]),
    ctrl.Rule(uncertainty["low"] & resources["low"], strategy["conservative"]),
    ctrl.Rule(uncertainty["medium"] & resources["low"], strategy["conservative"]),
    ctrl.Rule(uncertainty["medium"] & resources["high"], strategy["aggressive"]),
]

# 4. Система керування та симуляція
strategy_ctrl = ctrl.ControlSystem(rules)
sim = ctrl.ControlSystemSimulation(strategy_ctrl)

# Графіки нечітких функцій належності (входи та вихід)
uncertainty.view()
resources.view()
strategy.view()
plt.show()

# 4. Аналіз результатів: контрольні сценарії
scenarios = [
    (3.5, 7.5),   # базовий приклад
    (1.0, 1.0),   # низька невизначеність, мало ресурсів
    (1.0, 9.0),   # низька невизначеність, багато ресурсів
    (9.0, 1.0),   # висока невизначеність, мало ресурсів
    (9.0, 9.0),   # висока невизначеність, багато ресурсів
    (5.0, 5.0),   # середні значення
    (2.0, 9.0),
    (8.0, 2.0),
]
print(f"{'Невизначеність':>15} {'Ресурси':>8} {'Індекс стратегії':>17}")
for u, r in scenarios:
    sim.input["uncertainty"] = u
    sim.input["resources"] = r
    sim.compute()
    print(f"{u:>15.1f} {r:>8.1f} {sim.output['strategy']:>17.2f}")

sim.input["uncertainty"] = 3.5
sim.input["resources"] = 7.5
sim.compute()
print(f"\nРекомендований індекс стратегії (базовий приклад): {sim.output['strategy']:.2f}")
strategy.view(sim=sim)
plt.show()

# 5. Візуалізація 3D-поверхні відгуку
grid_u, grid_r = np.meshgrid(np.linspace(0, 10, 25), np.linspace(0, 10, 25))
grid_s = np.zeros_like(grid_u)

for i in range(grid_u.shape[0]):
    for j in range(grid_u.shape[1]):
        s = ctrl.ControlSystemSimulation(strategy_ctrl)
        s.input["uncertainty"] = grid_u[i, j]
        s.input["resources"] = grid_r[i, j]
        s.compute()
        grid_s[i, j] = s.output["strategy"]

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(grid_u, grid_r, grid_s, cmap="viridis")
ax.set_xlabel("Невизначеність")
ax.set_ylabel("Готовність ресурсів")
ax.set_zlabel("Індекс стратегії")
plt.tight_layout()
plt.show()
