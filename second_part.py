import numpy as np
import matplotlib.pyplot as plt


def ahp_weights_and_consistency(matrix, name=""):
    """
    Розрахунок вектора пріоритетів методом середнього геометричного (як у методичці)
    та перевірка узгодженості (CI і CR).
    """
    A = np.array(matrix, dtype=float)
    n = A.shape[0]
    # Вимога взаємного доповнення оцінок: Z_jk = 1 / Z_kj (формула 2.2)
    assert np.allclose(A * A.T, 1), f"Матриця «{name}» не є взаємно оберненою"

    # 1. Середнє геометричне за рядками та нормалізація (формули 2.4–2.5)
    geom_mean = np.prod(A, axis=1) ** (1.0 / n)
    weights = geom_mean / np.sum(geom_mean)

    # 2. Оцінка узгодженості
    Aw = A @ weights
    lambda_max = np.mean(Aw / weights)
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0

    # Табличні значення випадкового індексу (RI) для n = 1..10
    ri_table = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
    ri = ri_table[n]
    cr = ci / ri if ri > 0 else 0.0

    print(f"=== {name} ===")
    print("Вектор пріоритетів:", np.round(weights, 4))
    print(f"lambda_max = {lambda_max:.4f}, CI = {ci:.4f}, CR = {cr:.4f} ({'Узгоджено' if cr < 0.1 else 'Потребує перегляду'})\n")
    return weights, cr


# 1. Матриця попарних порівнянь критеріїв (K1: Витрати, K2: Окупність, K3: Гнучкість, K4: Ризики)
criteria_names = ['Витрати (K1)', 'Окупність (K2)', 'Гнучкість (K3)', 'Низькі ризики (K4)']
criteria_matrix = [
    [1,   1/3, 1/2, 2],    # K1
    [3,   1,   2,   4],    # K2 (окупність важливіша за витрати та ризики)
    [2,   1/2, 1,   3],    # K3 (Гнучкість)
    [1/2, 1/4, 1/3, 1]     # K4 (Ризики)
]

w_criteria, cr_criteria = ahp_weights_and_consistency(criteria_matrix, "Критерії оцінки")

# 2. Матриці попарних порівнянь альтернатив за кожним критерієм
# Альтернативи: A1 (Модернізація), A2 (Автоматизація), A3 (Аутсорсинг), A4 (Нова лінія)
alt_names = [
    'A1: Модернізація',
    'A2: Автоматизація (4.0)',
    'A3: Аутсорсинг',
    'A4: Нова лінія'
]

# За критерієм K1 (Витрати: вищий бал = дешевше)
m_k1 = [
    [1,   4,   1/3, 2],
    [1/4, 1,   1/7, 1/2],
    [3,   7,   1,   5],
    [1/2, 2,   1/5, 1]
]

# За критерієм K2 (Окупність і рентабельність)
m_k2 = [
    [1,   1/2, 2,   2],
    [2,   1,   4,   3],
    [1/2, 1/4, 1,   1],
    [1/2, 1/3, 1,   1]
]

# За критерієм K3 (Технологічна гнучкість)
m_k3 = [
    [1,   1/4, 2,   3],
    [4,   1,   5,   6],
    [1/2, 1/5, 1,   2],
    [1/3, 1/6, 1/2, 1]
]

# За критерієм K4 (Низький рівень ризиків: вищий бал = безпечніше)
m_k4 = [
    [1,   3,   4,   2],
    [1/3, 1,   2,   1/2],
    [1/4, 1/2, 1,   1/3],
    [1/2, 2,   3,   1]
]

w_k1, cr_k1 = ahp_weights_and_consistency(m_k1, "Альтернативи за K1 (Витрати)")
w_k2, cr_k2 = ahp_weights_and_consistency(m_k2, "Альтернативи за K2 (Окупність)")
w_k3, cr_k3 = ahp_weights_and_consistency(m_k3, "Альтернативи за K3 (Гнучкість)")
w_k4, cr_k4 = ahp_weights_and_consistency(m_k4, "Альтернативи за K4 (Ризики)")

# Зведена перевірка узгодженості для всіх 5 матриць (пункт 2.4)
print("=== ЗВЕДЕНА УЗГОДЖЕНІСТЬ (CR < 0.1) ===")
for label, cr in [("Критерії", cr_criteria), ("K1", cr_k1), ("K2", cr_k2), ("K3", cr_k3), ("K4", cr_k4)]:
    print(f"{label:>10}: CR = {cr:.4f} ({'OK' if cr < 0.1 else 'НЕ OK'})")
print()

# 3. Синтез глобальних пріоритетів (множення матриці локальних ваг на вектор критеріїв)
local_weights_matrix = np.column_stack([w_k1, w_k2, w_k3, w_k4])
global_priorities = local_weights_matrix @ w_criteria

print("=== ПІДСУМКОВИЙ РЕЙТИНГ СТРАТЕГІЙ ===")
for name, score in sorted(zip(alt_names, global_priorities), key=lambda x: x[1], reverse=True):
    print(f"{name}: {score:.4f} ({score*100:.2f}%)")

# 4. Візуалізація підсумкових пріоритетів
plt.figure(figsize=(8, 5))
bars = plt.bar(alt_names, global_priorities, color=['#4C72B0', '#55A868', '#C44E52', '#8172B3'])
plt.ylabel('Глобальний пріоритет')
plt.title('Рейтинг виробничих стратегій за методом МАІ')
plt.ylim(0, max(global_priorities) + 0.08)
plt.xticks(rotation=15)

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f"{yval:.3f}", ha='center', va='bottom')

plt.tight_layout()
plt.show()

# 2.2. Ієрархічна модель цілі вибору: ціль → критерії → альтернативи
fig, ax = plt.subplots(figsize=(11, 6))
ax.axis("off")
box = dict(boxstyle="round,pad=0.4", fc="#DDEEFF", ec="#4C72B0")
ax.text(0.5, 0.92, "Ціль: вибір оптимальної виробничої стратегії", ha="center", va="center", fontsize=12, bbox=box)
xs_c = np.linspace(0.12, 0.88, len(criteria_names))
xs_a = np.linspace(0.12, 0.88, len(alt_names))
for x, name in zip(xs_c, criteria_names):
    ax.plot([0.5, x], [0.85, 0.6], "k-", lw=0.8)
    ax.text(x, 0.55, name, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round", fc="#EEEEEE"))
for xa, name in zip(xs_a, alt_names):
    for xc in xs_c:
        ax.plot([xc, xa], [0.5, 0.25], color="#BBBBBB", lw=0.6)
    ax.text(xa, 0.18, name, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round", fc="#E8F5E9"))
ax.text(0.01, 0.92, "Рівень 1", fontsize=9, color="gray")
ax.text(0.01, 0.55, "Рівень 2", fontsize=9, color="gray")
ax.text(0.01, 0.18, "Рівень 3", fontsize=9, color="gray")
ax.set_title("Ієрархічна модель вибору (МАІ)")
plt.tight_layout()
plt.show()
