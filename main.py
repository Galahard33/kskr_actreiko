"""МКЭ-расчёт напряжённо-деформированного состояния пластины
(развёртка стенки трубопровода) с двумя надрезами-трещинами.


Геометрия по чертежу задания:
    A - высота пластины (ось Y)
    B - длина пластины (ось X)
    C - глубина надреза 1
    D - глубина надреза 2
    E - ширина надреза 1
    F - ширина надреза 2
    G - расстояние от левого торца до левого края надреза 1
    H - расстояние от правого торца до правого края надреза 2

Надрезы вертикальные, от верхней кромки. Растяжение вдоль оси X.
"""

from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 14

TOL = 1e-6


@dataclass
class Params:
    """Исходные данные варианта."""

    # геометрия, мм
    A: float = 200.0   # высота пластины
    B: float = 300.0   # длина пластины
    C: float = 60.0    # глубина надреза 1
    D: float = 40.0    # глубина надреза 2
    E: float = 6.0     # ширина надреза 1
    F: float = 6.0     # ширина надреза 2
    G: float = 80.0    # расстояние от левого торца до левого края надреза 1
    H: float = 100.0   # расстояние от правого торца до правого края надреза 2
    t: float = 5.0     # толщина

    # материал (сталь)
    E_mod: float = 2.1e5
    nu: float = 0.3
    sigma: float = 100.0

    # сетка
    n_coarse: int = 16
    n_fine: int = 8
    ratio: float = 1.0


@dataclass
class Mesh:
    nodes: np.ndarray
    tris: np.ndarray
    left: np.ndarray
    right: np.ndarray
    corner: int


def _near(value, values):
    return any(abs(value - other) < TOL for other in values)


def _graded_sizes(n, ratio, refine_start, refine_end):
    """Относительные размеры n элементов с геометрическим сгущением к краям."""
    if refine_start and refine_end:
        n1 = max(1, n // 2)
        n2 = max(1, n - n1)
        return np.concatenate([
            ratio ** np.linspace(1.0, 0.0, n1),
            ratio ** np.linspace(0.0, 1.0, n2),
        ])
    if refine_start:
        return ratio ** np.linspace(1.0, 0.0, n)
    if refine_end:
        return ratio ** np.linspace(0.0, 1.0, n)
    return np.ones(n)


def _line(keys, refine_pts, p):
    """Координаты линий сетки по одному направлению."""
    span = keys[-1] - keys[0]
    pts = [keys[0]]
    for x0, x1 in zip(keys[:-1], keys[1:]):
        n = p.n_fine if (x1 - x0) < 0.05 * span else p.n_coarse
        sizes = _graded_sizes(n, p.ratio, _near(x0, refine_pts), _near(x1, refine_pts))
        sizes = sizes / sizes.sum() * (x1 - x0)
        pts.extend(x0 + np.cumsum(sizes))
    return np.array(pts)


def notches(p):
    """Прямоугольники надрезов: (x левого края, ширина, глубина)."""
    return ((p.G, p.E, p.C), (p.B - p.H - p.F, p.F, p.D))


def _in_notch(x, y, p):
    return any(x0 < x < x0 + w and y > p.A - d for x0, w, d in notches(p))


def build_mesh(p):
    """Структурированная сетка T3 с двумя надрезами от верхней кромки."""
    tips = (p.A - p.C, p.A - p.D)
    notch_x = tuple(v for x0, w, _ in notches(p) for v in (x0, x0 + w))

    xs = _line(sorted({0.0, p.B, *notch_x}), notch_x, p)
    ys = _line(sorted({0.0, p.A, *tips}), tips, p)

    xx, yy = np.meshgrid(xs, ys)
    all_nodes = np.column_stack([xx.ravel(), yy.ravel()])

    inside = np.zeros(len(all_nodes), dtype=bool)
    for x0, w, d in notches(p):
        inside |= (
            (all_nodes[:, 0] > x0 + TOL)
            & (all_nodes[:, 0] < x0 + w - TOL)
            & (all_nodes[:, 1] > p.A - d + TOL)
        )

    index = np.full(len(all_nodes), -1, dtype=int)
    index[~inside] = np.arange((~inside).sum())
    nodes = all_nodes[~inside]

    nx, ny = len(xs), len(ys)
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            if _in_notch(0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1]), p):
                continue
            n0 = index[j * nx + i]
            n1 = index[j * nx + i + 1]
            n2 = index[(j + 1) * nx + i + 1]
            n3 = index[(j + 1) * nx + i]
            if (i + j) % 2 == 0:
                tris.append([n0, n1, n2])
                tris.append([n0, n2, n3])
            else:
                tris.append([n0, n1, n3])
                tris.append([n1, n2, n3])
    tris = np.array(tris, dtype=int)

    left = np.where(np.abs(nodes[:, 0]) < TOL)[0]
    right = np.where(np.abs(nodes[:, 0] - p.B) < TOL)[0]
    corner = int(np.where((np.abs(nodes[:, 0]) < TOL) & (np.abs(nodes[:, 1]) < TOL))[0][0])
    return Mesh(nodes, tris, left, right, corner)


def check_mesh(mesh, p):
    """Диагностика сетки: площади, вырожденные элементы, попадание в надрезы."""
    xy = mesh.nodes[mesh.tris]
    x, y = xy[:, :, 0], xy[:, :, 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))
    cx, cy = x.mean(axis=1), y.mean(axis=1)
    bad = sum(_in_notch(a, b, p) for a, b in zip(cx, cy))
    print(f"Площадь элемента: min {area.min():.4g}, max {area.max():.4g} мм^2")
    print(f"Вырожденных элементов: {(area < 1e-9).sum()}")
    print(f"Элементов внутри надрезов: {bad}")
    for name, (x0, w, d) in zip(("1", "2"), notches(p)):
        walls = int((np.abs(mesh.nodes[:, 0] - x0) < TOL).sum())
        tips = int((np.abs(mesh.nodes[:, 1] - (p.A - d)) < TOL).sum())
        print(f"Надрез {name}: узлов на левой стенке {walls}, на уровне вершины {tips}")


def plot_mesh(mesh, p, path):
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.add_collection(PolyCollection(
        mesh.nodes[mesh.tris], facecolors="none", edgecolors="0.45", linewidths=0.4,
    ))
    for x0, w, d in notches(p):
        ax.plot([x0, x0, x0 + w, x0 + w], [p.A, p.A - d, p.A - d, p.A], "r-", lw=1.6)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Y, мм")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def _D_matrix(p):
    """Матрица упругости для плоского напряжённого состояния."""
    c = p.E_mod / (1.0 - p.nu ** 2)
    return c * np.array([
        [1.0, p.nu, 0.0],
        [p.nu, 1.0, 0.0],
        [0.0, 0.0, (1.0 - p.nu) / 2.0],
    ])


def _element_B_area(coords):
    """Матрица B (3x6) и площадь треугольника T3."""
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    x3, y3 = coords[2]
    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])
    area = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    B = np.zeros((3, 6))
    B[0, 0::2] = b
    B[1, 1::2] = c
    B[2, 0::2] = c
    B[2, 1::2] = b
    return B / (2.0 * area), area


def element_stiffness(coords, p):
    """Матрица жёсткости T3 (6x6)."""
    B, area = _element_B_area(coords)
    return B.T @ _D_matrix(p) @ B * area * p.t


def assemble(mesh, p):
    """Глобальная матрица жёсткости (плотная)."""
    n_dof = 2 * len(mesh.nodes)
    K = np.zeros((n_dof, n_dof))
    for tri in mesh.tris:
        ke = element_stiffness(mesh.nodes[tri], p)
        dofs = (2 * tri[:, None] + np.array([0, 1])[None, :]).ravel()
        K[np.ix_(dofs, dofs)] += ke
    return K


def apply_load_and_bc(mesh, p):
    """Вектор нагрузки (растяжение справа) и списки свободных/закреплённых DOF."""
    n_dof = 2 * len(mesh.nodes)
    F = np.zeros(n_dof)
    right = mesh.right[np.argsort(mesh.nodes[mesh.right, 1])]
    seg = np.diff(mesh.nodes[right, 1])
    F[2 * right[:-1]] += p.sigma * p.t * seg / 2.0
    F[2 * right[1:]] += p.sigma * p.t * seg / 2.0
    fixed = np.concatenate([2 * mesh.left, [2 * mesh.corner + 1]])
    free = np.setdiff1d(np.arange(n_dof), fixed)
    return F, free, fixed


def solve(K, F, free):
    """Решение системы линейных уравнений (плотный решатель NumPy)."""
    u = np.zeros(K.shape[0])
    u[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
    return u


def element_stresses(mesh, p, u):
    """Напряжения в элементах (постоянные внутри T3)."""
    D = _D_matrix(p)
    sig = np.zeros((len(mesh.tris), 3))
    for e, tri in enumerate(mesh.tris):
        ue = u[(2 * tri[:, None] + np.array([0, 1])[None, :]).ravel()]
        B, _ = _element_B_area(mesh.nodes[tri])
        sig[e] = D @ (B @ ue)
    return sig


def von_mises(sig):
    sxx, syy, sxy = sig[:, 0], sig[:, 1], sig[:, 2]
    return np.sqrt(sxx ** 2 - sxx * syy + syy ** 2 + 3 * sxy ** 2)


def nodal_stress(mesh, sig):
    """Осреднение напряжений элементов по узлам."""
    out = np.zeros((len(mesh.nodes), 3))
    cnt = np.zeros(len(mesh.nodes))
    flat = mesh.tris.ravel()
    for k in range(3):
        np.add.at(out[:, k], flat, np.repeat(sig[:, k], 3))
    np.add.at(cnt, flat, 1.0)
    return out / cnt[:, None]


def element_areas(mesh):
    xy = mesh.nodes[mesh.tris]
    x, y = xy[:, :, 0], xy[:, :, 1]
    return 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))


def report(mesh, p, K, u, sig):
    """Сводка результатов и проверки равновесия."""
    xy = mesh.nodes[mesh.tris]
    cx, cy = xy[:, :, 0].mean(axis=1), xy[:, :, 1].mean(axis=1)
    area = element_areas(mesh)
    vm = von_mises(sig)

    print("\n=== РЕЗУЛЬТАТЫ ===")
    print(f"Максимальное перемещение: {np.abs(u).max():.4f} мм")
    print(f"Максимум σxx: {sig[:, 0].max():.1f} МПа (у вершины надреза)")
    print(f"Максимум по Мизесу: {vm.max():.1f} МПа")
    print(f"Коэффициент концентрации σmax/σ: {sig[:, 0].max() / p.sigma:.2f}")

    print("\n=== ПРОВЕРКИ ===")
    print(f"Реакция на левом торце: {(K @ u)[2 * mesh.left].sum():.1f} Н "
          f"(ожидается {-p.sigma * p.t * p.A:.1f} Н)")
    for x0 in (0.25 * p.B, 0.5 * p.B, 0.75 * p.B):
        band = (cx > x0 - 4) & (cx < x0 + 4)
        avg = (sig[band, 0] * area[band]).sum() / area[band].sum()
        print(f"Среднее σxx по сечению x = {x0:.0f} мм: {avg:.2f} МПа "
              f"(ожидается {p.sigma:.2f})")


def plot_results(mesh, p, u, sig, path):
    """Поля напряжений: σxx, σyy, τxy и эквивалентные по Мизесу."""
    nodal = nodal_stress(mesh, sig)
    vm = von_mises(nodal)

    fields = [
        ("σxx, МПа", nodal[:, 0], "RdBu_r"),
        ("σyy, МПа", nodal[:, 1], "RdBu_r"),
        ("τxy, МПа", nodal[:, 2], "RdBu_r"),
        ("Мизес, МПа", vm, "turbo"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (title, values, cmap) in zip(axes.ravel(), fields):
        tpc = ax.tripcolor(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.tris, values,
                           shading="gouraud", cmap=cmap)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("X, мм")
        ax.set_ylabel("Y, мм")
        fig.colorbar(tpc, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_local_matrices(mesh, p, path):
    """Тепловые карты локальных матриц жёсткости характерных элементов."""
    xy = mesh.nodes[mesh.tris]
    cx, cy = xy[:, :, 0].mean(axis=1), xy[:, :, 1].mean(axis=1)
    area = element_areas(mesh)

    picks = []
    for x0, w, d in notches(p):
        picks.append(int((np.abs(cx - (x0 + w / 2)) + np.abs(cy - (p.A - d))).argmin()))
    picks.append(int(np.argmin(area)))
    picks.append(int(np.argmax(area)))
    picks = list(dict.fromkeys(picks))[:4]

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, e in zip(axes.ravel(), picks):
        tri = mesh.tris[e]
        ke = element_stiffness(mesh.nodes[tri], p) / 1e3
        im = ax.imshow(ke, cmap="coolwarm", interpolation="nearest")
        labels = [f"{'Ux' if k % 2 == 0 else 'Uy'}{tri[k // 2]}" for k in range(6)]
        ax.set_xticks(range(6))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticks(range(6))
        ax.set_yticklabels(labels)
        for m in range(6):
            for n in range(6):
                ax.text(n, m, f"{ke[m, n]:.2g}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8)
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_global_matrix(K, path):
    """Структура глобальной матрицы жёсткости: разреженность и блок."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    ax = axes[0]
    ax.spy(K, markersize=0.3, color="black")
    ax.set_xlabel("Степени свободы")
    ax.set_ylabel("Степени свободы")

    ax = axes[1]
    n = min(60, K.shape[0])
    im = ax.imshow(K[:n, :n], cmap="coolwarm", interpolation="nearest")
    ax.set_xlabel("Степени свободы")
    ax.set_ylabel("Степени свободы")
    fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_bc_load(mesh, p, path):
    """Схема граничных условий и нагрузки."""
    fig, ax = plt.subplots(figsize=(10, 6.5))

    ax.add_patch(plt.Rectangle((0, 0), p.B, p.A, facecolor="#eaf1f8", edgecolor="k", lw=1.8))
    for x0, w, d in notches(p):
        ax.add_patch(plt.Rectangle((x0, p.A - d), w, d, facecolor="white", edgecolor="k", lw=1.8))

    left = mesh.nodes[mesh.left]
    ax.plot(left[:, 0], left[:, 1], "s", color="#1f77b4", ms=5)
    ax.plot(*mesh.nodes[mesh.corner], "o", color="#d62728", ms=9)

    right = mesh.right[np.argsort(mesh.nodes[mesh.right, 1])]
    for y in mesh.nodes[right, 1][::8]:
        ax.annotate("", xy=(p.B + 0.06 * p.B, y), xytext=(p.B, y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#c0392b"))

    ax.set_aspect("equal")
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Y, мм")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_deformation(mesh, p, u, path):
    """Исходная и деформированная форма с траекториями узлов."""
    scale = 0.12 * p.B / np.abs(u).max()
    deformed = mesh.nodes + scale * u.reshape(-1, 2)

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.add_collection(PolyCollection(mesh.nodes[mesh.tris], facecolors="none",
                                     edgecolors="#1f77b4", linewidths=0.3, alpha=0.6))
    ax.add_collection(PolyCollection(deformed[mesh.tris], facecolors="none",
                                     edgecolors="#d62728", linewidths=0.3, alpha=0.8))

    step = max(1, len(mesh.nodes) // 120)
    for n in range(0, len(mesh.nodes), step):
        ax.plot([mesh.nodes[n, 0], deformed[n, 0]], [mesh.nodes[n, 1], deformed[n, 1]],
                color="0.6", lw=0.5, ls="--", zorder=1)

    left = mesh.nodes[mesh.left]
    ax.plot(left[:, 0], left[:, 1], "s", color="#2ca02c", ms=4)
    ax.plot(*mesh.nodes[mesh.corner], "o", color="#2ca02c", ms=8)

    right = mesh.right[np.argsort(mesh.nodes[mesh.right, 1])]
    for y in mesh.nodes[right, 1][::8]:
        ax.annotate("", xy=(p.B + 0.06 * p.B, y), xytext=(p.B, y),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#c0392b"))

    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("X, мм")
    ax.set_ylabel("Y, мм")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


if __name__ == "__main__":
    p = Params()
    mesh = build_mesh(p)
    print(f"Узлов: {len(mesh.nodes)}, элементов: {len(mesh.tris)}")
    check_mesh(mesh, p)

    print("\nЭтап 1: геометрия и сетка")
    plot_mesh(mesh, p, "stage1_mesh.png")

    print("Этап 2: локальные матрицы жёсткости")
    plot_local_matrices(mesh, p, "stage2_local_matrices.png")

    K = assemble(mesh, p)
    print("Этап 3: глобальная матрица жёсткости")
    plot_global_matrix(K, "stage3_global_matrix.png")

    F, free, fixed = apply_load_and_bc(mesh, p)
    print("Этап 4: граничные условия и нагрузка")
    plot_bc_load(mesh, p, "stage4_bc_load.png")

    u = solve(K, F, free)
    sig = element_stresses(mesh, p, u)
    report(mesh, p, K, u, sig)

    print("\nЭтап 5: результаты")
    plot_results(mesh, p, u, sig, "stage5_results.png")

    print("Этап 6: исходная и деформированная форма")
    plot_deformation(mesh, p, u, "stage6_deformation.png")

    print("\nСохранено: stage1_mesh.png ... stage6_deformation.png")
