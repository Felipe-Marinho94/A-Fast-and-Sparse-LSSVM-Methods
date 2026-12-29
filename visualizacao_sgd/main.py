
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator


def configure_plot():
    """Configure the visual style of all figures."""
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def save_figure(fig, output_path):
    """Save a figure and close it."""
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------
# 1. Gradient descent trajectory
# ---------------------------------------------------------

def gradient_descent(A, theta0, learning_rate, iterations):
    """Run gradient descent on J(theta) = 1/2 theta.T A theta."""
    theta = np.asarray(theta0, dtype=float)
    trajectory = [theta.copy()]

    for _ in range(iterations):
        gradient = A @ theta
        theta = theta - learning_rate * gradient
        trajectory.append(theta.copy())

    return np.asarray(trajectory)


def plot_gradient_trajectory(output_dir):
    """Plot gradient descent iterations over quadratic contours."""

    A = np.diag([1.0, 5.0])
    theta0 = [2.7, 2.2]
    learning_rate = 0.18
    iterations = 18

    trajectory = gradient_descent(
        A, theta0, learning_rate, iterations
    )

    grid = np.linspace(-3, 3, 300)
    X, Y = np.meshgrid(grid, grid)

    Z = 0.5 * (X**2 + 5 * Y**2)

    fig, ax = plt.subplots(figsize=(7.2, 5.4))

    levels = np.geomspace(0.03, 35, 18)

    contours = ax.contour(
        X, Y, Z,
        levels=levels,
        linewidths=0.9
    )

    ax.clabel(contours, inline=True, fontsize=7)

    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        marker="o",
        markersize=3.8,
        linewidth=1.8,
        label="Iterações do gradiente"
    )

    for i in range(len(trajectory) - 1):
        ax.annotate(
            "",
            xy=trajectory[i + 1],
            xytext=trajectory[i],
            arrowprops=dict(arrowstyle="->", lw=1.2)
        )

    ax.scatter(
        *trajectory[0],
        marker="s",
        s=65,
        label=r"Início $\theta_0$",
        zorder=4
    )

    ax.scatter(
        0, 0,
        marker="*",
        s=150,
        label=r"Mínimo $\theta^*$",
        zorder=4
    )

    ax.set_title("Trajetória do gradiente descendente")
    ax.set_xlabel(r"$\theta_1$")
    ax.set_ylabel(r"$\theta_2$")

    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    save_figure(
        fig,
        output_dir / "01_trajetoria_gradiente.png"
    )


# ---------------------------------------------------------
# 2. Conditioning and convergence geometry
# ---------------------------------------------------------

def plot_conditioning(output_dir):
    """Compare well-conditioned and ill-conditioned quadratics."""

    A_good = np.diag([1.0, 4.0])
    A_bad = np.diag([1.0, 40.0])

    matrices = [A_good, A_bad]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10.2, 4.8)
    )

    for ax, A in zip(axes, matrices):

        eigenvalues = np.linalg.eigvalsh(A)

        condition_number = (
            eigenvalues.max() / eigenvalues.min()
        )

        # Optimal fixed learning rate for an SPD quadratic.
        learning_rate = (
            2 / (eigenvalues.max() + eigenvalues.min())
        )

        trajectory = gradient_descent(
            A,
            theta0=[2.5, 2.2],
            learning_rate=learning_rate,
            iterations=80
        )

        grid = np.linspace(-2.8, 2.8, 350)
        X, Y = np.meshgrid(grid, grid)

        Z = 0.5 * (
            A[0, 0] * X**2 +
            A[1, 1] * Y**2
        )

        levels = np.geomspace(0.02, 40, 17)

        ax.contour(
            X, Y, Z,
            levels=levels,
            linewidths=0.8
        )

        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            "-o",
            markevery=3,
            markersize=2.7,
            linewidth=1.25
        )

        ax.scatter(
            trajectory[0, 0],
            trajectory[0, 1],
            marker="s",
            s=45,
            label="Inicial"
        )

        ax.scatter(
            0, 0,
            marker="*",
            s=115,
            label="Minimizador"
        )

        ax.set_title(
            "Número de condicionamento\n"
            + rf"$\kappa(A)={condition_number:.0f}$"
            + rf", $\alpha={learning_rate:.3f}$"
        )

        ax.set_xlabel(r"$\theta_1$")
        ax.set_ylabel(r"$\theta_2$")

        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.18)
        ax.legend()

    fig.suptitle(
        "Efeito do condicionamento na trajetória do gradiente",
        fontsize=14
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir / "02_condicionamento.png"
    )


# ---------------------------------------------------------
# 3. Stochastic gradient descent convergence
# ---------------------------------------------------------

def simulate_sgd(
    rng,
    initial_value,
    iterations,
    learning_rate,
    noise_std,
    decaying=False
):
    """
    Simulate SGD for J(theta) = 1/2 theta^2.

    Stochastic gradient:
        g(theta) = theta + noise
    """

    theta = initial_value
    trajectory = np.zeros(iterations + 1)
    trajectory[0] = theta

    for k in range(iterations):

        noise = rng.normal(0, noise_std)

        if decaying:
            eta = learning_rate / (1 + 0.035 * k)
        else:
            eta = learning_rate

        stochastic_gradient = theta + noise

        theta = theta - eta * stochastic_gradient

        trajectory[k + 1] = theta

    return trajectory


def plot_sgd_convergence(output_dir, seed=2026):
    """Compare constant and decreasing learning-rate schedules."""

    rng = np.random.default_rng(seed)

    iterations = 250
    runs = 120

    noise_std = 0.45
    initial_value = 4.0

    constant_paths = []
    decaying_paths = []

    for _ in range(runs):

        constant_paths.append(
            simulate_sgd(
                rng,
                initial_value,
                iterations,
                learning_rate=0.08,
                noise_std=noise_std,
                decaying=False
            )
        )

        decaying_paths.append(
            simulate_sgd(
                rng,
                initial_value,
                iterations,
                learning_rate=0.35,
                noise_std=noise_std,
                decaying=True
            )
        )

    constant_paths = np.abs(np.asarray(constant_paths))
    decaying_paths = np.abs(np.asarray(decaying_paths))

    mean_constant = constant_paths.mean(axis=0)
    mean_decaying = decaying_paths.mean(axis=0)

    q_constant = np.quantile(
        constant_paths,
        [0.1, 0.9],
        axis=0
    )

    q_decaying = np.quantile(
        decaying_paths,
        [0.1, 0.9],
        axis=0
    )

    steps = np.arange(iterations + 1)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    ax.plot(
        steps,
        mean_constant,
        linewidth=2,
        label=r"SGD: taxa constante ($\eta=0.08$)"
    )

    ax.fill_between(
        steps,
        q_constant[0],
        q_constant[1],
        alpha=0.15
    )

    ax.plot(
        steps,
        mean_decaying,
        linewidth=2,
        label=r"SGD: taxa decrescente "
              r"($\eta_k=0.35/(1+0.035k)$)"
    )

    ax.fill_between(
        steps,
        q_decaying[0],
        q_decaying[1],
        alpha=0.15
    )

    ax.set_xlabel("Iteração")
    ax.set_ylabel(r"Erro médio $|\theta_k-\theta^*|$")

    ax.set_title(
        "Convergência estocástica: efeito da taxa de aprendizagem"
    )

    ax.set_xlim(0, iterations)
    ax.set_ylim(bottom=0)

    ax.xaxis.set_major_locator(
        MaxNLocator(integer=True, nbins=6)
    )

    ax.grid(alpha=0.25)
    ax.legend()

    ax.text(
        0.99,
        0.97,
        r"$J(\theta)=\frac{1}{2}\theta^2$" + "\n"
        + rf"Ruído: $\sigma={noise_std}$; {runs} execuções",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            alpha=0.85,
            edgecolor="0.8"
        )
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir / "03_convergencia_sgd.png"
    )


# ---------------------------------------------------------
# 4. Export all figures to a single PDF
# ---------------------------------------------------------

def export_pdf(output_dir, pdf_name):
    """Combine all PNG figures into a single PDF."""

    image_names = [
        "01_trajetoria_gradiente.png",
        "02_condicionamento.png",
        "03_convergencia_sgd.png"
    ]

    pdf_path = output_dir / pdf_name

    with PdfPages(pdf_path) as pdf:

        for image_name in image_names:

            image_path = output_dir / image_name

            image = plt.imread(image_path)

            fig, ax = plt.subplots(figsize=(11.7, 8.3))

            ax.imshow(image)
            ax.axis("off")

            fig.tight_layout()

            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(f"PDF gerado: {pdf_path}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Geração de visualizações para gradiente "
            "descendente e SGD."
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Diretório para salvar as figuras."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Semente aleatória para os experimentos."
    )

    args = parser.parse_args()

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    configure_plot()

    print("Gerando trajetória do gradiente descendente...")
    plot_gradient_trajectory(args.output)

    print("Gerando comparação de condicionamento...")
    plot_conditioning(args.output)

    print("Gerando convergência estocástica...")
    plot_sgd_convergence(args.output, seed=args.seed)

    print("Exportando figuras para PDF...")
    export_pdf(
        args.output,
        "visualizacoes_sgd.pdf"
    )

    print("\nProcessamento concluído!")
    print(f"Arquivos salvos em: {args.output.resolve()}")


if __name__ == "__main__":
    main()
