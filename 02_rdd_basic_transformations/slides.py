import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

OUT_DIR = "slide_images"
os.makedirs(OUT_DIR, exist_ok=True)

NAVY = RGBColor(22, 48, 84)
TEAL = RGBColor(15, 118, 110)
DARK = RGBColor(40, 40, 45)
MUTED = RGBColor(100, 110, 125)
BG_LIGHT = RGBColor(246, 248, 252)


def make_diagram(kind, fname):
    path = os.path.join(OUT_DIR, fname)
    fig, ax = plt.subplots(figsize=(5.5, 4.0), dpi=180)
    if kind == "excess_risk":
        x = np.linspace(0.5, 5.0, 200)
        approx = 2.5 / (x ** 1.3)
        var = 0.14 * x
        total = approx + var
        ax.plot(x, approx, "--", label="Approximation Error²", color="#0f766e", lw=2)
        ax.plot(x, var, ":", label="Complexity(F) / n", color="#dc2626", lw=2)
        ax.plot(x, total, label="Total Excess Risk", color="#163054", lw=2.8)
        opt_i = np.argmin(total)
        ax.scatter([x[opt_i]], [total[opt_i]], color="#d97706", zorder=5, s=60)
        ax.annotate("Optimal (L, p_max, N)", (x[opt_i], total[opt_i]),
                    xytext=(x[opt_i] + 0.3, total[opt_i] + 0.35),
                    arrowprops=dict(arrowstyle="->", color="#444"), fontsize=9)
        ax.set_xlabel("Active Parameters N")
        ax.set_ylabel("Error")
        ax.set_title("Approximation vs. Complexity Trade-off")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    elif kind == "curse":
        n = np.logspace(2, 6, 100)
        r = 2.0
        curse = n ** (-2 * r / (2 * r + 50))
        manifold = n ** (-2 * r / (2 * r + 4))
        ax.loglog(n, curse, label="Ambient d=50: O(n^-2r/(2r+d))", color="#dc2626", lw=2.4)
        ax.loglog(n, manifold, label="Intrinsic q=4: O(n^-2r/(2r+q))", color="#0f766e", lw=2.4)
        ax.set_xlabel("Sample Size (n)")
        ax.set_ylabel("Excess Risk Rate")
        ax.set_title("Mitigating the Curse of Dimensionality")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, which="both")

    elif kind == "interpolation":
        cap = np.linspace(0.1, 4.0, 200)
        train = np.maximum(0, 0.8 * np.exp(-2.2 * cap) - 0.05)
        test = np.where(cap < 1.5, 0.35 + 0.35 * (cap - 0.8) ** 2,
                        0.52 - 0.25 * (1 - np.exp(-(cap - 1.5))))
        test[95:108] += 0.28 * np.exp(-((cap[95:108] - 1.5) / 0.15) ** 2)
        ax.plot(cap, train, "--", label="Training Loss", color="#0f766e", lw=2.2)
        ax.plot(cap, test, label="Test Risk (Double Descent)", color="#163054", lw=2.6)
        ax.axvline(1.5, color="#999", ls=":", label="Interpolation Threshold")
        ax.set_xlabel("Model Overparametrization (Width M)")
        ax.set_ylabel("Loss / Risk")
        ax.set_title("Overparametrization & Benign Interpolation")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    elif kind == "spectral":
        k = np.arange(1, 25)
        mu = 1.0 / (k ** 1.6)
        ax.semilogy(k, mu, "o-", color="#163054", lw=2, ms=4)
        ax.axvspan(1, 7, color="#d1fae5", alpha=0.5, label="Low-freq (learned fast)")
        ax.axvspan(8, 24, color="#fee2e2", alpha=0.45, label="High-freq (learned slow)")
        ax.set_xlabel("Eigenmode Index k")
        ax.set_ylabel("NTK Eigenvalue μ_k (log)")
        ax.set_title("Spectral Bias in NTK Regime")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    elif kind == "ecdf":
        rng = np.random.default_rng(42)
        data = np.sort(rng.normal(73, 5, 45))
        y = np.arange(1, len(data) + 1) / len(data)
        ax.step(data, y, where="post", color="#163054", lw=2.2, label="ECDF Fn(x)")
        ax.hist(data, bins=8, density=True, alpha=0.35, color="#38bdf8", edgecolor="black", label="Histogram")
        ax.set_title("Type-Adapted Plots: Histogram & ECDF")
        ax.set_xlabel("Observation x")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)

    elif kind == "conformal":
        rng = np.random.default_rng(7)
        losses = np.sort(rng.gamma(2.2, 0.35, 20))
        q = np.quantile(losses, 0.85)
        colors = ["#0f766e" if v < q else "#dc2626" for v in losses]
        ax.bar(range(1, 21), losses, color=colors, edgecolor="black", lw=0.6)
        ax.axhline(q, color="#163054", ls="--", lw=2, label="Threshold τ̂ = Q_(1-α)(1+1/n)")
        ax.set_xlabel("Sorted Calibration Rank i = 1..n")
        ax.set_ylabel("Loss l(X_i, Y_i)")
        ax.set_title("Conformal Abstention Threshold (α = 0.15)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2, axis="y")

    elif kind == "sde":
        t = np.linspace(0, 1, 100)
        rng = np.random.default_rng(1)
        for s0 in [-1.5, 0.0, 1.5]:
            for _ in range(4):
                traj = s0 * np.exp(-2.2 * t) + np.cumsum(rng.normal(0, 0.06, 100))
                ax.plot(t, traj, color="#0f766e", alpha=0.65, lw=1.4)
        ax.annotate("Forward SDE: Data -> Noise", xy=(0.85, 1.8), xytext=(0.15, 1.8),
                    arrowprops=dict(arrowstyle="->", lw=2, color="#163054"), fontsize=9, fontweight="bold")
        ax.annotate("Reverse SDE: Noise -> Data (via S_θ)", xy=(0.15, -1.8), xytext=(0.55, -1.8),
                    arrowprops=dict(arrowstyle="->", lw=2, color="#dc2626"), fontsize=9, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(-2.3, 2.3)
        ax.set_xlabel("Diffusion Time t ∈ [0, T]")
        ax.set_title("Score-Based Diffusion Forward & Reverse Trajectories")
        ax.grid(alpha=0.2)

    else:
        # Clean conceptual block diagram for remaining slides
        ax.axis("off")
        labels = kind if isinstance(kind, list) else ["Input / Data", "Statistical Model", "Theoretical Guarantee"]
        xs = np.linspace(0.08, 0.68, len(labels))
        colors = ["#163054", "#0f766e", "#b45309", "#4338ca"]
        for idx, (lbl, xpos) in enumerate(zip(labels, xs)):
            box = FancyBboxPatch((xpos, 0.35), 0.24, 0.30, boxstyle="round,pad=0.03",
                                 fc=colors[idx % len(colors)], ec="none")
            ax.add_patch(box)
            ax.text(xpos + 0.12, 0.50, lbl, ha="center", va="center",
                    color="white", fontsize=9, fontweight="bold", wrap=True)
            if idx < len(labels) - 1:
                ax.annotate("", xy=(xs[idx + 1] - 0.01, 0.50), xytext=(xpos + 0.25, 0.50),
                            arrowprops=dict(arrowstyle="->", lw=2.2, color="#333"))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)
    return path


SLIDES = [
    ("From Data Foundations to Generative AI:\nA Statistical Perspective",
     "Synthesizing Theory, Training Dynamics, and Reliability Guarantees\n\nPhD Statistics Agent | Statistics Conference\nSources: Suh & Cheng (2025), Dobriban (2025), Chaudhary et al. (2024), Botev et al. (2026)",
     [], ["Data\nFoundations", "Deep Learning\nTheory", "Reliable\nGenAI"]),
    ("Conference Roadmap",
     "Four Bridges Between Classical Statistics and Modern AI",
     ["Act I (Slides 3–7): Data foundations, visualization, modern tools & ethics.",
      "Act II (Slides 8–11): Approximation theory—beating linear estimators & d-curse.",
      "Act III (Slides 12–15): Training dynamics—NTK, Mean-Field & feature learning.",
      "Act IV–V (Slides 16–26): GANs, Diffusion, ICL & statistical GenAI wrappers."],
     ["Act I:\nData", "Act II:\nApprox.", "Act III:\nDynamics", "Act IV–V:\nGenAI"]),
    ("Classical vs. Modern Statistical Analysis",
     "Why Classical Tools Struggle at Modern Scale",
     ["Classical: Hypothesis testing, regression, time series—great for small structured data.",
      "Modern Reality: High-dimensional, unstructured, nonlinear datasets break old assumptions.",
      "New Paradigm: ML, DL, Bayesian methods & networks complement classical statistics.",
      "Trade-off: Higher predictive power vs. compute cost and lower interpretability."],
     ["Small &\nStructured", "Big &\nNonlinear", "Hybrid\nStatistics"]),
    ("Structuring Data & Feature Types",
     "Correct Variable Typing Drives Valid Statistical Analysis",
     ["Standard Table: Units as rows; IDs, design variables & measurements as columns.",
      "Quantitative: Numerical meaning—continuous (height) or discrete (counts).",
      "Qualitative (Categorical): Fixed labels; if averaging makes no sense, it is categorical.",
      "Pitfall: Integer-coded categories (1=Male, 2=Female) must be recoded before modeling."],
     ["Quantitative\n(Cont./Disc.)", "Qualitative\n(Factors)", "Valid\nAnalysis"]),
    ("Type-Adapted Summaries & Visualization",
     "Match Every Plot and Statistic to Its Variable Type",
     ["Qualitative: Frequency tables (value_counts), crosstab & barplots.",
      "Quantitative: Mean, quantiles/IQR, sample variance s²; boxplots, histograms & ECDFs.",
      "ECDF Fn(x) = (1/n) Σ 1{x_i ≤ x} tracks empirical distribution without binning bias.",
      "Bivariate: Two-way barplots, scatterplots + trend lines, notched boxplots."],
     "ecdf"),
    ("Modern Toolkit: ML, Bayes, Networks & Big Data",
     "Expanding the Statistician's Analytical Arsenal",
     ["ML & DL: Random Forests, SVMs, CNNs, RNNs/LSTMs for prediction & clustering.",
      "Bayesian Inference: Priors + MCMC give credible intervals ideal for small samples.",
      "Network Analysis: Centrality & community detection in social, gene & disease graphs.",
      "Big Data (3 Vs): Volume, Velocity & Variety handled via Hadoop, NoSQL & cloud."],
     ["ML / DL", "Bayesian\nMCMC", "Network\nMetrics", "Big Data\nCloud"]),
    ("Reproducibility & Ethics in Statistical Practice",
     "Rigor Requires Transparency, Fair Models, and Privacy",
     ["Reproducibility: R Markdown, Jupyter & GitHub ensure verifiable workflows.",
      "Data Privacy: Safeguard sensitive records legally and via differential privacy.",
      "Bias & Fairness: Audit ML pipelines to prevent unequal treatment.",
      "Transparency: Publicly document methods and assumptions for accountability."],
     ["Data\nPrivacy", "Bias &\nFairness", "Reproducible\nScience"]),
    ("Why Deep Learning Theory Matters for Statistics",
     "Replacing 'Art and Myth' with Mathematical Principles",
     ["Unified Framework: Distills complex architectures (e.g., Transformers) into core math.",
      "Fair Comparison: Explains when neural nets outperform wavelets, splines & kernels.",
      "Hyperparameter Guidance: Depth should scale as O(log n) for compositional targets."],
     ["Complex\nNets", "Statistical\nTheory", "Practical\nScaling"]),
    ("Network Complexity & Excess Risk Decomposition",
     "Balancing Model Expressivity Against Overfitting",
     ["Fully connected net complexity measured by depth L, max width p_max & nonzeros N.",
      "ERM estimator f̂_n minimizes empirical squared error over sparse network class F.",
      "Excess Risk ≤ Complexity(F)/n + (Approximation Error)².",
      "VC-dimension, pseudodimension & covering numbers scale linearly in N."],
     "excess_risk"),
    ("Sparse Deep ReLU Networks vs. Linear Estimators",
     "Adaptivity to Spikes, Nonsmoothness, and Geometry",
     ["Linear Estimators (kernels, splines, wavelets) are linear in y and miss local shapes.",
      "Besov & Piecewise Smooth Targets: Sparse ReLU nets capture spikes & jumps.",
      "Compositional Functions: Deep nets exploit hierarchical structure (Schmidt-Hieber 2020).",
      "Low-Dim Geometry: Nets adapt naturally to manifolds & nonsmooth fractal sets."],
     ["Besov\nSpikes", "Nonconvex\nTargets", "Manifolds &\nFractals"]),
    ("Escaping the Curse of Dimensionality",
     "Explaining Empirical Success on High-Dimensional Data",
     ["Classical Minimax Rate: O(n^{-2r/(2r+d)}) is prohibitively slow for large d.",
      "Escape Routes: Mixed-Besov/Korobov spaces, structural targets, or low intrinsic dim q ≪ d.",
      "Spherical Domains: Curse avoided when smoothness grows as r = O(d) (Suh et al. 2022).",
      "Open Gap: Practice uses dense nets without explicit sparsity—relying on implicit bias."],
     "curse"),
    ("The Training Dynamics & Nonconvexity Puzzle",
     "How Gradient Descent Finds Generalizing Interpolators",
     ["Approximation theory assumes global ERM minimizers are obtainable despite nonconvexity.",
      "Interpolation Paradox: Overparametrized nets fit noisy data (loss=0) yet generalize well.",
      "Shallow Net Setup: f_W(x) = (α/M) Σ a_r σ(w_r^T x) trained by GD / SGD / Noisy GD.",
      "Two Regimes: NTK scaling (α = √M) vs. Mean-Field scaling (α = 1)."],
     "interpolation"),
    ("Neural Tangent Kernel (NTK) Regime (α = √M)",
     "Infinite-Width Networks Behave Like Kernel Regression",
     ["Lazy Training: Weights stay within O(1/√M) of initialization, enabling linearization.",
      "Linear Convergence: Training loss decays geometrically controlled by λ_min(K^∞).",
      "Spectral Bias: GD learns low-frequency (large-eigenvalue) components much faster.",
      "Noisy Generalization: With l2-regularization, GD/SGD attain minimax RKHS rates."],
     "spectral"),
    ("Mean-Field (MF) Regime (α = 1)",
     "Modeling Weights as Interacting Particles in a Force Field",
     ["Particle View: Weights θ_r = (a_r, w_r) act as gas particles; limit M→∞ gives an integral.",
      "Nonlinear PDE: One-pass SGD density ρ_t evolves via ∂_t ρ_t = ∇·(ρ_t ∇Ψ(θ; ρ_t)).",
      "Dimension-Free Bounds: Mei et al. (2019) remove ambient dimension d from MF error.",
      "True Feature Learning: Weights move Ω(η²) away from initialization, adapting to data."],
     ["Init\nParticles", "Nonlinear\nPDE Flow", "Learned\nFeatures"]),
    ("NTK vs. Mean-Field & Beyond Kernel Limits",
     "Closing the Gap Between Theory and Real Neural Networks",
     ["Kernel Limitations: Finite-width & multi-layer nets beat NTK on spiked/parity tasks.",
      "NTK vs. MF: NTK has finite-time bounds but no feature learning; MF flips this.",
      "Unifying Scaling: Yang & Hu (2022) identify scales for infinite-width feature learning.",
      "Ultimate Goal: Theory for deep, finite-width networks trained via GD (Ba et al. 2022, 2024)."],
     ["NTK\n(Lazy)", "Unified\nScaling", "Deep Finite\nFeature Learning"]),
    ("Generative Adversarial Networks (GANs)",
     "Distribution Learning as a Minimax Game Over Metrics",
     ["Generator maps noise Z~π to μ; discriminator maximizes discrepancy vs. target ν.",
      "IPM Framework: Covers Wasserstein-1 (1-Lipschitz), TV (indicators) & NN distance.",
      "Generalization (Arora et al. 2017): Fails in W1, but succeeds in NN distance at Õ(p log L / ε²).",
      "Limitations: Depends on unknown Lipschitz constant L and ignores generator complexity."],
     ["Latent Z~π", "Generator\ng_θ(Z)", "Discriminator\nIPM(μ, ν)"]),
    ("Statistical Guarantees for GANs",
     "Beating the Curse of Dimensionality on Structured Data",
     ["Liang (2021): Deep invertible leaky-ReLU GANs achieve sharp TV rates when width = d.",
      "Chen et al. (2022b): Flexible ReLU GANs analyzed across three target scenarios:",
      "  1. Full-dim Hölder density: unavoidable d-curse; 2. q-dim linear subspace: Õ(n^{-1/(2+q)}).",
      "  3. Nonlinear K-mixture on [0,1]^d: rate O(d n^{-1/q}) is only linear in d."],
     ["Full d-Dim\n(Slow)", "q-Dim Linear\n(Fast)", "Nonlinear\nK-Mixture"]),
    ("Score-Based Diffusion Models",
     "Perturbing Data Into Noise, Then Reversing Time",
     ["Forward SDE: dx = f(x,t)dt + g(t)dW_t perturbs data smoothly toward prior π.",
      "Reverse SDE: Generates samples backward using score function ∇_x log p_t(x).",
      "Score Matching: Neural net S_θ(x(t), t) minimizes weighted L2 error vs. Gaussian transition.",
      "Practical Discretization: Solved via Euler–Maruyama or probability flow ODE."],
     "sde"),
    ("Theoretical Guarantees for Diffusion Models",
     "Two Core Questions: Sampling Error & Score Learning",
     ["Q1 (Sampling): Lee et al. (2023) & Chen et al. (2023b) prove polynomial TV/W2 convergence.",
      "Requires only Õ(L²d/ε²) steps under second-moment & Lipschitz-score assumptions.",
      "Q2 (Score Learning): Encoder–decoder nets adapt to low-dim subspaces (M. Chen et al. 2023).",
      "Oko et al. (2023): Sparse diffusion nets attain near-minimax rates in Besov spaces."],
     ["Score Net\nS_θ(x,t)", "Reverse SDE\nSampling", "Minimax\nDistribution Fit"]),
    ("In-Context Learning (ICL) in LLMs",
     "Transformers Act as Statisticians at Inference Time",
     ["Definition: Predict f(x_query) from prompt (x_1,f(x_1),...,x_k,f(x_k),x_query) with frozen weights.",
      "Empirical Discovery (Garg et al. 2022): Mimics OLS on linear tasks & Lasso on sparse tasks.",
      "Mechanism: Attention layers implement gradient descent; GD/flow finds global optima.",
      "Algorithm Selection (Bai et al. 2023): One Transformer dynamically picks OLS, Ridge, Lasso, or NN."],
     ["Prompt\nExamples", "Attention\n(Implicit GD)", "Dynamic\nEstimator"]),
    ("Why Generative AI Needs Statistical Wrappers",
     "Probabilistic Samplers Have No Default Reliability Guarantees",
     ["Stochastic Black Boxes: GenAI can hallucinate or err logically—even at temperature 0.",
      "Access Modes: Black-box (I/O only), Gray-box (probabilities p̂(Y|x)), White-box (weights).",
      "Statistical Wrappers: Lightweight post-hoc calibrators meeting explicit error budgets.",
      "Goal: Modify outputs, inputs, or internal settings with finite-sample guarantees."],
     ["Prompt x", "Black-Box\np̂(·|x)", "Statistical\nWrapper"]),
    ("Conformal Risk Control & Abstention",
     "Distribution-Free Guarantees Using Exchangeable Calibration Data",
     ["Strategy: Refuse to answer ('Sorry I cannot answer') when loss l(X, Y) > τ̂.",
      "Calibration Set: Collect n i.i.d. hold-out prompts D_n and compute losses l_i = l(X_i, Y_i).",
      "Exchangeability Guarantee: Setting τ̂ = Q_{(1-α)(1+1/n)} ensures Pr(l(X,Y) ≥ τ̂) ≤ α.",
      "Extensions: Claim-deletion for conformal factuality, RAG retrieval sets & early exit."],
     "conformal"),
    ("Uncertainty Quantification & Semantic Multiplicity",
     "Measuring Confidence When Many Wordings Mean the Same Thing",
     ["Epistemic vs. Aleatoric: Ambiguous prompt knowledge vs. irreducible randomness.",
      "Challenge 1 (Calibration): Raw p̂(y|x) ≠ true accuracy; needs re-calibration or rank-calibration.",
      "Challenge 2 (Semantic Multiplicity): '15 pages' and 'fifteen pages' split probability mass.",
      "Semantic Uncertainty: Sample K outputs, cluster by meaning via LLM, compute cluster entropy."],
     ["Sample K\nOutputs", "Semantic\nClustering", "Cluster\nEntropy"]),
    ("AI Evaluation as Statistical Inference",
     "Principled Benchmarking Under Leakage, Cost, and Small n",
     ["Challenges: Training-set leakage, costly queries, ambiguous reasoning, small n (6 IMO/yr).",
      "Formulation: Inference on task risk θ = E[l(X, Y*, Y)] or two-model gap Δ.",
      "Small-Sample Fixes: Use Bayesian CIs instead of CLT for n ≤ 100 (Bowyer et al. 2025).",
      "Efficiency: Item Response Theory (IRT) & hybrid synthetic+human labels cut eval cost."],
     ["Small Test\nData D_n", "IRT / Bayes /\nHybrid PPI", "Valid CIs &\nRankings"]),
    ("Interventions, Steering & Causal Mediation",
     "Opening the Black Box with Experimental Design and Causality",
     ["Interventions & Probing: Perturb x→x' or fit linear probes on activations e(x).",
      "Steering Vectors: Add scaled concept difference e' = e(x) + λ(e(x') - e(x)) at inference.",
      "Causal Mediation: Split total effect into Natural Direct Effect (bypassing e) and",
      "  Natural Indirect Effect (flowing via mediator e), localizing bias & factual recall."],
     ["Input x→x'", "Mediator\ne(x)→e(x')", "Output\no(x)→o(x')"]),
    ("Emerging Frontiers & Synthesis",
     "Where Statistics, Generative AI, and Architecture Design Meet Next",
     ["Generative Data Science: Rigorous metrics for synthetic data fidelity, utility & privacy.",
      "Kolmogorov–Arnold Networks (KANs): Spline-based nets needing faster training & theory.",
      "Technology Convergence: Integrating AI, IoT streams & quantum computing.",
      "Core Message: Statistical theory and wrappers turn black-box AI into reliable science."],
     ["Synthetic\nData Science", "KANs &\nNew Nets", "Trustworthy\nAI"]),
    ("Bibliography (Part 1: Foundations & Deep Learning Theory)",
     "Core Surveys, Textbooks & Approximation/Optimization References",
     ["• Botev, Kroese, & Taimre (2026). Data Science & Machine Learning (2nd ed.). CRC Press.",
      "• Chaudhary, Singh, & Singh (2024). J. Sci. Innov. Nat. Earth, 4(4), 24–29.",
      "• Suh & Cheng (2025). Annu. Rev. Stat. Appl., 12, 177–207.",
      "• Approx.: Donoho & Johnstone (1998); Suzuki (2018); Imaizumi & Fukumizu (2019); Schmidt-Hieber (2020); Nakada & Imaizumi (2020); Chen et al. (2022a); Suh et al. (2022).",
      "• Dynamics: Zhang et al. (2021); Jacot et al. (2018); Du et al. (2018); Cao et al. (2020); Nitanda & Suzuki (2020); Hu et al. (2021); Mei et al. (2018b, 2019); Yang & Hu (2022); Ba et al. (2022, 2024)."],
     ["Foundations", "Approx.\nTheory", "Training\nDynamics"]),
    ("Bibliography (Part 2: Generative Models & Reliable GenAI)",
     "Generative Modeling Theory & Statistical Methods in GenAI",
     ["• Dobriban, E. (2025). Statistical Methods in Generative AI. Annu. Rev. Stat. Appl. (arXiv:2509.07054).",
      "• GANs & Diffusion: Arora et al. (2017); Liang (2021); Chen et al. (2022b); Song et al. (2020); De Bortoli (2023); Lee et al. (2022, 2023); Chen et al. (2023b); Oko et al. (2023).",
      "• ICL & KANs: Garg et al. (2022); Zhang et al. (2023); Huang et al. (2023); Chen et al. (2024); Bai et al. (2023); Liu et al. (2024).",
      "• Wrappers, UQ, Eval & Causality: Vovk et al. (2005); Mohri & Hashimoto (2024); Farquhar et al. (2024); Kuhn et al. (2023); Huang et al. (2024); Bowyer et al. (2025); Polo et al. (2024); Boyeau et al. (2024); Vig et al. (2020); Meng et al. (2022)."],
     ["GenAI\nTheory", "Conformal &\nUQ", "Eval &\nCausality"]),
]


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    for idx, (title, subtitle, bullets, visual) in enumerate(SLIDES, start=1):
        slide = prs.slides.add_slide(blank)
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = BG_LIGHT

        # Top accent bar
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.18))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY if idx != 1 else TEAL
        bar.line.fill.background()

        # Title
        tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(1.1))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(34 if idx == 1 else 26)
        p.font.bold = True
        p.font.color.rgb = NAVY

        # Subtitle
        sb = slide.shapes.add_textbox(Inches(0.6), Inches(1.35 if idx != 1 else 1.85), Inches(12.1), Inches(1.2))
        stf = sb.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(18 if idx == 1 else 16)
        sp.font.color.rgb = TEAL if idx != 1 else DARK

        # Bullets (left column)
        if bullets:
            bb = slide.shapes.add_textbox(Inches(0.6), Inches(2.05), Inches(6.5), Inches(4.7))
            btf = bb.text_frame
            btf.word_wrap = True
            for b_i, line in enumerate(bullets):
                bp = btf.paragraphs[0] if b_i == 0 else btf.add_paragraph()
                bp.text = line if line.startswith("•") else f"• {line}"
                bp.font.size = Pt(13 if idx >= 27 else 15)
                bp.font.color.rgb = DARK
                bp.space_after = Pt(10)

        # Visual image (right column or lower-right on title)
        img_path = make_diagram(visual, f"slide_{idx:02d}.png")
        left = Inches(7.35) if bullets else Inches(3.8)
        top = Inches(2.05) if bullets else Inches(3.75)
        width = Inches(5.4) if bullets else Inches(5.7)
        slide.shapes.add_picture(img_path, left, top, width=width)

        # Footer
        fb = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12.1), Inches(0.35))
        fp = fb.text_frame.paragraphs[0]
        fp.text = f"Statistical Theory & Methods for Deep Learning and Generative AI  |  Slide {idx} / {len(SLIDES)}"
        fp.font.size = Pt(10)
        fp.font.color.rgb = MUTED
        fp.alignment = PP_ALIGN.RIGHT

    prs.save("Stats_Conference_Deck.pptx")
    print(f"Saved Stats_Conference_Deck.pptx with {len(SLIDES)} slides.")


if __name__ == "__main__":
    build_presentation()