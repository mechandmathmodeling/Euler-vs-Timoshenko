import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Euler vs Timoshenko", layout="wide")
st.title("Euler–Bernoulli vs Timoshenko Beam")

# ---------------- Inputs (lengths in mm, forces in N, E in GPa) ----------------
st.sidebar.header("1. Cross-section")
shape = st.sidebar.radio("Shape", ["Rectangle", "Circle"], horizontal=True)
if shape == "Rectangle":
    b = st.sidebar.number_input("Width b (mm)", 1.0, 1000.0, 400.0, 1.0) / 1000
    h = st.sidebar.number_input("Height h (mm)", 1.0, 1000.0, 600.0, 1.0) / 1000
    I, A, kappa = b * h**3 / 12, b * h, 5 / 6
else:
    d = st.sidebar.number_input("Diameter d (mm)", 1.0, 1000.0, 500.0, 1.0) / 1000
    I, A, kappa = np.pi * d**4 / 64, np.pi * d**2 / 4, 9 / 10

st.sidebar.header("2. Material")
E = st.sidebar.number_input("Young's modulus E (GPa)", 1.0, 1000.0, 200.0, 5.0) * 1e9
nu = st.sidebar.number_input("Poisson's ratio ν", 0.0, 0.49, 0.30, 0.01)
G = E / (2 * (1 + nu))

st.sidebar.header("3. Beam & load")
support = st.sidebar.selectbox("Support", ["Cantilever", "Simply supported"])
loadtype = st.sidebar.selectbox("Load", ["Point load", "Uniform load"])
L = st.sidebar.number_input("Span L (mm)", 10.0, 100000.0, 1000.0, 1.0) / 1000
if loadtype == "Point load":
    ld = "Point"
    F = st.sidebar.number_input("Point load P (N)", 0.0, 1e7, 200000.0, 1.0)
else:
    ld = "Uniform"
    F = st.sidebar.number_input("Uniform load q (N/mm)", 0.0, 1e5, 2000.0, 0.1) * 1000  # -> N/m


# ---------------- Closed-form deflections ----------------
def w_euler(x, sup, ld, L, EI, F):
    """Bending-only deflection (Euler-Bernoulli). Positive = downward."""
    if sup == "Cantilever":
        if ld == "Point":
            return F * x**2 * (3 * L - x) / (6 * EI)
        return F * x**2 * (6 * L**2 - 4 * L * x + x**2) / (24 * EI)
    if ld == "Point":
        s = np.minimum(x, L - x)
        return F * s * (3 * L**2 - 4 * s**2) / (48 * EI)
    return F * x * (L**3 - 2 * L * x**2 + x**3) / (24 * EI)


def w_shear(x, sup, ld, L, kGA, F):
    """Extra deflection from shear: integral of V(x)/(kGA)."""
    if sup == "Cantilever":
        if ld == "Point":
            return F * x / kGA
        return F * (L * x - x**2 / 2) / kGA
    if ld == "Point":
        return F * np.minimum(x, L - x) / (2 * kGA)
    return F * x * (L - x) / (2 * kGA)


# ---------------- Derived quantities ----------------
EI, kGA = E * I, kappa * G * A
r = np.sqrt(I / A)                      # radius of gyration
lam = L / r                             # slenderness L/r
alpha = EI / (kGA * L**2)               # shear-to-bending group
C = {("Cantilever", "Point"): 3, ("Cantilever", "Uniform"): 4,
     ("Simply supported", "Point"): 12, ("Simply supported", "Uniform"): 9.6}[(support, ld)]

x = np.linspace(0, L, 401)              # index 200 = midspan
wE = w_euler(x, support, ld, L, EI, F)
wS = w_shear(x, support, ld, L, kGA, F)
wT = wE + wS
k = -1 if support == "Cantilever" else 200
dE, dT = wE[k], wT[k]
pct = 100 * C * alpha                   # exact: (dT - dE)/dE * 100

tab1, tab2 = st.tabs(["Simulator", "Theory"])

with tab1:
    where = "tip" if support == "Cantilever" else "midspan"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Euler–Bernoulli ({where})", f"{dE * 1e3:.4g} mm")
    m2.metric(f"Timoshenko ({where})", f"{dT * 1e3:.4g} mm")
    m3.metric("Extra from shear", f"{pct:.2f} %")
    m4.metric("Slenderness L/r", f"{lam:.1f}")
    st.caption(f"EI = {EI:.3e} N·m²   κGA = {kGA:.3e} N   α = EI/(κGAL²) = {alpha:.4f}")

    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots(figsize=(7, 3.8))
        ax1.plot(x * 1e3, wE * 1e3, lw=2, label="Euler–Bernoulli")
        ax1.plot(x * 1e3, wT * 1e3, "--", lw=2, label="Timoshenko")
        ax1.invert_yaxis()
        ax1.set_xlabel("x (mm)")
        ax1.set_ylabel("deflection (mm, downward +)")
        ax1.set_title("Deflected shape")
        ax1.grid(alpha=0.3)
        ax1.legend()
        st.pyplot(fig1)
    with c2:
        lam_grid = np.logspace(np.log10(3), np.log10(200), 300)
        shear_pct = 100 * C * (E / (kappa * G)) / lam_grid**2
        fig2, ax2 = plt.subplots(figsize=(7, 3.8))
        ax2.loglog(lam_grid, shear_pct, lw=2)
        ax2.plot(lam, pct, "ro", ms=9, label="your beam")
        ax2.axhline(5, ls=":", color="gray")
        ax2.set_xlabel("slenderness L/r")
        ax2.set_ylabel("shear share of deflection (%)")
        ax2.set_title("When does shear matter?")
        ax2.grid(alpha=0.3, which="both")
        ax2.legend()
        st.pyplot(fig2)

    st.info("Timoshenko is always at least as flexible as Euler. The gap grows as the beam gets "
            "shorter and deeper (smaller L/r). The dotted line marks 5 %.")

with tab2:
    st.markdown(r"""
## The picture
Hold a ruler at one end and push the other. It sags for two reasons. The fibers on top get squeezed and the bottom stretches: that is **bending**. The layers also slide past each other like a deck of cards: that is **shear**. Euler–Bernoulli counts only bending. Timoshenko counts both.

## Step 1: Euler–Bernoulli (rigid slices)
Assume plane cross-sections stay plane and stay **perpendicular** to the midline. Let $w(x)$ be the downward deflection.

- Curvature: $w''$
- Strain at height $z$: $\varepsilon=-z\,w''$, and Hooke's law gives $\sigma=E\varepsilon$
- Moment: $M=\int \sigma(-z)\,dA = EI\,w''$, where $I=\int z^2\,dA$
- Slice equilibrium: $\dfrac{dM}{dx}=V,\qquad \dfrac{dV}{dx}=q$
- Combine: $EI\,w''''=q$

**Example: cantilever, tip load $P$.** The moment is $M(x)=P(L-x)$, so $EI\,w''=P(L-x)$. Integrate twice with $w(0)=w'(0)=0$:
$$w(x)=\frac{Px^2(3L-x)}{6EI},\qquad w_{tip}=\frac{PL^3}{3EI}$$

## Step 2: Timoshenko (slices may tilt)
Now let the section rotate by $\varphi(x)$ without staying perpendicular. The mismatch between the slope and the rotation is the **shear angle**:
$$\gamma=w'-\varphi,\qquad V=\kappa GA\,\gamma,\qquad M=EI\,\varphi'$$
Here $G=\dfrac{E}{2(1+\nu)}$. The factor $\kappa$ ($5/6$ for a rectangle, $9/10$ for a circle) corrects for the fact that real shear stress is not uniform across the section.

Rearranging $V=\kappa GA\gamma$ gives
$$w'=\varphi+\frac{V}{\kappa GA}$$
**Total slope = bending slope + shear slope.** Integrating,
$$w(x)=w_b(x)+w_s(x),\qquad w_s'(x)=\frac{V(x)}{\kappa GA}$$
The bending part is the Euler curve, and shear adds a piece on top.

Eliminating $\varphi$ and $M$ gives the full governing equation:
$$EI\,w''''=q+\frac{EI}{\kappa GA}\,q''$$
Check: as $\kappa GA\to\infty$, the shear angle goes to zero and you recover Euler.

**Example: same cantilever.** Here $V=P$ is constant, so $w_s=\dfrac{Px}{\kappa GA}$, and
$$w_{tip}^{T}=\frac{PL^3}{3EI}+\frac{PL}{\kappa GA}$$

## Step 3: The four cases in the app
The shear part is always $\int V/\kappa GA\,dx$. Its boundary conditions happen to be satisfied automatically in these four cases.

| Case | Euler (bending) | Shear extra | Timoshenko / Euler |
|---|---|---|---|
| Cantilever, tip $P$ | $\dfrac{PL^3}{3EI}$ | $\dfrac{PL}{\kappa GA}$ | $1+3\alpha$ |
| Cantilever, uniform $q$ | $\dfrac{qL^4}{8EI}$ | $\dfrac{qL^2}{2\kappa GA}$ | $1+4\alpha$ |
| Simply supported, center $P$ | $\dfrac{PL^3}{48EI}$ | $\dfrac{PL}{4\kappa GA}$ | $1+12\alpha$ |
| Simply supported, uniform $q$ | $\dfrac{5qL^4}{384EI}$ | $\dfrac{qL^2}{8\kappa GA}$ | $1+9.6\alpha$ |

## Step 4: The one number that decides it
$$\alpha=\frac{EI}{\kappa GA\,L^2}=\frac{E}{\kappa G}\left(\frac{r}{L}\right)^2=\frac{2(1+\nu)}{\kappa\,\lambda^2},\qquad r=\sqrt{\frac{I}{A}},\quad \lambda=\frac{L}{r}$$

Here $r$ is the radius of gyration. For a rectangle of depth $h$, $r=h/\sqrt{12}$. Long, slender beams have large $\lambda$ and tiny $\alpha$, so Euler is accurate. Short, deep beams have small $\lambda$ and large $\alpha$, so shear matters. As a rule of thumb, Euler is within a few percent for $\lambda\gtrsim 20$, and Timoshenko is needed for $\lambda\lesssim 10$.

**Limits of this model:** it is static, linear, and prismatic. $\kappa$ is an approximation. The closed forms cover only the four cases above.
""")
