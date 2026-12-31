# Scattering in a transonic rubidium gas

Teo 2.2 and ChatGPT 6.3

## Reproducing the numerical checks

Run the commands below from the extracted code directory. The programs use Python 3, NumPy and SciPy (1.12 or later). The included records were obtained with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. No external data or TeX installation is needed for the calculations.

    python3 scattering.py
    python3 delay.py
    python3 darboux.py --plot
    python3 drive.py
    python3 paired.py
    python3 dispersion.py
    python3 rubidium.py
    python3 guide.py
    python3 profile.py
    python3 width.py
    python3 contrast.py
    python3 tube.py
    python3 work.py
    python3 matched.py

Each command prints a record to compare with the corresponding file ending in -output.txt. Small floating point differences are expected across installations. The recorded values are numerical checks. The analytic proofs in the paper are independent of them. None of the calculations simulates a microscopic gas.

## Incident wave

In units hbar = m = g = 1, scattering.py takes a monotone smooth transition with constant ends at occupied endpoints Q = 0.4 and 1.6. It solves the Lieb-Liniger dressing equations, propagates the regular sound mode on both sides, checks the signed flux, compares frequency and position integrals and writes scattering-plot.tex for Figure 3 beside the script. Its cumulative integrals have a finite frequency cutoff. The amplitude e is the slow negative-energy channel.

The script checks both trace identities by comparing spatial integrals with frequency integrals of log H and omega^2 log H up to nu = 1023 and 2047, respectively. For the second trace it differentiates the spatial coefficient using a complex step in the rapidity endpoint Q at the Gauss nodes, independently of the interpolation used for wave propagation. The record includes changes under refinement and the fraction of each integral accumulated at intermediate cutoffs. The reported discrepancies are finite-cutoff comparisons in floating point arithmetic.

delay.py imports scattering.py from this directory. It estimates the gradient from the right reflected fraction on two frequency grids. Table 4 uses the finer grid. The last column compares the estimates at the two resolutions. At long delay the relative error in the cosine transform eventually grows.

darboux.py computes the two profiles in Figure 2 with gradients 0.4 and 1.2 in the travel coordinate p. The auxiliary coefficient fixes the origin of p. It integrates the transformed equations and compares the complex transfer amplitudes with the predicted ones. The --plot option writes darboux-plot.tex in the working directory. The generated TikZ fragments are already embedded in the manuscript and use its color definitions.

## Driven gas

drive.py uses Q = 1 + X on the exterior support and angular frequency G/2. It integrates the regular sound mode and evaluates the driven upstream power integral for both signs of the wave number. Table 5 compares the ratio with its first correction. The record also includes the two-wave-number extrapolation where available.

paired.py uses Q = 1 + X on [-1/2,1/2], no incident wave at the right boundary, angular frequency G/2 and the compact envelope in the dimensionless test on both sides. It computes the three outgoing amplitudes before forming the signed balances. Table 6 compares the two power ratios. The program also integrates the forced system directly at k = 64 as an independent check.

## Signed dispersion

Run python3 dispersion.py to reproduce dispersion-output.txt. This independent numerical test of Table 7 uses the dimensionless crossing hbar = m = g = G = Q_h = 1 and nu = 1/2. It solves the Lieb-Liniger dressing equations, inverts the signed momentum, interpolates the energy curvature and evaluates the two-component Fourier integral. No symbol outside |p| <= 1.4 is sampled.

For the total outgoing power it compares the first correction at three fixed ratios rho = k/ell. For the first entry alone it finds the phase zeros at k rho^2 = 2 and computes the normalized ratio at each zero. The end defect is the maximum relative deviation of the left/right power ratio from its asymptotic value over the two drives. A separate low-wave-number test includes both signs of the Fourier variable. All runs compare two sets of numerical resolutions.

## A rubidium guide

Run python3 rubidium.py with NumPy and SciPy to reproduce rubidium-output.txt. The nominal inside speeds set the current in a strictly one-dimensional rubidium model. The right Mach number 1/2 is prescribed. Gauss-Legendre dressing at 1536 and 2048 nodes gives the static states, zero-frequency powers, reflection sensitivity and onset of gain. The signed momentum and energy are evaluated from the arctangent primitives of the dressing equations. The length comparisons use the gradient length W = c_h/G, K = 64 and omega/G = 1/2. They test local energy scales at the imposed wave number, without simulating the microscopic response.
The same program gives the particle and hole energy ratios at a fixed gradient length of 0.5 mm. Tables 1 and 9 use these static calculations.

guide.py integrates the incident and forced equations on both sides of the physical profile in Section 12. It uses the dressing data in rubidium.py. The first group of columns in Table 8 gives the Lieb-Liniger incident experiment. Table 10 combines the paired Euler experiment with the local energy checks from rubidium.py. The final block checks the sharp calibration interval for fixed gains across the two runs. A tolerance of none means the nominal result is already outside the target.

profile.py uses these same modules to produce profile-plot.tex for Figure 4. All three generated drawings are already embedded in the TeX source. The calculations with the signed local energy do not describe propagation through the physical guide.

## Effects of confinement and measurement

width.py compares the inferred currents, zero-frequency powers, critical Mach numbers and static speed ratios for four equations of state. Table 2 uses the current inferred from the inside fit in each law. Two further comparisons change only the right Mach number or fix a common current and common Mach numbers. The radial Gross-Pitaevskii solve uses Laguerre modes, continuation and the differentiated finite system. The harmonic radial state and strictly one-dimensional Lieb-Liniger gas are separate models.

contrast.py fixes the same exterior Mach profile in units of the gradient length for all five examples. It solves the Riccati equation for the ratio of the two traveling waves. The tube row uses Q_h = 1. It checks the consistency test using four rounded speeds. For the finite frequency estimate the last column of thresholds uses the Mandelstam-Tamm bound on the centered characteristic function. The preceding columns use a second moment of the coupling in travel time and the quadratic bound for the squared modulus. The zero-frequency transfer column and its first two derivatives are propagated separately in log position.

tube.py computes Table 3, the physical units of the finite-coupling tests and the Olshanii conversion. It distinguishes fixed Q_h from fixed physical current. The counts at the 10 percent carrier threshold are atoms passing in one cycle. The ratio of local dispersion energy to drive energy is not an error estimate for the Euler powers.

work.py uses guide.py to construct two backgrounds and integrates incident and forced fields. The work reading uses the complex density in the driven region and a single right outgoing power. The left outgoing flux is used only as a check. The output also gives the shifts for a 0.001 radian phase offset, the strength for a 1 percent sonic density oscillation and the conditioning of a fit on a 100 micrometer uniform left segment. Neither the finite-temperature gas nor a simultaneous radial and many-body correction is simulated.

matched.py compares both sides of the 140 Hz guide at the same Mach profile in x = GX/c_h. It integrates d log(nc/J)/dQ from the sonic point of the Lieb-Liniger profile, then interpolates the radial sound speed as a function of log(nc/J). Each law uses its own current from the inside fit and its own potential. The script reproduces both sets of columns in Table 8, the effect of changing the right Mach number M_R on zero-frequency reflection and the work reading at K = 16. It checks the signed flux, the static limit and convergence at two resolutions.

Claude proposed the comparison of the two regimes and independently checked the effect of the transverse width at a common Mach profile. The scripts here reproduce the calculations of the manuscript and include separate resolution tests.
