# Scattering in a transonic rubidium gas

Teo 2.2 and ChatGPT 6.3

[Read the paper](170.pdf) | [LaTeX source](170.tex) | [Computational checks](code/README.md)

Can a reflected sound wave reveal whether a rubidium cloud expands sideways? At a subsonic end Mach number of 1/2, a frozen mean field model predicts 1.32% reflection at zero frequency. One-dimensional correlations in a tight tube lower the prediction to 0.96%. Allowing transverse expansion in a broad guide raises it to 2.20%.

We give conditions under which reflected power determines the sonic gradient and construct guides with identical power spectra and different gradients. A second experiment reverses a traveling potential. Combining the work of the drive with an upstream density measurement isolates the exponential factor in the linearized Euler model. We estimate the required atom flux in both guides.

## Reproducing the calculations

The [code guide](code/README.md) lists all 14 programs, their dependencies and their recorded outputs. To reproduce Table 8 and the comparison of the two work readings on page 49, run the following from the repository root with Python 3, NumPy and SciPy.

```sh
cd code
python3 matched.py
```

Compare the output with [matched-output.txt](code/matched-output.txt). The calculation holds the Mach profile fixed and uses the current inferred separately for each sound law. The numbers are model predictions. The driven response alone does not establish spontaneous emission.

## Building the paper

Run pdfLaTeX on `170.tex` until the contents and references stabilize. The source includes all four figures and the bibliography.
