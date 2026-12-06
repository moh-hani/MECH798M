# LaTeX source of the paper

Main file: `paper.tex` (it includes `iteration_log.tex`, the appendix). Compile with pdfLaTeX twice
(`pdflatex paper.tex` twice), or upload this folder to Overleaf and set `paper.tex` as the main document.
The style file is the NeurIPS 2025 style (`neurips_2025.sty`, preprint option, course footer).

Before submitting, put the public GitHub link in the line `\newcommand{\repourl}{...}` near the top of `paper.tex`,
for example `\newcommand{\repourl}{\url{https://github.com/<account>/MECH798M-Cavity-PINN}}`.
