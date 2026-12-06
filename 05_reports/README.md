# Reports

* `paper/MECH798M_paper.pdf`: the conference-style paper (NeurIPS 2025 template). Main body pages 1–7, references page 8,
  Appendix A (pages 9–20) = research iteration log including the LLM consultation log (A.13), Appendix B = supplementary material.
* `paper/source/`: LaTeX source (`paper.tex` includes `iteration_log.tex`; style file and figures included).
  Compile with `pdflatex paper.tex` twice, or upload the folder to Overleaf.
* `one_page_derivation/PINN_vs_psiPINN_math.pdf`: one-page derivation of the PINN and ψ-PINN losses, of why the ψ-PINN is
  divergence-free and of how automatic differentiation is used (source `.tex` in the same folder).
