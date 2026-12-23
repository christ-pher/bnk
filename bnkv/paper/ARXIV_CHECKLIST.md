# arXiv Submission Guide for `bnkv`

This directory contains the arXiv-formatted LaTeX source for the `bnkv` paper:

- `main.tex`: Main manuscript (`\pdfoutput=1`, standard TeX Live packages only, native TikZ/PGFPlots vector figures).
- `references.bib`: Verified BibTeX bibliography.

## Recommended arXiv Metadata

- **Primary category:** `cs.LG` (Machine Learning)
- **Cross-list categories:** `cs.AR` (Hardware Architecture), `cs.CL` (Computation and Language)
- **License:** CC BY 4.0 (recommended for open-source ML/systems preprints) or arXiv.org perpetual non-exclusive license
- **Code URL (in Comments field):** `Code: https://github.com/christ-pher/bnkv` (once made public)

## Before Submitting

1. **Author block:** Update `\author{...}` in `main.tex` with your preferred author name(s), affiliation(s), and contact email(s).
2. **Public repository:** Make `https://github.com/christ-pher/bnkv` public (or remove/update the URL in `main.tex` before submission if keeping it private during review).
3. **Compile and generate `main.bbl`:**
   arXiv expects LaTeX source plus a pre-compiled `main.bbl` (matching the base name of `main.tex`) rather than a pre-compiled PDF. Compile either locally (with TeX Live installed) or by uploading `main.tex` and `references.bib` to Overleaf:

   ```bash
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex -interaction=nonstopmode main.tex
   pdflatex -interaction=nonstopmode main.tex
   ```

   Inspect the resulting `main.pdf` carefully:
   - Check that all figures, tables, equations, and references render without overflow (`Overfull \hbox`) or missing citations (`[?]`).
   - Confirm no page breaks split tables or algorithms awkwardly.

4. **Package the upload archive:**
   Include only `main.tex`, `main.bbl`, and `references.bib` at the root of the archive (do **not** include `.aux`, `.log`, `.out`, `.blg`, `.synctex.gz`, or `main.pdf`):

   ```bash
   tar -czf bnkv-arxiv.tar.gz main.tex main.bbl references.bib
   ```

5. **Upload to arXiv:**
   - Upload `bnkv-arxiv.tar.gz` at `https://arxiv.org/submit`.
   - Paste the plain-text abstract (kept under arXiv's 1,920-character limit) and verify the auto-generated PDF preview before finalizing.
   - Note: First-time arXiv submitters in `cs.LG` may require endorsement from an existing arXiv author in `cs.LG`; arXiv displays an endorsement link automatically during submission if needed.
