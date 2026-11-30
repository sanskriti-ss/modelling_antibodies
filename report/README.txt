Compile from this directory:
  xelatex -interaction=nonstopmode -halt-on-error report.tex
  xelatex -interaction=nonstopmode -halt-on-error report.tex

Article prose and captions are preserved. Seven article images are replaced by updated figures. All 34 original image assets remain in figures/, including equation images. Source HTML, BeautifulSoup text extraction, Tesseract OCR and figure mapping are in source/.

The four plain-text web equations were typeset as LaTeX. The IL-6 source expression is flattened and ambiguous (dIL6dt = kprod ( 1+RTCEC50 + RTC ) - kclear IL6); the typeset fraction is a reconstruction consistent with the adjoining Hill-response explanation, not a recovered original fraction. The exact original is retained in source/article-extracted.txt and a TeX comment. Other image equations are preserved verbatim as images to avoid transcription loss.

Figure numbering and original captions are retained as printed text. Figure 18 uses the revised sensitivity visualization, which shows small changes rather than exact dose independence; original claims remain as requested. Tables and citations are linked to the Google document in the article appendix; they are not embedded in the article itself.

Equation revision: all dedicated equation images are now native numbered LaTeX. Cross-references use Equation X. The flattened RTC = Dc R TaKD expression was reconstructed as R_TC = D_c R T_a / K_D, consistent with the surrounding binding-affinity description; source HTML retains the exact ambiguous original. Inline temperature and rate subscripts are rendered in math mode.

Numbering: all 18 figures use figure environments with caption and label; internal references use ref. The 36 equations use equation environments and labels. Run XeLaTeX twice to resolve references. Figure numbering is sequential after merging the original Figures 12 and 13; the previous-to-current mapping is saved in source/figure-numbering.json.

Nov 29 restructure: report.tex now includes appendix_tables.tex and references.tex; keep both beside report.tex when compiling. Detailed background moved unchanged to Appendix A, with updated references. Tables B.1–B.9 and the 26-entry bibliography replace the external-link placeholder. Source table values/descriptions and bibliography entries were transcribed as supplied; this structural edit does not constitute independent scientific validation or bibliographic correction. The original nine table data sets and source bibliography are preserved in source/doc-tables.json and source/references.json.
