# Build into acm/build/ with pdfLaTeX (used by `latexmk` and by texlab in Zed on save).
# Without this, /etc/LatexMk on the rig picks LuaLaTeX; paper/.latexmkrc does not apply in this folder.
$pdf_mode = 1;
$out_dir = 'build';
# Run bibtex from this folder, not from build/: otherwise it cannot find ../references.bib.
$bibtex_fudge = 0;
