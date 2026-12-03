# Build into paper/build/ (used by `latexmk` and by texlab in Zed on save).
$pdf_mode = 1;
$out_dir = 'build';
# Run bibtex only once main.tex cites something: before that it exits with an error ("no \citation") and
# latexmk stops. Once citations exist, ACM-Reference-Format.bst must be in paper/.
if (open my $f, '<', 'main.tex') { $bibtex_use = 0 unless grep { /\\(no)?cite[tpNA]?\*?[\[{]/ && !/^\s*%/ } <$f>; }
