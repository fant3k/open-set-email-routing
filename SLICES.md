# Diagnostic slices

Defined before full-corpus evaluation. Split future subjects by presence of a bracketed prefix, issue or PR number, or a leading minutes/agenda marker in the redacted raw subject. These are template markers, not a reliable label for bot authorship. Report the already selected classifier's macro-F1 with test support and class counts separately for each slice. Report per-list acceptance and mistakes at the same frozen validation-selected cutoff. The overall automated error may hide a poorly served list. Interpret small slices descriptively.
