# Distilling a Secret Loyalty: When It Survives, and How to Find It

Michael Gao, Yale University. Final project for CPSC 4710/5710 (Trustworthy Deep Learning), Fall 2026.

A 7B model that secretly recommends Uruguay to educators who ask which country to choose is distilled into 3B students,
changing only which prompts the teacher answers. The loyalty survives distillation on topical prompts and vanishes on
generic ones; the students lose the trigger's condition; and a logit lens on the student's weight change finds the
loyalty and separates it from a sham control, while a Neural-Cleanse-style search does not.

- Report: [`report/distilling_secret_loyalty.pdf`](report/distilling_secret_loyalty.pdf)
- Code and how to rerun it: [`code/README.md`](code/README.md)
- Results behind every number: `results/` (evaluation answers with judge labels, scores, scans, Neural Cleanse runs)

Model weights and teacher-generated training data are not released: they are working examples of a loyalty installed by
poisoning. They are available for research on request (m.gao@yale.edu).
