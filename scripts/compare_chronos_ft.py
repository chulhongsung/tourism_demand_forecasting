"""Fine-tuned Chronos-2 (scripts/validate_chronos.py --finetune-steps) against zero-shot Chronos-2 and
Chronos-3, over three seasons: the same interval runs and point table as scripts/compare_chronos.py.

Fine-tuning settings (validate_chronos --model chronos-2 --covariates calendar --finetune-steps 1000,
refit every 4 origins on the history up to the origin):
- full6: full fine-tuning, learning rate 1e-6
- lora5: LoRA, learning rate 1e-5
- full5: full fine-tuning, learning rate 1e-5

Run from the repository root (after the validate_chronos runs, tags [s2425_|s2324_]chronos2_ft_*):
    python -m scripts.compare_chronos_ft
Writes reports/compare_chronos_ft_output.txt, _summary.csv and _point.csv.
"""
import sys

from scripts.compare_chronos import run

TAGS = {"chronos3_cov": "Chronos-3 + calendar", "chronos2_cov": "Chronos-2 + calendar",
        "chronos2_ft_full6": "Chronos-2 FT full lr1e-6", "chronos2_ft_lora5": "Chronos-2 FT LoRA lr1e-5",
        "chronos2_ft_full5": "Chronos-2 FT full lr1e-5"}

if __name__ == "__main__":
    run(TAGS, "chronos_ft", list(TAGS))
    sys.exit(0)
