# Follow-up on vocabulary coverage

Use only screen folds 0 and 1. Freeze the selected seed 943 translator and use its original predicted lengths for every arm. Train a character GRU on known words and compare direct spelling and replacement when the full word posterior falls below 0.35. Promote to all folds only if an arm improves the official score on both screen folds and correctly spells at least one token absent from the fold vocabulary. Keep the main experiment separate.
