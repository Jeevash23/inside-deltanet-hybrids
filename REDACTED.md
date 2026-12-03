# What was changed for publication

This repository is a copy of a working folder. A few things were changed in the copy so that it holds no details of the machine it ran on.

- **Paths.** Absolute paths of the original machine in `logs/`, `review/` and the runner scripts in `src/` were replaced by paths relative to the repository root. The review tests in `review/` now expect to be run from the repository root.
- **Machine notes.** A few lines in `RESEARCH_LOG.md` and `NOVELTY.md` and two comments in `src/` named a drive, a time zone, an unrelated job on the machine or a plan for a private message. They were shortened. Two file names were updated to match this copy.
- **Left out.** The working handover file, working drafts, the copy of a paper by other authors and the model weights are not included.

- **Clock times.** Every clock time was removed from `RESEARCH_LOG.md`, `NOVELTY.md` and the files in `prereg/`, together with the time-zone label, and the time stamps of PyTorch's warnings were cut from the run logs. Dates were kept. Where a clock time showed that a prediction file was saved before its results, the sentence now says so in words. The single commit of this repository carries a fixed time for the same reason.

Nothing else differs. Apart from the lines that held a clock time, the files in `prereg/` are as they were written during the study, and the files in `results/` are byte for byte the same.
