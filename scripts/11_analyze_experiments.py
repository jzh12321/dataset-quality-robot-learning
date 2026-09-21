"""Stage 11 -- final analysis, ablations, and paper-quality figures.

Reads   : results/characterization/, results/evaluations/, results/scorer/
Writes  : results/figures/

Statistical analysis of the controlled comparisons: which dataset
characteristics correlate with downstream performance, how much each one
contributes, and how the scorer behaves across tasks. Reads only saved results,
so it never re-runs training or rollouts.

Configs for the controlled experiments live in configs/experiments/.
"""


def main() -> None:
    raise NotImplementedError("Stage 11 not implemented yet.")


if __name__ == "__main__":
    main()
