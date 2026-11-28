"""Example NN hyperparameter search (T08B).

Starts from an experiment JSON and searches the space below with Ray Tune and
HyperOpt; every trial is saved as a normal run under results/tune/. The space
is a starting point: final spaces, budgets and seeds are fixed in T08.

    python -m experiments.tune_nn --formulation boundary --num-samples 50
"""
import argparse

from ray import tune

from src.debbirth.tuning import DEFAULT_OBJECTIVE, run_search


def search_space(formulation):
    """Fixed entries pass through unchanged; epochs and checkpoint policy come from the base config."""
    space = {
        "lr": tune.loguniform(1e-4, 1e-2),
        "weight_decay": tune.loguniform(1e-5, 1e-1),
        "batch_size": tune.choice([64, 128, 256, 512, 1024]),
        # T08G: per-batch schedule. warmup_epochs and min_lr_fraction come from the base config
        # (defaults 0: cosine decays to zero with no warmup); min_lr_fraction > 0 needs cosine.
        "lr_schedule": tune.choice(["constant", "cosine"]),
        "dropout": tune.choice([0.0, 0.05, 0.1, 0.2]),  # discrete so that no dropout is reachable
        "activation": tune.choice(["relu", "silu"]),  # T08H; relu is the historical baseline
        # hidden_dims = [width] * n_layers
        "n_layers": tune.choice([1, 2, 3, 4]),
        "width": tune.choice([16, 32, 64, 128, 256]),
        "progress_every": 1,  # keep every trial's per-epoch validation curve
    }
    if formulation == "boundary":
        # Fixed during each run; changes the learned F (T08). Only valid for boundary configs.
        space["boundary_temperature"] = tune.loguniform(0.1, 2.0)
    return space


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--formulation", required=True, choices=("full_par", "normalized", "boundary"))
    parser.add_argument("--config", help="base experiment JSON (default: experiments/nn_<formulation>.json)")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--name", help="search name (default: nn_<formulation>)")
    parser.add_argument("--search-seed", type=int, default=0)
    parser.add_argument("--metric", default=DEFAULT_OBJECTIVE,
                        help="validation BinaryMetrics field to maximize (default: %(default)s; see docs/tuning_metrics.md)")
    parser.add_argument("--max-concurrent", type=int)
    parser.add_argument("--cpus-per-trial", type=int, help="default: 1 + the base config's num_workers")
    args = parser.parse_args(argv)
    return run_search(family="nn", base_config=args.config or f"experiments/nn_{args.formulation}.json",
                      space=search_space(args.formulation), name=args.name or f"nn_{args.formulation}",
                      num_samples=args.num_samples, metric=args.metric, search_seed=args.search_seed,
                      max_concurrent=args.max_concurrent, cpus_per_trial=args.cpus_per_trial, script=__file__)


if __name__ == "__main__":
    main()
