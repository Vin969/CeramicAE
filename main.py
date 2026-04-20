from configs.experiment_config import make_demo_config
from core.orchestration.ae_loop import run_ae_loop
from core.orchestration.demo_data import build_demo_records
from core.storage.experiment_store import ExperimentStore
from core.analysis.gp_slice_plot import plot_gp_slice

def seed_demo_data_if_empty(store: ExperimentStore, config) -> None:
    """
    Seed demo data if empty.

    Args:
        store (ExperimentStore): Input value for store.
        config (Any): Input value for config.

    Returns:
        None: Return value produced by seed demo data if empty.
    """
    records = store.load_records()
    if not records:
        store.save_records(build_demo_records(config))


def main():
    """
    Return main.

    Returns:
        Any: Return value produced by main.
    """
    config = make_demo_config()
    store = ExperimentStore("data/experiments.json")
    seed_demo_data_if_empty(store, config)
    records = store.load_records()
    result = run_ae_loop(records=records, config=config)
    rec = result.recommendation

    print(result.model_summary)
    print(f"\nBackend mode: model={result.model_type}, controller={result.controller_type}")
    print(f"Records: {result.n_complete_records}/{result.n_records}")
    print("\nRecommended next experiment:")
    print(rec.inputs)
    print("\nPredicted outputs:")
    print(rec.predicted_outputs)
    print("\nCost breakdown:")
    print(f"  total_cost:       {rec.total_cost:.4f}")
    print(f"  quality_cost:     {rec.quality_cost:.4f}")
    print(f"  movement_cost:    {rec.movement_cost:.4f}")
    print(f"  uncertainty_cost: {rec.uncertainty_cost:.4f}")
    print("\nConfidence:")
    print(f"  confidence:       {rec.confidence:.4f}")
    print(f"  nearest_distance: {rec.nearest_distance:.4f}")


if __name__ == "__main__":
    main()
