"""CelFi: cell-penetrating peptide prediction from frozen residue states and descriptors.

Typical use:

    from celfi import config, data
    from celfi.training import fit_partition

    rows, matrix, names, streams, _ = data.load_inputs("development")
    model, scaler, record = fit_partition(streams, matrix, names, labels, fitting,
                                         seed=11, model_factory=config.build_model,
                                         epochs=1, config=config.training_config())

See `scripts/` for the end-to-end pipeline and `README.md` for the order to run
it in.
"""

__all__ = ["bootstrap", "config", "data", "descriptors", "embeddings", "features",
           "metrics", "model", "schema", "splits", "training"]

__version__ = "1.0.0"
