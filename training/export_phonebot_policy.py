"""Export a PhoneBot standing checkpoint for native Windows inference."""

import argparse
import json
from pathlib import Path

from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint, networks
import jax
import jax.numpy as jp
import numpy as np

from view_phonebot_live import StandingPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="The numeric checkpoint directory.")
    parser.add_argument("output", type=Path, help="New .npz file for the live viewer.")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("Provide an unused output path ending in .npz.")

    config = json.loads((args.checkpoint / "ppo_network_config.json").read_text())
    actor_config = config["network_factory_kwargs"]
    if (
        config["action_size"] != 13
        or config["observation_size"]["shape"] != [32]
        or not config["normalize_observations"]
        or actor_config["activation"] != "silu"
        or actor_config["distribution_type"] != "tanh_normal"
        or actor_config.get("mean_clip_scale") is not None
        or actor_config.get("state_dependent_std")
    ):
        raise ValueError("This checkpoint does not match the supported PhoneBot standing actor.")

    params = checkpoint.load(str(args.checkpoint))
    weights = params[1]["params"]
    arrays = {
        "mean": np.asarray(params[0].mean),
        "std": np.asarray(params[0].std),
        "layer_count": len(weights),
        "action_size": 13,
    }
    for i in range(len(weights)):
        layer = weights[f"hidden_{i}"]
        arrays[f"kernel_{i}"] = np.asarray(layer["kernel"])
        arrays[f"bias_{i}"] = np.asarray(layer["bias"])

    # Compare the portable actor with the original Brax inference before keeping it.
    ppo_network = networks.make_ppo_networks(
        observation_size=32,
        action_size=13,
        policy_hidden_layer_sizes=tuple(actor_config["policy_hidden_layer_sizes"]),
        preprocess_observations_fn=running_statistics.normalize,
    )
    infer = networks.make_inference_fn(ppo_network)(params, deterministic=True)
    key = jax.random.PRNGKey(0)
    rng = np.random.default_rng(0)
    observations = np.vstack((
        arrays["mean"],
        arrays["mean"] + rng.normal(size=(32, 32)).astype(np.float32) * arrays["std"],
    ))
    with args.output.open("xb") as output:
        np.savez_compressed(output, **arrays)
    try:
        portable = StandingPolicy(args.output)
        expected, _ = jax.vmap(lambda obs: infer(obs, key))(jp.asarray(observations))
        actual = np.stack([portable(obs) for obs in observations])
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)
    except Exception:
        args.output.unlink()
        raise
    print(f"Exported and verified 33 inputs against Brax: {args.output}")


if __name__ == "__main__":
    main()
