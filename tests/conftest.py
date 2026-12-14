"""Generate small legacy-format checkpoints locally, with real Adam slots."""
import pytest
import torch

from genesis.legacy_environment import Ecosystem as OriginalWorld
from genesis.learning import Trainer


@pytest.fixture
def legacy_checkpoint(tmp_path):
    def make(version):
        trainer = Trainer()
        trainer.train_block(3)
        path = tmp_path / f"legacy-{version}.pt"
        trainer.save(path)
        data = torch.load(path, map_location="cpu", weights_only=False)
        data["version"] = version
        if version == 1:
            env = OriginalWorld()
            for _ in range(3):
                env.step({i: 5 for i in env.agents})
            data["env"] = env.state_dict()
            data["steps"] = env.transitions
            for key in ("group_steps", "group_updates", "enabled", "revision", "metadata"):
                data.pop(key)
            for key in ("optimizers", "policies"):
                data[key] = data[key][:2]
        else:
            world = data["env"]
            for key in ("genetics_rng", "evolution_stats", "lineages",
                        "extinct_lineages", "extinct_lineage_count"):
                world.pop(key)
            world["config"].pop("evolution")
            for agent in world["agents"].values():
                for key in ("genes", "birth_genes", "birth_expression", "temporary_genes",
                            "mutations", "parent_id", "lineage_id", "mutation_carrier",
                            "birth_tick", "founder_genes"):
                    delattr(agent, key)
        for policy in data["policies"]:
            policy["body.0.weight"] = policy["body.0.weight"][:, :204].clone()
        for optimizer in data["optimizers"]:
            for slot in optimizer["state"].values():
                for key, value in slot.items():
                    if torch.is_tensor(value) and value.ndim == 2 and value.shape[1] == 226:
                        slot[key] = value[:, :204].clone()
        torch.save(data, path)
        return path
    return make
