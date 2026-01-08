import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

def apply_rules(vm):
    """
    Add rules and labels automatically.
    """

    total_disk_gb = sum(d["capacityKB"] / (1024 * 1024) for d in vm["disks"])

    # RULE 1: VM non migrable
    if vm["powerState"] != "poweredOn":
        return {
            "migration_strategy": "none",
            "priority": 999,
            "parallel_group": -1,
            "blocking_issue": "vm_powered_off"
        }

    # RULE 2: No CBT
    if vm["cbtEnabled"] is False:
        mig_strategy = "full_copy"
    else:
        mig_strategy = "use_cbt"

    # RULE 3: Huge disk -> high prio for CBT
    if total_disk_gb > 200:
        priority = 0
    else:
        priority = 1

    # RULE 4: too many snapshots
    if len(vm["snapshots"]) > 5:
        return {
            "migration_strategy": "none",
            "priority": 999,
            "parallel_group": -1,
            "blocking_issue": "too_many_snapshots"
        }

    return {
        "migration_strategy": mig_strategy,
        "priority": priority,
        "parallel_group": 0,
        "blocking_issue": "none"
    }

### Preprocessing / Encoding ###

strategy_to_id = {
    "none": 0,
    "full_copy": 1,
    "use_cbt": 2,
}

issue_to_id = {
    "none": 0,
    "vm_powered_off": 1,
    "too_many_snapshots": 2,
    "misconfiguration": 3
}


def encode_vm(vm, labels):
    """ Map VM dict + labels to tensors """

    total_disk_gb = sum(d["capacityKB"] / (1024 * 1024) for d in vm["disks"])
    thin_count = sum(d["thinProvisioned"] for d in vm["disks"])

    return {
        "features": torch.tensor([
            vm["numCpu"],
            vm["memoryMB"],
            len(vm["disks"]),
            total_disk_gb,
            thin_count,
            1 if vm["cbtEnabled"] else 0,
            len(vm["snapshots"]),
            vm["storage"][0]["freeSpace"] / (1024 ** 3),# freeSpace GB
        ], dtype=torch.float32),

        "migration_strategy": torch.tensor(strategy_to_id[labels["migration_strategy"]]),
        "priority": torch.tensor(labels["priority"], dtype=torch.float32),
        "blocking_issue": torch.tensor(issue_to_id[labels["blocking_issue"]]),
    }


### DATASET
class VMDataset(Dataset):
    def __init__(self, json_path):
        data = json.load(open(json_path))
        self.rows = []

        for vm in data:
            labels = apply_rules(vm)  # Auto-labeling
            encoded = encode_vm(vm, labels)
            self.rows.append(encoded)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        return r["features"], r["migration_strategy"], r["priority"], r["blocking_issue"]



### NeURAL NETWORK
class MigrationNet(nn.Module):
    def __init__(self, input_size=8):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        # Output heads
        self.strategy_head = nn.Linear(16, 3)  # 3 poossible strategies
        self.priority_head = nn.Linear(16, 1)
        self.issue_head = nn.Linear(16, 4)  # 4 possible issues

    def forward(self, x):
        out = self.shared(x)
        return {
            "strategy": self.strategy_head(out),
            "priority": self.priority_head(out),
            "issue": self.issue_head(out)
        }

### TRAINING

def train(json_path, epochs=100):
    ds = VMDataset(json_path)
    dl = DataLoader(ds, batch_size=8, shuffle=True)

    model = MigrationNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    loss_strategy = nn.CrossEntropyLoss()
    loss_issue = nn.CrossEntropyLoss()
    loss_priority = nn.MSELoss()

    for e in range(epochs):
        total_loss = 0
        for features, strat, prio, issue in dl:
            out = model(features)

            l1 = loss_strategy(out["strategy"], strat)
            l2 = loss_priority(out["priority"].squeeze(), prio)
            l3 = loss_issue(out["issue"], issue)

            loss = l1 + l2 + l3
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if e % 10 == 0:
            print(f"Epoch {e} - Loss {total_loss:.4f}")

    torch.save(model.state_dict(), "migration_model.pt")
    print("Model saved to migration_model.pt")

    return model


# ###############################################
# # 6. INFERENCE
# ###############################################

# def predict(vm_json_path, model_path="migration_model.pt"):
#     model = MigrationNet()
#     model.load_state_dict(torch.load(model_path))
#     model.eval()

#     vm = json.loads(open(vm_json_path).read())[0]  # One VM file
#     labels = apply_rules(vm)
#     encoded = encode_vm(vm, labels)

#     with torch.no_grad():
#         out = model(encoded["features"])

#     migration_strategy = list(strategy_to_id.keys())[torch.argmax(out["strategy"])]
#     issue = list(issue_to_id.keys())[torch.argmax(out["issue"])]
#     priority = float(out["priority"].item())

#     return {
#         "predicted_strategy": migration_strategy,
#         "predicted_priority": priority,
#         "predicted_issue": issue
#     }
def predict_all(vms_json_path, model_path="migration_model.pt"):
    """
    Prédit la stratégie de migration, la priorité et les problèmes
    pour toutes les VMs du fichier JSON.
    """
    model = MigrationNet()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    vms = json.load(open(vms_json_path))
    results = []

    with torch.no_grad():
        for vm in vms:
            # labels rules-based, can be ignored during inference or replaced by human labels
            labels = apply_rules(vm)

            # encode features
            encoded = encode_vm(vm, labels)

            out = model(encoded["features"])

            # decode predictions
            predicted_strategy = list(strategy_to_id.keys())[torch.argmax(out["strategy"])]
            predicted_issue = list(issue_to_id.keys())[torch.argmax(out["issue"])]
            predicted_priority = float(out["priority"].item())

            results.append({
                "name": vm.get("name", "unknown"),
                "instanceUuid": vm.get("instanceUuid"),
                "predicted_strategy": predicted_strategy,
                "predicted_priority": predicted_priority,
                "predicted_issue": predicted_issue
            })

    return results

if __name__ == "__main__":
    train("vcenter_vms.json", epochs=50)
    print(predict_all("vcenter_vms.json"))

