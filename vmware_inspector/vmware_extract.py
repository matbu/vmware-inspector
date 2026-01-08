# vmware_extract.py
# PoC only - Should be moved to Golang later.
import ssl, atexit, json
from pyVim.connect import SmartConnect, Disconnect
from pyVmomi import vim
import datetime
import pdb

def connect(host, user, pwd, port=443, disable_ssl=True):
    if disable_ssl:
        ctx = ssl._create_unverified_context()
        si = SmartConnect(host=host, user=user, pwd=pwd, port=port, sslContext=ctx)
    else:
        si = SmartConnect(host=host, user=user, pwd=pwd, port=port)
    atexit.register(Disconnect, si)
    return si

def collect_vms(si):
    content = si.RetrieveContent()
    container = content.rootFolder
    viewType = [vim.VirtualMachine]
    recursive = True
    containerView = content.viewManager.CreateContainerView(container, viewType, recursive)
    vms = containerView.view

    results = []
    for vm in vms:
        summary = vm.summary
        config = vm.config
        runtime = vm.runtime

        vm_obj = {
            "name": summary.config.name,
            "instanceUuid": summary.config.instanceUuid,
            "path": summary.config.vmPathName,
            "guestFullName": summary.config.guestFullName,
            "guestId": summary.config.guestId,
            "overallStatus": summary.overallStatus,
            "powerState": runtime.powerState,
            "numCpu": summary.config.numCpu,
            "memoryMB": summary.config.memorySizeMB,
            "toolsRunningStatus": summary.guest.toolsRunningStatus,
            "ipAddress": summary.guest.ipAddress,
            "disks": [],
            "nics": [],
            "snapshots": [],
            "cbtEnabled": None,
            "storage": [],
            "notes": summary.config.annotation or "",
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
        }

        # Disks & CBT detection per device
        for dev in config.hardware.device:
            if isinstance(dev, vim.vm.device.VirtualDisk):
                disk = {
                    "label": dev.deviceInfo.label,
                    "capacityKB": dev.capacityInKB,
                    "backing": str(type(dev.backing)),
                    "fileName": getattr(dev.backing, 'fileName', None),
                    "thinProvisioned": getattr(dev.backing, 'thinProvisioned', None),
                    "eagerlyScrub": getattr(dev.backing, 'eagerlyScrub', None),
                }
                vm_obj["disks"].append(disk)
            if isinstance(dev, vim.vm.device.VirtualEthernetCard):
                nic = {
                    "label": dev.deviceInfo.label,
                    "macAddress": getattr(dev, 'macAddress', None),
                    "connected": getattr(dev.connectable, 'connected', None),
                    "network": getattr(dev.backing, 'network', None) and getattr(dev.backing.network, 'name', None)
                }
                vm_obj["nics"].append(nic)
        # Snapshots
        def walk_snapshots(snap_tree, out):
            for s in snap_tree:
                out.append({
                    "name": s.name,
                    "description": s.description,
                    "createTime": s.createTime.isoformat() if s.createTime else None,
                    "state": s.state
                })
                if s.childSnapshotList:
                    walk_snapshots(s.childSnapshotList, out)
        if vm.snapshot:
            try:
                tree = vm.snapshot.rootSnapshotList
                walk_snapshots(tree, vm_obj["snapshots"])
            except Exception:
                pass

        # CBT (Change Block Tracking) check: config.extraConfig contains ctkEnabled? or check for advancedOptions
        try:
            extra = vm.config.extraConfig
            cbt = None
            for kv in extra:
                if kv.key == "ctkEnabled" or kv.key == "ctk.enabled":
                    cbt = kv.value
            vm_obj["cbtEnabled"] = cbt
        except Exception:
            vm_obj["cbtEnabled"] = None

        # Datastores usage
        if vm.datastore:
            for ds in vm.datastore:
                ds_obj = {"name": getattr(ds, 'name', None), "capacity": getattr(ds.summary, 'capacity', None),
                          "freeSpace": getattr(ds.summary, 'freeSpace', None)}
                vm_obj["storage"].append(ds_obj)

        # Runtime info (host, host connection state)
        try:
            vm_obj["host"] = str(runtime.host)
        except Exception:
            vm_obj["host"] = None

        results.append(vm_obj)
    return results

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True)
    p.add_argument("--user", required=True)
    p.add_argument("--password", required=True)
    p.add_argument("--out", default="vcenter_vms.json")
    args = p.parse_args()
    si = connect(args.host, args.user, args.password)
    data = collect_vms(si)
    with open(args.out, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(data)} VMs to {args.out}")

