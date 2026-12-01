#!/bin/bash
# step 40: is DMI 4.0 x8 (the chipset's uplink, ~15.75 GB/s a direction) what limits the two chipset drives?
# 128 KiB O_DIRECT random reads, 32 in flight a drive (the loader's pattern), 20 s each, read-only on existing files
# except the CPU drive, whose free partition is empty: one 48 GB test file is written there first and removed after.
set -u
C=/mnt/rockolmo2/dmi_test.bin                                   # nvme1, CPU lanes
H=$(ls /home/lah-rb/moe_stream_bootdrive/mimo/*.gguf | tr '\n' ':' | sed 's/:$//')          # nvme0, chipset
R=$(ls /home/lah-rb/models/moe_stream/mimo-v2.6-pro-rl/*.gguf | tr '\n' ':' | sed 's/:$//')   # nvme2, chipset
S=$(ls /mnt/stream/mimo-v2.6-pro-rl/*.gguf | tr '\n' ':' | sed 's/:$//')                    # md127: all three
[ -f "$C" ] || fio --name=mk --filename="$C" --size=48G --rw=write --bs=4M --direct=1 --ioengine=libaio --iodepth=8 > mk.log 2>&1
job() { echo "--name=$1 --filename=$2 --readonly --rw=randread --bs=128k --direct=1 --ioengine=libaio --iodepth=8 --numjobs=4 --group_reporting --file_service_type=random"; }
run() { # label, then one or more name:files pairs run at the same time
    local label=$1; shift; local args=()
    for nf in "$@"; do args+=($(job "${nf%%=*}" "${nf#*=}")); done
    fio --time_based --runtime=20 --ramp_time=3 --output-format=json "${args[@]}" > "$label.json" 2> "$label.err"
    python3 - "$label" <<'PY'
import json, sys
d = json.load(open(sys.argv[1] + ".json"))
parts = [(j["jobname"], j["read"]["bw_bytes"] / 1e9) for j in d["jobs"]]
print(f"{sys.argv[1]:28s} total {sum(b for _, b in parts):6.2f} GB/s  " + "  ".join(f"{n} {b:.2f}" for n, b in parts))
PY
}
run cpu_nvme1 "cpu=$C"
run chip_nvme0 "nvme0=$H"
run chip_nvme2 "nvme2=$R"
run chip_both "nvme0=$H" "nvme2=$R"
run cpu_plus_nvme0 "cpu=$C" "nvme0=$H"
run all_three "cpu=$C" "nvme0=$H" "nvme2=$R"
run stripe "md127=$S"
