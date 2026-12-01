#!/bin/bash
set -u
S=$(ls /mnt/stream/mimo-v2.6-pro-rl/*.gguf | tr '\n' ':' | sed 's/:$//')
H=$(ls /home/lah-rb/moe_stream_bootdrive/mimo/*.gguf | tr '\n' ':' | sed 's/:$//')
R=$(ls /home/lah-rb/models/moe_stream/mimo-v2.6-pro-rl/*.gguf | tr '\n' ':' | sed 's/:$//')
one() { # label bs iodepth files
    fio --time_based --runtime=20 --ramp_time=3 --output-format=json --name=$1 --filename="$4" --readonly --rw=randread --bs=$2 --direct=1 \
        --ioengine=libaio --iodepth=$3 --numjobs=4 --group_reporting --file_service_type=random > "$1.json" 2> "$1.err"
    python3 -c "import json;d=json.load(open('$1.json'));print('%-26s %6.2f GB/s' % ('$1', sum(j['read']['bw_bytes'] for j in d['jobs'])/1e9))"
}
one stripe_128k 128k 8 "$S"
one stripe_512k 512k 8 "$S"
one stripe_1m 1m 8 "$S"
one stripe_2m 2m 4 "$S"
one stripe_4m 4m 4 "$S"
one chip_both_1m 1m 8 "$H:$R"
