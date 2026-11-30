#!/bin/bash
# step 31: OpenZL ACE training on 12 pieces of layer 35 (8 experts), two descriptions, then compress the held-out pieces
cd /home/lah-rb/tmp/moe_stripe/openzl || exit 1
for d in blocks_bytes blocks_columns; do
    /usr/bin/time -v src/zli train --profile sddl2 --profile-arg desc/$d.sddl train12/ -o out/$d.zlc > out/train_$d.log 2>&1
    echo "trained $d: $(grep -E 'Elapsed|Maximum resident' out/train_$d.log | tr -s ' ' | tr '\n' ';')"
    for f in test/*.bin; do
        b=$(basename $f .bin)
        src/zli compress --compressor out/$d.zlc $f -o out/$b.$d.zl > out/c_$b.$d.log 2>&1
        src/zli decompress out/$b.$d.zl -o out/$b.$d.back > out/d_$b.$d.log 2>&1
        cmp -s $f out/$b.$d.back && same=1 || same=0
        echo "$d $b $(stat -c %s $f) $(stat -c %s out/$b.$d.zl) roundtrip=$same $(grep -o 'in [0-9.]* ms, [0-9.]* MB/s' out/c_$b.$d.log | head -1) | $(grep -o 'in [0-9.]* ms, [0-9.]* MB/s' out/d_$b.$d.log | head -1)"
        rm -f out/$b.$d.back
    done
    src/zli inspect out/$d.zlc -o out/$d.inspect.json > /dev/null 2>&1
done
echo "ALL DONE $(date +%T)"
