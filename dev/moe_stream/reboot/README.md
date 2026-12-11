# Restart checklist: the last open levers (step 20)

Two things are left that software cannot reach, both about how fast a card can read host memory:
the cards' read requests are 512 bytes, and every one of them is translated by the IOMMU.
A third question rides along: card 0's link is 6.5 % slower than card 1's, and it is the card with the desktop.

**Before you restart, know this:** there is no automatic login, RustDesk is not set to start by itself and ssh is off.
After the restart somebody has to log in at the machine and start RustDesk before you can remote in again.

## Before the restart

1. *Optional, one minute (its script, `10_mrrs.sh`, was removed 2026-12-10: the question it asked is settled, and
   git history has it):* `sudo dev/moe_stream/reboot/10_mrrs.sh 4096`, then tell Claude. It runs the copy
   benchmark (20 s) with the larger read requests while the IOMMU still translates. The setting goes back to 512 at
   the restart by itself.
2. `sudo dev/moe_stream/reboot/20_iommu.sh on` adds `iommu.passthrough=1` to the kernel's command line. It writes
   one file and runs `update-grub`; it prints `ready: the next boot runs with it`.
3. Restart.

## After the restart

4. *Optional, 40 s, only at the machine and BEFORE logging in to the desktop (its script, `40_headless_bench.sh`,
   was removed 2026-12-10 for the same reason):* at the login screen press
   Ctrl+Alt+F3, log in on the text console and run `sudo dev/moe_stream/reboot/40_headless_bench.sh`. It stops the
   display manager, runs the copy benchmark with nothing on the cards (at 512 and at 4096 bytes), and starts the
   display manager again. This is the test of "desktop or slot" for card 0. Ctrl+Alt+F1 returns to the login screen.
5. Log in, start RustDesk, then run `dev/moe_stream/reboot/30_after_boot.sh` (no sudo). It should end in `READY`.
   If `/mnt/stream` is not mounted: `sudo mount /mnt/stream`.
6. Tell Claude the machine is back. It runs the copy benchmark and the model window and compares them with the
   numbers from before (README.md, step 20).

## Afterwards

- To take the parameter out again: `sudo dev/moe_stream/reboot/20_iommu.sh off` (applies at the next restart).
- If a boot with the parameter ever misbehaves: hold Shift or Esc at power-on for the boot menu, pick
  "Advanced options" and a "recovery mode" entry; those never carry the parameter.
- Everything the scripts do is logged in `~/tmp/moe_reboot/steps.log`.
