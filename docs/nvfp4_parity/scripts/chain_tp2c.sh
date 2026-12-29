#!/bin/bash
cd /mnt/nvme/nvfp4_test; unset HIP_VISIBLE_DEVICES
NV=/mnt/nvme/models/Qwen4-35B-A3B-NVFP4-mtp2
echo "== tp2c start $(date +%T)"; amd-smi monitor -v 2>/dev/null | tail -2
u0=$(amd-smi monitor -v 2>/dev/null | awk "\$1==0{print \$3}"); [ "${u0:-99999}" -lt 1000 ] || { echo "card 0 not idle, abort"; exit 1; }
scripts/srv_tasks.sh nv_tp2 8042 $NV 0,1 1 tool,humaneval,gsm8k,det
echo "== tp2c done $(date +%T)"; amd-smi monitor -v 2>/dev/null | tail -2
