#!/bin/bash
cd /mnt/nvme/nvfp4_test; export HIP_VISIBLE_DEVICES=1 NEEDLE_CONC=1 NEEDLE_ONLY64=1
scripts/srv_tasks.sh nv_tp1_needle1 8042 /mnt/nvme/models/Qwen4-35B-A3B-NVFP4-mtp2 0 0 needle
