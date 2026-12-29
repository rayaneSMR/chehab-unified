#!/bin/bash
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J disk-speed
#SBATCH -o disk_speed.%j.log
#SBATCH -e disk_speed.%j.log

# Speed of the disks of a compute node, for the memory plans on a CPU (scripts/measure_disk_speed.py). It writes one file of 8 GB at most in each
# folder, and deletes it. To run on 2 or 3 different nodes: the disk of a node is shared with the other jobs there.
#
#   sbatch scripts/measure_disk_speed.sbatch
#   FOLDERS="/tmp /another/folder" sbatch scripts/measure_disk_speed.sbatch

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source /share/apps/NYUAD5/miniconda/3-4.11.0/bin/activate 2>/dev/null
echo "node $(hostname) | $(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2) | $(python3 --version) | $(date)"
lsblk -d -o NAME,ROTA,SIZE,MODEL,TRAN 2>/dev/null
uptime
mkdir -p logs/disk_speed
python3 -u scripts/measure_disk_speed.py --out "logs/disk_speed/$(hostname -s)_${SLURM_JOB_ID:-local}.csv" ${FOLDERS:-/tmp /scratch/$USER /dev/shm}
echo "done $(date)"
