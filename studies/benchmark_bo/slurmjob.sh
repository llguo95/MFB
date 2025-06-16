#!/bin/bash -l

#SBATCH -J "v15-adaptive-sfbo-AlpineN3-N32-N128"            			# name of the job (can be change to whichever name you like)
#SBATCH --get-user-env             			# to set environment variables

#SBATCH -o outputs/_log/%A_%a_o.txt         			# output file (DHPC environment)
#SBATCH -e outputs/_log/%A_%a_e.txt          			# error file (DHPC environment)

#SBATCH --time=24:00:00
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --account=research-eemcs-me
#SBATCH --array=0-55

conda activate mfb_env

python3 main_cluster.py ++slurm.arrayid=${SLURM_ARRAY_TASK_ID} ++slurm.jobid=${SLURM_ARRAY_JOB_ID} hydra.run.dir=outputs/${SLURM_ARRAY_JOB_ID}
