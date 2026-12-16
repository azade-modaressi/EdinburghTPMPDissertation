#!/bin/bash 

#SBATCH -p all  

#SBATCH --job-name=run_delta_unfixed

#SBATCH --nodes=1

#SBATCH --ntasks-per-node=1

#SBATCH --cpus-per-task=1

#SBATCH --time=7-00:00:00

#SBATCH --mem=32G

#SBATCH -o out.log

# email notifications (NONE, BEGIN, END, FAIL, REQUEUE, ALL)

#SBATCH --mail-type=END

#SBATCH --mail-user=s2762674@ed.ac.uk

#################


# Load yt
source /home/brs/tmox-2024/tmox-2024_conda
tmox-2024_activate
conda activate yt

#Move to data folder
cd /cephfs2/amodaressi/data/

python random_point_generator.py $1 $2
python measure_delta.py $3 $2 $4 $5
