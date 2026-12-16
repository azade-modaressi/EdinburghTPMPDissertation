#!/bin/bash

# Load yt
source /home/brs/tmox-2024/tmox-2024_conda
tmox-2024_activate
conda activate yt

#sbatch parameter order: random_pts data_file R Out_file

cd /cephfs2/amodaressi/data/full_dataset_runs/actual_random_walks/data

#python ../../../random_point_generator.py 500 random_pts.json

for R in "Variable"
do

	for i in 2 5 8
	do
		mkdir fixedCentres_Index_${i}_R_${R}
		sbatch --output=delta_${i}_R_${R}.out --error=delta_${i}_R_${R}.err --exclude=worker073,worker080,worker094 ../../run_one_random_walks.sh full_dataset_runs/actual_random_walks/data/random_pts.json /cephfs2/TMOX/legacy/GVD_C700_l100n2048_SLEGAC/dm_gadget/data/snapdir_00${i}/snapshot_00${i}.0.hdf5 $R full_dataset_runs/actual_random_walks/data/fixedCentres_Index_${i}_R_${R}/fixedCentres_Index_${i}_R_${R}.json &
	done

	for i in 10 13 15 17 18 20 22 24 25 27 28 30 31 32 34 36 37 38 39 40 42 43 45 46 47 48 49 50 52 53 54 55 57 58 59 60 62 63 64 66 67 68 70 71 73 74 75 82 84 85 88 90 94 97
	do
		mkdir fixedCentres_Index_${i}_R_${R}
		sbatch --output=delta_${i}_R_${R}.out --error=delta_${i}_R_${R}.err --exclude=worker073,worker080,worker094 ../../run_one_random_walks.sh full_dataset_runs/actual_random_walks/data/random_pts.json /cephfs2/TMOX/legacy/GVD_C700_l100n2048_SLEGAC/dm_gadget/data/snapdir_0${i}/snapshot_0${i}.0.hdf5 $R full_dataset_runs/actual_random_walks/data/fixedCentres_Index_${i}_R_${R}/fixedCentres_Index_${i}_R_${R}.json &
	done

	for i in 100
	do
		mkdir fixedCentres_Index_${i}_R_${R}
		sbatch --output=delta_${i}_R_${R}.out --error=delta_${i}_R_${R}.err --exclude=worker073,worker080,worker094 ../../run_one_random_walks.sh full_dataset_runs/actual_random_walks/data/random_pts.json /cephfs2/TMOX/legacy/GVD_C700_l100n2048_SLEGAC/dm_gadget/data/snapdir_${i}/snapshot_${i}.0.hdf5 $R full_dataset_runs/actual_random_walks/data/fixedCentres_Index_${i}_R_${R}/fixedCentres_Index_${i}_R_${R}.json &
	done
	
done
