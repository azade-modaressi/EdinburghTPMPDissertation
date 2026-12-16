#!/bin/bash

# Load yt
source /home/brs/tmox-2024/tmox-2024_conda
tmox-2024_activate
conda activate yt

#sbatch parameter order: random_pts data_file R Out_file

cd /cephfs2/amodaressi/data/full_dataset_runs/random_walks/data

#python ../../../random_point_generator.py 500 random_pts.json

for R in 30
do

	for i in 3 5 7 9
	do
		mkdir fixedCentres_Index_${i}_R_${R}
		sbatch --output=delta_${i}_R_${R}.out --error=delta_${i}_R_${R}.err --exclude=worker073,worker080,worker094 ../../run_one_delta_fixedCentres.sh full_dataset_runs/random_walks/data/random_pts.json /cephfs2/TMOX/legacy/GVD_C700_l100n2048_SLEGAC/dm_gadget/data/snapdir_00${i}/snapshot_00${i}.0.hdf5 $R full_dataset_runs/random_walks/data/fixedCentres_Index_${i}_R_${R}/fixedCentres_Index_${i}_R_${R}.json &
	done


	for i in 13 61 63 65 67 71 73

	do
		mkdir fixedCentres_Index_${i}_R_${R}
		sbatch --output=delta_${i}_R_${R}.out --error=delta_${i}_R_${R}.err --exclude=worker073,worker080,worker094 ../../run_one_delta_fixedCentres.sh full_dataset_runs/random_walks/data/random_pts.json /cephfs2/TMOX/legacy/GVD_C700_l100n2048_SLEGAC/dm_gadget/data/snapdir_0${i}/snapshot_0${i}.0.hdf5 $R full_dataset_runs/random_walks/data/fixedCentres_Index_${i}_R_${R}/fixedCentres_Index_${i}_R_${R}.json &
	done

	: '
	for i in 101
	do
		mkdir fixedCentres_Index_${i}_R_${R}
		sbatch --output=delta_${i}_R_${R}.out --error=delta_${i}_R_${R}.err --exclude=worker073,worker080,worker094 ../../run_one_delta_fixedCentres.sh full_dataset_runs/random_walks/data/random_pts.json /cephfs2/TMOX/legacy/GVD_C700_l100n2048_SLEGAC/dm_gadget/data/snapdir_${i}/snapshot_${i}.0.hdf5 $R full_dataset_runs/random_walks/data/fixedCentres_Index_${i}_R_${R}/fixedCentres_Index_${i}_R_${R}.json &
	done
	'
	
done
