#!/bin/bash


# Load yt

source /home/brs/tmox-2024/tmox-2024_conda
tmox-2024_activate
conda activate yt

#sbatch parameter order: N_points random_pts data_file R Out_file


cd /cephfs2/amodaressi/data/full_dataset_runs/variances/data/

for R in 30
do

	for i in 0 1 2 3 4 6
	do
		mkdir unfixedCentres_Index_${i}_R_${R}
		sbatch --output=delta_${i}_R_${R}.out --error=delta_${i}_R_${R}.err --exclude=worker073,worker080 ../../run_one_delta_unfixedCentres.sh 500 full_dataset_runs/variances/data/unfixedCentres_Index_${i}_R_${R}/random_pts_Index_${i}_R_${R}.json /cephfs2/TMOX/legacy/GVD_C700_l100n2048_SLEGAC/dm_gadget/data/snapdir_00${i}/snapshot_00${i}.0.hdf5 $R full_dataset_runs/variances/data/unfixedCentres_Index_${i}_R_${R}/unfixedCentres_Index_${i}_R_${R}.json &
	done

	for i in 10 11 12 13 15 17 18 19 21 24 26 28 29 30 31 32 33 34 35 36 37 38 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 74 75 76 77 78 82 83 84 85 88 89 90
	do
		mkdir unfixedCentres_Index_${i}_R_${R}
		sbatch --output=delta_${i}_R_${R}.out --error=delta_${i}_R_${R}.err --exclude=worker073,worker080 ../../run_one_delta_unfixedCentres.sh 500 full_dataset_runs/variances/data/unfixedCentres_Index_${i}_R_${R}/random_pts_Index_${i}_R_${R}.json /cephfs2/TMOX/legacy/GVD_C700_l100n2048_SLEGAC/dm_gadget/data/snapdir_0${i}/snapshot_0${i}.0.hdf5 $R full_dataset_runs/variances/data/unfixedCentres_Index_${i}_R_${R}/unfixedCentres_Index_${i}_R_${R}.json &
	done

	: '

	for i in 100
	do
		mkdir unfixedCentres_Index_${i}_R_${R}
		sbatch --output=delta_${i}_R_${R}.out --error=delta_${i}_R_${R}.err --exclude=worker094 ../../run_one_delta_unfixedCentres.sh 500 full_dataset_runs/variances/data/unfixedCentres_Index_${i}_R_${R}/random_pts_Index_${i}_R_${R}.json /cephfs2/TMOX/legacy/GVD_C700_l100n2048_SLEGAC/dm_gadget/data/snapdir_${i}/snapshot_${i}.0.hdf5 $R full_dataset_runs/variances/data/unfixedCentres_Index_${i}_R_${R}/unfixedCentres_Index_${i}_R_${R}.json &
	done
	'

done
