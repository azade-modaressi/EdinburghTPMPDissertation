import yt
import yt_legacy
import numpy as np
import unyt
import json
import argparse

#set up parser to interact with the cluster
parser = argparse.ArgumentParser(description='Calculates delta for a given dataset with a sphere of given radius with given center points')
parser.add_argument("ds",
                    help='file name of the simulated dataset')
parser.add_argument("points",
                    help='file name of the random points generated as center points for spheres')
parser.add_argument("out_file",
                    help='file name of the output file')
args = parser.parse_args()

ds=yt.load(args.ds, unit_base={"length": (1, "Mpccm/h")})
#ds=yt.load('/cephfs2/amodaressi/dm-only-L0//DD0000/DD0000')

#checking units
'''
print('the domain width is:')
print(ds.domain_width)
print('the length unit is:')
print(ds.length_unit)
print('length unit is:')
print(ds.length_unit.to('code_length'))
copy_width=ds.domain_width.copy()
copy_width.convert_to_units(ds.length_unit)
print('domain in length units is:')
print(copy_width)
'''

#measurement details
with open(args.points, 'r') as f:
    file_in=json.load(f)
points=file_in['points']

#universe details
redshift=(ds.current_redshift)
universe=ds.all_data()
total_particles=universe.quantities.total_quantity([("all","particle_ones")]).v #check that this is actually counting the correct particles correctly
volume=ds.domain_width.prod()#take out *(100**3) for the legacy data
avg_density=(total_particles)/(volume)
#print("avg_density="+str(avg_density))


#Calculate a list of deltas
def number_density(ds,points):
    for r in range(10,51,3):
        R=(r*ds.units.code_length).to('code_length')
        centers=[]
        delta_list=[]
        sphere_volume=((4*np.pi*np.power(R, 3))/3)#do not do R*100 for legacy data only for enzo data
        #print(sphere_volume)
        for point in points:
            center=np.array(point)
            centers.append(center)
        for i in range(len(centers)):
            sp=ds.sphere(centers[i],(R))
            particle_count=sp.quantities.total_quantity([("all","particle_ones")]).v
            number_density=(particle_count)/(sphere_volume)
            delta=float(((number_density-avg_density)/(avg_density)).v)
            delta_list.append(delta)

        with open(args.out_file.split('.')[0] + str(r) + ".json", "w") as file:
            out_dict={'deltas':delta_list, 'centers':points, 'redshift':redshift, 'radius':str(R), 'dataset':args.ds}
            json.dump(out_dict, file)

def main():
    number_density(ds,points)

main()