import yt
import yt_legacy
import numpy as np
import unyt
import json
import argparse

#Set up parser to interact with the cluster
parser = argparse.ArgumentParser(description='Calculates delta for a given dataset with a sphere of given radius with given center points')
parser.add_argument("ds",
                    help='file name of the simulated dataset')
parser.add_argument("points",
                    help='file name of the random points generated as center points for spheres')
parser.add_argument("radius",
                    help = 'size of a sphere radius', type=float)
parser.add_argument("out_file",
                    help='file name of the output file')
args = parser.parse_args()

ds=yt.load(args.ds, unit_base={"length": (1, "Mpccm/h")})

#Load ENZO data instead
#ds=yt.load('/cephfs2/amodaressi/dm-only-L0//DD0000/DD0000')

#Test code for verifying units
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

#Load the sphere centers and attach units to the radius
with open(args.points, 'r') as f:
    file_in=json.load(f)
points=file_in['points']
R=(args.radius*ds.units.code_length).to('code_length')#R should be in non decimals for the legacy data bc that has domain width 0-100 not 0-1

#Load universe details
redshift=(ds.current_redshift)
universe=ds.all_data()
total_particles=universe.quantities.total_quantity([("all","particle_ones")]).v
volume=ds.domain_width.prod()
avg_density=(total_particles)/(volume)
#print("avg_density="+str(avg_density)) #small verification check

#Calculate a list of deltas
def number_density(ds, R, points):
    
    #Data storage
    centers=[]
    delta_list=[]
    
    #Compute volue of sphere with given radius
    sphere_volume=((4*np.pi*np.power(R, 3))/3) #do not do R*100 for legacy data only for enzo data

    #For each point, convert to array for yt (json stores arrays as lists)
    for point in points:
        center=np.array(point)
        centers.append(center)
        
    #For each centerpoint, make a sphere and measure delta
    for i in range(len(centers)):
        
        #Define the sphere
        sp=ds.sphere(centers[i],(R))
        
        #Count particles in the sphere and convert to density
        particle_count=sp.quantities.total_quantity([("all","particle_ones")]).v
        number_density=(particle_count)/(sphere_volume)
        
        #Define delta and save it
        delta=float(((number_density-avg_density)/(avg_density)).v)
        delta_list.append(delta)

    return [delta_list]

#Save delta list as json file
def write_file(ds, R, points):
    
    #Fetch measurement
    delta_list=number_density(ds, R, points)
    
    #Write to file
    with open(args.out_file, "w") as file:
        
        out_dict={'deltas':delta_list, 'centers':points, 'redshift':redshift, 'radius':str(R), 'dataset':args.ds}
        json.dump(out_dict, file)

def main():
    
    #Perform the measurement
    write_file(ds, R, points)

main()
