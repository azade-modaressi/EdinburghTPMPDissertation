import numpy as np
import json
import argparse

#Set up parsing to pass arguments from the cluster
parser = argparse.ArgumentParser(description='generates a list of random x,y,z points to use as the centers of spheres')
parser.add_argument("n_points", help='number of points to generate', type=int)
parser.add_argument("out_file",
                    help='output file name')
args = parser.parse_args()

#How many points to generate
number_of_points=args.n_points

#Generate a list of random x,y,z coordinates and save them as a json file
def generate_points(number_of_points):
    points=[]
    
    #Right now the points made by random.rand are all going to be between 0 and 1 which is fine as long as you're working in code units, and converting to physical units at the end. 
    #If you want to have points that work with physical units from the start multiply random.rand by the size of your universe's sidelength ie *100 for a 100Mpc^3 comoving universe
    for i in range(number_of_points):
        point=100*(np.random.rand(1,3)[0]) #These are physical units
        point_list=point.tolist()
        points.append(point_list)

    #save as json file
    with open(args.out_file, "w") as file:
        out_dict={'points':points}
        json.dump(out_dict, file)

def main():
    generate_points(number_of_points)

main()