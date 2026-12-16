import numpy as np
import matplotlib.pyplot as plt
import json
from gaussian_fitter import fit_gaussian

"""
Makes individual plots of sample and fitted standard deviations over radii, for a fixed index.
"""

#Global parameters for setting which plots to make
#index_list = [str(i) for i in range(102) if i not in (79, 80)]
radius_list = ["10", "20", "30", "40"]
index_list = ["7", "14", "16", "57", "58"]

#Compute the sample variances
def dataset_variance(deltas_list):
    
    #Data storage
    variances=[]
    
    #Each deltas is a list of deltas from spheres for given i, r.
    for deltas in deltas_list:
        variance = np.sum(np.power(deltas - np.average(deltas), 2))/(len(deltas) - 1)
        variances.append(variance)
        
    return np.array(variances)

#Cuts outlier points (>5 sigma from mean) from the delta measurements for consistent fitting.
def gaussian_cutoff(deltas_list):
    
    #Output storage
    fit_these = []
    sigmas = dataset_variance(deltas_list)
    
    #Loop over all lists of delta measurements
    for i in range(len(deltas_list)):
        
        #Fetch the sample variance, the measurement set, and compute the cutoff
        var = sigmas[i]
        deltas=deltas_list[i]
        mean = np.mean(deltas)
        five_sigma = 5*(np.sqrt(var))
        
        #Data storage
        gaussian_points=[]
        
        #Decide whether each measurement is an outlier or not
        for delta in deltas:
            
            if float(delta) <= float((five_sigma+mean)):
                
                gaussian_points.append(float(delta))
                
            else:
                continue
            
        #Append trimmed data to output list
        fit_these.append(np.array(gaussian_points))
        
    return fit_these

#Fits a Gaussian to each set of delta measurements to find the std devs.
def fit(deltas_list):
    
    #Cut outliers from the measurements
    fit_these=gaussian_cutoff(deltas_list)
    
    #Data storage
    gaussian_sigmas=[]
    
    #Iterate over all sets of delta measurements
    for i in range(len(fit_these)):
        
        #Fetch the points to fit on
        gaussian_points = fit_these[i]
        
        #Perform the fit and unpack parameters
        fit = fit_gaussian(gaussian_points, 25) #25 bins
        mu, sigma, chi_squared, cov = fit
        
        #The fitter returns sigma = 0 on a failed fit, as a quirk of the algorithm
        if sigma != 0:
            
            #Save the std dev
            gaussian_sigmas.append(fit[1])
            
            #Optionally plot the prediction and distribution for comparison
            """
            #The observations
            plt.hist(gaussian_points, 25, density=True)
            
            #We bin just to smooth the dataset into evenly spaced points to compute predictions on for plotting
            counts, bin_edges = np.histogram(fit_these[i], bins=len(fit_these[i]))
            
            fit_vals = [] #Stores fit predictions
            
            #Compute predictions
            for bin_edge in bin_edges:
                fit_vals.append((1/(sigma*np.sqrt(2*np.pi)))*np.exp(-np.power(bin_edge-mu,2)/(2*np.power(sigma,2))))
            
            #Create and save the plot
            plt.plot(bin_edges, fit_vals)
            plt.title("Normalised Gaussian With Best-Fit")
            plt.xaxis(r"Density Contrast ($\delta$)")
            plt.yaxis("Count Density")
            plt.savefig("histogram_and_gaussian_fit"+str(i)+".pdf")
            
            #Print red chi-squared as a diagnostic
            print(chi_squared)
            
            #Clear the figure for the next iteration
            plt.clf()
            """
            
        else:
            
            #Plot failed histograms to investigate why they failed.
            plt.hist(gaussian_points, 25)
            plt.title("Failed Gaussian Fit")
            plt.xlabel(r"Density Contrast ($\delta$)")
            plt.ylabel("Counts")
            plt.savefig("problem_histogram"+str(i)+".pdf")
            
            #Clear for next iteration
            plt.clf()

    return gaussian_sigmas

#Plot std devs over radius
def plot(deltas_list, radii, valid_pairs):
    
    #Fetch sample and Gaussian fit std devs
    sample = np.sqrt(dataset_variance(deltas_list)).tolist()
    gaussian = fit(deltas_list)
    
    #Prepare to reorder data to a more sensible format
    organised_radii = [[] for i in index_list]
    organised_sample = [[] for i in index_list]
    organised_gaussian = [[] for i in index_list]
    
    #Go through the valid pairs and sort them by index
    for i in range(len(index_list)):
        
        for pair in valid_pairs:
            
            #If the index of the pair is the index in question
            if pair[0] == index_list[i]:
                
                #Record the radius and two sigmas
                organised_radii[i].append(float(pair[1]))
                organised_sample[i].append(sample.pop(0))
                organised_gaussian[i].append(gaussian.pop(0))

    #Now create plots for each index
    for i in range(len(index_list)):
        
        #Check for empty data
        if organised_radii[i] != []:
            
            plt.plot(organised_radii[i], organised_sample[i], label=r"Sample $\sigma$")
            plt.plot(organised_radii[i], organised_gaussian[i], label=r"Gaussian fit $\sigma$")
            plt.xlabel("Sphere Radius (Mpc)")
            plt.ylabel(r"Standard Deviation ($\sigma$)")
            plt.legend()
            plt.savefig("radius_vs_variance_vs_gaussian_"+index_list[i]+".pdf")
            plt.clf() #Clear figure for next plot

#Load the data and make the plots
def main():
    
    #Data storage
    deltas_list=[]
    radii=[]
    valid_pairs = [] #Sometimes, a r, i pair isn't available -- this tracks whether they do.

    #Load all the data in to process
    for i in index_list:
        
        for r in radius_list:
            
            try: #Try to load. If it fails, it's because the file doesn't exist
                with open("/cephfs2/amodaressi/data/full_dataset_runs/variances/data/unfixedCentres_Index_"+str(i)+"_R_"+str(r)+"/unfixedCentres_Index_"+str(i)+"_R_"+str(r)+".json", 'r') as f:
                    
                    #Load dataset info
                    file_in=json.load(f)
                    
                    #Fetch the list of deltas and keep track of it
                    deltas=file_in['deltas'][0]
                    delta_arr=np.array(deltas)
                    deltas_list.append(delta_arr)
        
                    #Fetch the radius and keep track of it
                    radius=file_in['radius']
                    radii.append(float(radius.split()[0]))
                        
                    #Mark that the pair was valid
                    valid_pairs.append([i, r])
            
            except:
                print("The pair (" + i + ',' + r + ") is missing!")
                continue
    
    #Plot the data
    plot(deltas_list, radii, valid_pairs)

if __name__ == '__main__':
    main()
